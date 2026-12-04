"""Offline independent-reference audit, without running or claiming new DFT.

Deposited structures test pruning and finite geometric coverage. Supplying the
adsorbed molecular geometry makes this a placement-only experiment; it does
not measure gas-conformer search or relaxation-basin recall.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Molecule, Structure
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

from adsorption_support.binding import _graph, enumerate_binding_modes, pose_streams
from adsorption_support.chemistry import annotate_surface_sites, apply_chemistry_policy, chemical_anchor_rejection
from adsorption_support.equivalence import graph_permutations
from adsorption_support.geometry import SamplingOptions, SurfaceDeduplicator, surface_frame, unwrap_slab
from adsorption_support.matching import add_surface_donor_modes, add_weak_contact_modes
from adsorption_support.pipeline import _plan, _redistribute_budget, SCIENTIFIC_DEFAULTS_VERSION
from adsorption_support.screening import ContactScreen
from adsorption_support.provenance import source_hashes


DEFAULT_REFERENCES = Path(__file__).with_name("reference_data") / "catbench_chon24.json"


def independent_input_identity(slab_path, smiles):
    """Shared key for paired generation and later DFT readback, without reference geometry."""
    from .provenance import file_identity
    graph = Chem.MolFromSmiles(smiles)
    if graph is None:
        raise ValueError("独立输入需要有效的 SMILES。")
    canonical = Chem.MolToSmiles(graph, isomericSmiles=True)
    slab_hash = file_identity(slab_path)["sha256"]
    digest = hashlib.sha256(json.dumps({"slab_sha256": slab_hash, "smiles": canonical},
                                      sort_keys=True).encode("utf-8")).hexdigest()
    return {"schema_version": "independent-slab-smiles-1", "slab_sha256": slab_hash,
            "canonical_smiles": canonical, "input_sha256": digest}


def _canonical_reference_bytes(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


def load_reference(case):
    original = Structure(case["lattice"], case["substrate_symbols"], case["substrate_coords"], coords_are_cartesian=True)
    slab = unwrap_slab(original)
    coords = np.array(case["reference_coords"], dtype=float)
    frac = original.lattice.get_fractional_coords(coords)
    distances = original.lattice.get_all_distances(frac, original.frac_coords)
    _, si = np.unravel_index(np.argmin(distances), distances.shape)
    coords += slab[si].coords - original[si].coords
    graph = Chem.MolFromMolBlock(case["gas_graph_molblock"], removeHs=False)
    if graph is None or [atom.GetSymbol() for atom in graph.GetAtoms()] != case["molecular_symbols"]:
        raise ValueError("reference graph/coordinate identity mismatch")
    if not np.isfinite(coords).all():
        raise ValueError("reference has nonfinite coordinates")
    molecule = Molecule(case["molecular_symbols"], coords, charge=Chem.GetFormalCharge(graph),
                        properties={"source_molblock": case["gas_graph_molblock"],
                                    "graph_source": "curated_explicit_reference_template", "graph_confidence": "provided"})
    return slab, molecule


def _reference_hypothesis(molecule, slab, family):
    """Frozen geometrical interpretation of a deposited reference, not a fit."""
    graph = _graph(molecule)
    normal, _ = surface_frame(slab)
    heavy = [i for i, site in enumerate(molecule) if site.specie.symbol != "H"] or list(range(len(molecule)))
    kind, anchors = "single", ()
    if family == "alkane":
        return {"kind": "free", "anchors": ()}
    if family in {"aromatic", "heteroaromatic"}:
        ring = tuple(graph.GetRingInfo().AtomRings()[0])
        _, _, vectors = np.linalg.svd(molecule.cart_coords[list(ring)] - molecule.cart_coords[list(ring)].mean(axis=0))
        if abs(np.dot(vectors[-1], normal)) >= .8:
            return {"kind": "ring", "anchors": ring}
    if family == "alkene":
        return {"kind": "pi", "anchors": tuple(i for i in heavy if molecule[i].specie.symbol == "C")}
    d = slab.lattice.get_all_distances(slab.lattice.get_fractional_coords(molecule.cart_coords[heavy]), slab.frac_coords)
    closest = heavy[int(np.argmin(d.min(axis=1)))]
    anchors = (closest,)
    return {"kind": kind, "anchors": anchors}


def _reference_contacts(slab, molecule):
    """Broad radius-neighbour hypotheses; no assertion of an electronic bond."""
    from adsorption_support.geometry import _radii
    mr, sr = _radii(molecule.species), _radii(slab.species)
    contacts = []
    for index, position in enumerate(molecule.cart_coords):
        for _, distance, other, image in slab.lattice.get_points_in_sphere(
                slab.frac_coords, position, float(1.25 * (mr[index] + sr.max()))):
            if distance <= 1.25 * (mr[index] + sr[int(other)]):
                contacts.append({"molecule_index": index, "surface_index": int(other),
                                 "image": np.asarray(image, dtype=int).tolist(),
                                 "target_distance": float(distance), "interval": [.8 * distance, 1.2 * distance],
                                 "contact_class": "chemical", "contact_type": "reference_geometric_neighbour"})
    return contacts


class ReferenceMatcher:
    """Heavy-atom distance with fixed-slab symmetry and one coherent image."""

    def __init__(self, slab, molecule, *, heavy_only=True):
        self.slab = slab
        self.reference = np.asarray(molecule.cart_coords)
        self.heavy = ([i for i, atom in enumerate(molecule) if atom.specie.symbol != "H"]
                      if heavy_only else list(range(len(molecule)))) or list(range(len(molecule)))
        base = SurfaceDeduplicator(slab, [atom.specie.symbol for atom in molecule], tolerance=.75, slab_tolerance=1e-4)
        self.operations = base.operations
        permutations, self.mapping_info = graph_permutations(molecule)
        self.permutations = list(dict.fromkeys(tuple(permutation[i] for i in self.heavy) for permutation in permutations))

    def distance(self, coords):
        best = (float("inf"), float("inf"))
        target = self.reference[self.heavy]
        reference_fraction = self.slab.lattice.get_fractional_coords(target[0])
        for rotation, translation in self.operations:
            transformed = np.asarray(coords) @ rotation.T + translation
            for permutation in self.permutations:
                chosen = transformed[list(permutation)]
                _, shift = self.slab.lattice.get_distance_and_image(
                    reference_fraction, self.slab.lattice.get_fractional_coords(chosen[0]))
                distance = np.linalg.norm(target - chosen - shift @ self.slab.lattice.matrix, axis=1)
                value = (float(np.sqrt(np.mean(distance ** 2))), float(distance.max()))
                if value < best:
                    best = value
        return best

    def matches_interface(self, coords, substrate_coords, reference_substrate_coords, *,
                          rmsd_limit=.2, max_displacement_limit=.35, substrate_limit=.15):
        """One common clean-slab operation for the molecule and relaxed substrate.

        Molecule atoms use graph permutations and a coherent periodic image;
        substrate atoms use species-preserving periodic assignment. All atoms
        (including H) must be selected by the DFT caller via heavy_only=False.
        This is an operational endpoint grouping, not a basin stability proof.
        """
        cell = self.slab.lattice
        species = np.array([str(site.specie) for site in self.slab])
        reference_substrate_coords = np.asarray(reference_substrate_coords, dtype=float)
        substrate_coords = np.asarray(substrate_coords, dtype=float)
        if substrate_coords.shape != reference_substrate_coords.shape or substrate_coords.shape != (len(self.slab), 3):
            raise ValueError("DFT 基底原子映射与洁净 slab 不一致。")
        target = self.reference[self.heavy]
        for rotation, translation in self.operations:
            transformed_substrate = substrate_coords @ rotation.T + translation
            surface_max = 0.
            for element in set(species):
                indices = np.flatnonzero(species == element)
                distances = cell.get_all_distances(cell.get_fractional_coords(reference_substrate_coords[indices]),
                                                    cell.get_fractional_coords(transformed_substrate[indices]))
                # A feasible threshold assignment, rather than minimum sum
                # which can sacrifice one atom to reduce total displacement.
                rows, columns = linear_sum_assignment((distances > substrate_limit).astype(int))
                surface_max = max(surface_max, float(distances[rows, columns].max()))
            if surface_max > substrate_limit:
                continue
            transformed = np.asarray(coords) @ rotation.T + translation
            for permutation in self.permutations:
                chosen = transformed[list(permutation)]
                _, shift = cell.get_distance_and_image(cell.get_fractional_coords(target[0]),
                                                       cell.get_fractional_coords(chosen[0]))
                distance = np.linalg.norm(target - chosen - shift @ cell.matrix, axis=1)
                rmsd, maximum = float(np.sqrt(np.mean(distance ** 2))), float(distance.max())
                if rmsd <= rmsd_limit and maximum <= max_displacement_limit:
                    return {"rmsd_A": rmsd, "maximum_displacement_A": maximum,
                            "substrate_maximum_displacement_A": surface_max}
        return None


def audit_dft_results(path, *, ks=(5, 10, 20), energy_window_eV=.25):
    """Read an explicit frozen dataset of existing DFT jobs; never launch jobs.

    Every attempted rank consumes K, including failed/unqualified results.
    A case with incomplete reference qualification has unknown recall. The
    reference denominator and split are never reduced to hide missing data.
    """
    from .provenance import file_identity
    from .vasp_readback import qualify_dft_result, read_vasp_result

    path = Path(path).expanduser().resolve()
    source = json.loads(path.read_text(encoding="utf-8"))
    if source.get("schema_version") != "adsorption-dft-benchmark-1":
        raise ValueError("需要 adsorption-dft-benchmark-1 数据集清单。")
    if (not ks or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks)
            or not np.isfinite(energy_window_eV) or energy_window_eV < 0):
        raise ValueError("K 必须为正整数，低能窗口必须为非负有限数。")
    case_ids = [case["id"] for case in source["cases"]]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("基准 case id 重复。")
    report = {"schema_version": "adsorption-dft-readback-audit-1", "dataset_sha256": file_identity(path)["sha256"],
              "code_sha256": source_hashes(Path(__file__).resolve().parent.parent),
              "new_DFT_calculations": 0, "DFT_basin_recall_measured": False,
              "geometry_coverage_is_DFT_recall": False, "reference_coverage_scope": "declared_reviewed_reference_basins_only",
              "thresholds_A": {"rmsd_limit": .2, "max_displacement_limit": .35, "substrate_limit": .15},
              "energy_window_eV": energy_window_eV, "cases": []}

    def read(entry):
        result = read_vasp_result(path.parent / entry["directory"], candidate_id=entry.get("candidate_id"),
            expected_input_sha256=entry.get("expected_input_sha256"), synthetic=entry.get("synthetic", False))
        result["qualification"] = qualify_dft_result(result, entry.get("review", {}))
        return result

    for case in source["cases"]:
        if case.get("split") not in {"development", "holdout"}:
            raise ValueError("每个 DFT case 必须保留 development/holdout 划分。")
        slab_path = path.parent / case["clean_slab"]
        slab_hash = file_identity(slab_path)["sha256"]
        if case.get("clean_slab_sha256") != slab_hash:
            raise ValueError("洁净 slab 输入散列与数据集清单不符。")
        from pymatgen.io.vasp.inputs import Poscar
        slab = Poscar.from_file(slab_path, check_for_potcar=False).structure
        molecular_graph = Chem.MolFromMolBlock(case["adsorbate_molblock"], removeHs=False)
        if molecular_graph is None:
            raise ValueError("DFT 基准缺少明确的吸附物原子图。")
        graph_smiles = Chem.MolToSmiles(Chem.RemoveHs(molecular_graph), isomericSmiles=True)
        input_graph = Chem.MolFromSmiles(case["adsorbate_smiles"])
        if input_graph is None or Chem.MolToSmiles(input_graph, isomericSmiles=True) != graph_smiles:
            raise ValueError("SMILES 与 DFT 原子图身份不一致。")
        identity = independent_input_identity(slab_path, case["adsorbate_smiles"])["input_sha256"]
        substrate = list(case["substrate_indices"])
        adsorbate = list(case["adsorbate_indices"])
        size = len(substrate) + len(adsorbate)
        if (any(isinstance(i, bool) or not isinstance(i, int) for i in substrate + adsorbate)
                or sorted(substrate + adsorbate) != list(range(size)) or len(substrate) != len(slab)
                or len(adsorbate) != molecular_graph.GetNumAtoms()):
            raise ValueError("基底与吸附物需要明确、不重叠且完整的零起点原子映射。")
        refs = case["reference_basins"]
        if len({r["id"] for r in refs}) != len(refs):
            raise ValueError("参考盆地 id 重复。")
        references = [dict(read(entry), basin_id=entry["id"]) for entry in refs]
        reasons = []
        if case.get("input_kind") != "independent_slab_smiles":
            reasons.append("未核实独立洁净 slab 与 SMILES 起点；deposited 几何只能做放置覆盖。")
        if not case.get("basin_definition_evidence"):
            reasons.append("缺少参考盆地定义及审核依据。")
        if not references or not all(r["qualification"]["eligible"] for r in references):
            reasons.append("参考盆地为空或尚未全部通过真实 DFT 资格审核。")
        methods = {r["method_sha256"] for r in references}
        if len(methods) != 1 or None in methods:
            reasons.append("参考方法指纹缺失或不一致。")
        expected_symbols = [str(site.specie) for site in slab]  # indexed separately below
        expected_molecule = [atom.GetSymbol() for atom in molecular_graph.GetAtoms()]

        def endpoint(result):
            if not result.get("final_structure"):
                return None
            full = Structure.from_dict(result["final_structure"])
            if (len(full) != size or [str(full[i].specie) for i in substrate] != expected_symbols
                    or [str(full[i].specie) for i in adsorbate] != expected_molecule
                    or not np.allclose(full.lattice.matrix, slab.lattice.matrix, atol=1e-5, rtol=0)):
                result["qualification"]["eligible"] = False
                result["qualification"]["reasons"].append("终点元素、原子角色或晶胞与独立输入不匹配。")
                return None
            molecule = Molecule(expected_molecule, full.cart_coords[adsorbate],
                charge=Chem.GetFormalCharge(molecular_graph), properties={"source_molblock": case["adsorbate_molblock"]})
            return full.cart_coords[substrate], molecule

        reference_endpoints = [endpoint(r) for r in references]
        if any(e is None for e in reference_endpoints) or not all(r["qualification"]["eligible"] for r in references):
            reasons.append("部分参考终点的晶胞或原子角色不可比。")
        matchers = [ReferenceMatcher(slab, e[1], heavy_only=False) if e is not None else None for e in reference_endpoints]
        for i, matcher in enumerate(matchers):
            if matcher is None:
                continue
            for j in range(i):
                other = reference_endpoints[j]
                if other is not None and matcher.matches_interface(other[1].cart_coords, other[0], reference_endpoints[i][0]):
                    reasons.append("不同参考盆地在当前阈值下重叠，需要重新审核盆地定义。")
        qualified = not reasons
        energies = [r["energy_eV"] for r in references]
        low_indices = ([i for i, e in enumerate(energies) if e <= min(energies) + energy_window_eV]
                       if qualified else [])
        row = {"id": case["id"], "split": case["split"], "input_sha256": identity,
               "declared_reference_basins": len(refs), "reference_qualification_complete": qualified,
               "unmeasured_reasons": reasons, "references": references, "selections": []}
        for selection in case["selections"]:
            attempts = selection["attempts"]
            if (len({a["candidate_id"] for a in attempts}) != len(attempts) or
                    len({str((path.parent / a["directory"]).resolve()) for a in attempts}) != len(attempts)):
                raise ValueError("同一次选样的候选编号重复，不能当作独立 DFT 名额。")
            results = [read(entry) for entry in attempts]
            endpoints = [endpoint(result) for result in results]
            comparable = selection.get("input_sha256") == identity
            measurements = []
            for k in sorted(set(ks)):
                hits = set()
                for result, end in zip(results[:k], endpoints[:k], strict=True):
                    if not qualified or not comparable or not result["qualification"]["eligible"] or end is None or result["method_sha256"] not in methods:
                        continue
                    for index in low_indices:
                        if matchers[index].matches_interface(end[1].cart_coords, end[0], reference_endpoints[index][0]):
                            hits.add(references[index]["basin_id"])
                # Fewer returned attempts do not establish a fixed-K trial.
                measured = qualified and comparable and len(results) >= k
                costs = [r["cost"] for r in results[:k]]
                measurements.append({"K": k, "attempts_returned": min(k, len(results)),
                    "qualified_attempts": sum(r["qualification"]["eligible"] for r in results[:k]),
                    "low_energy_reference_denominator": len(low_indices) if qualified else None,
                    "hit_basins": sorted(hits), "recall": len(hits) / len(low_indices) if measured else None,
                    "DFT_basin_recall_measured": measured,
                    "known_cpu_seconds": sum(c["cpu_seconds"] or 0 for c in costs),
                    "unknown_cpu_cost_attempts": sum(c["cpu_seconds"] is None for c in costs),
                    "known_wall_seconds": sum(c["wall_seconds"] or 0 for c in costs),
                    "unknown_wall_cost_attempts": sum(c["wall_seconds"] is None for c in costs)})
                report["DFT_basin_recall_measured"] |= measured
            row["selections"].append({"strategy": selection["strategy"], "seed": selection["seed"],
                "raw_pose_budget": selection["raw_pose_budget"], "same_independent_input": comparable,
                "results": results, "metrics": measurements})
        report["cases"].append(row)
    return report


def audit_case(case, *, policy="chon", budget=256, rmsd_limit=.75, max_displacement_limit=1.25):
    slab, molecule = load_reference(case)
    settings = SamplingOptions.from_dict({"chemistry_policy": policy, "conformers": 1,
                                         "distance_scales": [1.], "off_symmetry": 0,
                                         "free_orientations": 4, "budget_per_stratum": 16,
                                         "azimuths": [0, 90, 180, 270], "tilts": [0, 45, 90, 135, 180],
                                         "rolls": [0, 90, 180, 270], "max_candidates": budget})
    from adsorption_support.sites import enumerate_periodic_sites
    sites = enumerate_periodic_sites(slab, off_symmetry=0)
    surface = annotate_surface_sites(slab, sites)
    raw_modes = enumerate_binding_modes(molecule, include_donor_hydrogens=policy == "chon")
    modes, molecular = apply_chemistry_policy(molecule, _graph(molecule), raw_modes, policy)
    if policy == "chon":
        modes = add_weak_contact_modes(modes, molecular)
        modes = add_surface_donor_modes(modes, molecular)
        settings._molecular_analysis, settings._surface_analysis = molecular, surface
        settings._surface_cell = slab.lattice.matrix
    screen = ContactScreen(slab, settings)
    screen.molecular_analysis, screen.surface_analysis = molecular, surface
    hypothesis = _reference_hypothesis(molecule, slab, case["family"])
    contacts = _reference_contacts(slab, molecule)
    chemical_reason = chemical_anchor_rejection({"mode": hypothesis, "contacts": contacts}, molecular, surface)
    geometric_reason, _, _ = screen.evaluate(molecule.cart_coords, case["molecular_symbols"], contacts)
    result = {"id": case["id"], "split": case["split"], "family": case["family"], "policy": policy,
              "budget": budget, "reference_kind": case["reference_kind"],
              "reference_hypothesis": hypothesis, "reference_filter_reason": chemical_reason or geometric_reason,
              "reference_contact_basis": "1.25_covalent_radius_geometric_neighbour_not_verified_bond",
              "excluded_mode_count": molecular["excluded_mode_count"], "sampled": 0, "checked": 0,
              "retained_pose_count": 0, "covered": False, "best_rmsd": None, "best_max_displacement": None,
              "settings": asdict(settings), "status": "completed"}
    try:
        streams = pose_streams(molecule, sites, modes, settings, slab=slab)
        if not streams:
            result["status"] = "no_streams"
            return result
        _, allocations = _plan(streams, settings)
    except ValueError as error:
        result.update(status="insufficient_budget", error=str(error))
        return result
    matcher = ReferenceMatcher(slab, molecule)
    pending = deque(range(len(streams)))
    coverage = [{"allocation": allocation, "sampled": 0, "generator_exhausted": False} for allocation in allocations]
    best = (float("inf"), float("inf"))
    while pending:
        si = pending.popleft()
        if coverage[si]["sampled"] >= coverage[si]["allocation"]:
            continue
        try:
            pose = next(streams[si]["generator"])
        except StopIteration:
            coverage[si]["generator_exhausted"] = True
            queued = set(pending)
            for recipient in _redistribute_budget(streams, coverage, settings.budget_per_stratum):
                if recipient not in queued:
                    pending.append(recipient)
                    queued.add(recipient)
            continue
        coverage[si]["sampled"] += 1
        result["sampled"] += 1
        pending.append(si)
        for variant in screen.variants(pose, case["molecular_symbols"]):
            result["checked"] += 1
            if variant["reason"] is not None:
                continue
            result["retained_pose_count"] += 1
            measured = matcher.distance(variant["coords"])
            if measured < best:
                best = measured
            if measured[0] <= rmsd_limit and measured[1] <= max_displacement_limit:
                result["covered"] = True
    if np.isfinite(best[0]):
        result.update(best_rmsd=best[0], best_max_displacement=best[1])
    return result


def audit_references(path=DEFAULT_REFERENCES, *, budgets=(256,), policies=("geometry", "chon"), split=None):
    raw = _canonical_reference_bytes(path)
    source = json.loads(raw)
    cases = [case for case in source["cases"] if split is None or case["split"] == split]
    results = [audit_case(case, policy=policy, budget=budget) for budget in budgets for policy in policies for case in cases]
    summaries = []
    for budget in budgets:
        for policy in policies:
            group = [row for row in results if row["budget"] == budget and row["policy"] == policy]
            completed = [row for row in group if row["status"] == "completed"]
            summaries.append({"budget": budget, "policy": policy, "reference_count": len(group),
                              "reference_filter_rejections": sum(row["reference_filter_reason"] is not None for row in group),
                              "geometry_coverage_count": sum(row["covered"] for row in completed),
                              "geometry_coverage_denominator": len(group),
                              "status_counts": dict(Counter(row["status"] for row in group))})
    return {"schema": "adsorption-reference-audit-1", "scientific_defaults_version": SCIENTIFIC_DEFAULTS_VERSION,
            "code_sha256": source_hashes(Path(__file__).resolve().parent.parent),
            "reference_sha256": hashlib.sha256(raw).hexdigest(), "source_doi": source["source_doi"],
            "experiment": "placement_only_using_deposited_adsorbate_geometry_on_deposited_substrate",
            "thresholds_angstrom": {"heavy_atom_rmsd": .75, "maximum_displacement": 1.25},
            "new_DFT_calculations": 0, "DFT_basin_recall_measured": False,
            "selection_or_relaxation_budget_K": None, "summaries": summaries, "results": results}
