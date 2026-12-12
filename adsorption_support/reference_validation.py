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
import time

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


def _bonded_image(lattice, graph, coords):
    """Reconstruct one finite molecular image using only declared bonds.

    A ring must close in the same image. Never independently wrap atoms
    during RMSD matching, or infer connectivity from a desired match.
    """
    frac = lattice.get_fractional_coords(coords)
    shifts = {0: np.zeros(3, dtype=int)}
    pending = [0]
    while pending:
        i = pending.pop()
        for neighbor in graph.GetAtomWithIdx(i).GetNeighbors():
            j = neighbor.GetIdx()
            _, image = lattice.get_distance_and_image(frac[i], frac[j])
            shift = shifts[i] + image
            if j not in shifts:
                shifts[j] = shift
                pending.append(j)
            elif not np.array_equal(shifts[j], shift):
                raise ValueError("参考分子的周期键映射不闭合。")
    if len(shifts) != len(coords):
        raise ValueError("参考分子包含未连接的片段，无法确定共同周期镜像。")
    return coords + np.asarray([shifts[i] for i in range(len(coords))]) @ lattice.matrix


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
    coords = _bonded_image(original.lattice, graph, coords)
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

    def _measurements(self, transformed, radius):
        """For each mapping the centroid minimizes RMSD over common images.

        Every threshold hit has centroid error <= RMSD. If two images can
        fit in that ball, test all of them, including non-nearest images.
        """
        cell = self.slab.lattice
        target = self.reference[self.heavy]
        delta = transformed[list(self.permutations[0])].mean(axis=0) - target.mean(axis=0)
        frac = cell.get_fractional_coords(delta)
        _, nearest = cell.get_distance_and_image(np.zeros(3), frac)
        images = [nearest]
        if radius and 2 * radius * np.linalg.norm(cell.inv_matrix, axis=0).max() >= 1:
            for _, _, _, image in cell.get_points_in_sphere([frac], np.zeros(3), radius):
                if not np.array_equal(image, nearest):
                    images.append(image)
        for permutation in self.permutations:
            diff = target - transformed[list(permutation)]
            for shift in images:
                distance = np.linalg.norm(diff - shift @ cell.matrix, axis=1)
                yield (float(np.sqrt(np.mean(distance ** 2))), float(distance.max())), permutation, shift

    def geometry_evidence(self, coords, *, rmsd_limit=.75, max_displacement_limit=1.25):
        limits = np.asarray([rmsd_limit, max_displacement_limit])
        if not np.isfinite(limits).all() or limits.min() < 0:
            raise ValueError("几何匹配阈值必须为有限非负值。")
        best, match = (float("inf"), float("inf")), None
        for index, (rotation, translation) in enumerate(self.operations):
            transformed = np.asarray(coords) @ rotation.T + translation
            for value, permutation, image in self._measurements(transformed, min(limits)):
                best = min(value, best)
                if match is None and value[0] <= rmsd_limit and value[1] <= max_displacement_limit:
                    match = {"rmsd_A": value[0], "maximum_displacement_A": value[1],
                             "operation_index": index, "permutation": list(permutation), "image": image.tolist()}
        return best, match

    def distance(self, coords):
        return self.geometry_evidence(coords, rmsd_limit=0.)[0]

    def match_geometry(self, coords, **limits):
        return self.geometry_evidence(coords, **limits)[1]

    def matches_interface(self, coords, substrate_coords, reference_substrate_coords, *,
                          rmsd_limit=.2, max_displacement_limit=.35, substrate_limit=.15):
        """One common clean-slab operation for the molecule and relaxed substrate.

        Molecule atoms use graph permutations and a coherent periodic image;
        substrate atoms use species-preserving periodic assignment. All atoms
        (including H) must be selected by the DFT caller via heavy_only=False.
        This is an operational endpoint grouping, not a basin stability proof.
        """
        cell = self.slab.lattice
        limits = np.asarray([rmsd_limit, max_displacement_limit, substrate_limit])
        if not np.isfinite(limits).all() or limits.min() < 0:
            raise ValueError("界面匹配阈值必须为有限非负值。")
        groups = {}
        for i, site in enumerate(self.slab):
            key = str(site.specie), tuple(site.properties.get("selective_dynamics", (True,) * 3))
            groups.setdefault(key, []).append(i)
        reference_substrate_coords = np.asarray(reference_substrate_coords, dtype=float)
        substrate_coords = np.asarray(substrate_coords, dtype=float)
        if substrate_coords.shape != reference_substrate_coords.shape or substrate_coords.shape != (len(self.slab), 3):
            raise ValueError("DFT 基底原子映射与洁净 slab 不一致。")
        for index, (rotation, translation) in enumerate(self.operations):
            transformed_substrate = substrate_coords @ rotation.T + translation
            surface_max = 0.
            for indices in groups.values():
                distances = cell.get_all_distances(cell.get_fractional_coords(reference_substrate_coords[indices]),
                                                    cell.get_fractional_coords(transformed_substrate[indices]))
                # A feasible threshold assignment, rather than minimum sum
                # which can sacrifice one atom to reduce total displacement.
                rows, columns = linear_sum_assignment((distances > substrate_limit).astype(int))
                surface_max = max(surface_max, float(distances[rows, columns].max()))
            if surface_max > substrate_limit:
                continue
            transformed = np.asarray(coords) @ rotation.T + translation
            for (rmsd, maximum), permutation, image in self._measurements(transformed, min(rmsd_limit, max_displacement_limit)):
                if rmsd <= rmsd_limit and maximum <= max_displacement_limit:
                    return {"rmsd_A": rmsd, "maximum_displacement_A": maximum,
                            "operation_index": index, "permutation": list(permutation), "image": image.tolist(),
                            "substrate_maximum_displacement_A": surface_max}
        return None


def audit_dft_results(path, *, ks=(5, 10, 20), energy_window_eV=.25):
    """Read an explicit frozen dataset of existing DFT jobs; never launch jobs.

    Every attempted rank consumes K, including failed/unqualified results.
    A case with incomplete reference qualification has unknown recall. The
    reference denominator and split are never reduced to hide missing data.
    """
    from .provenance import file_identity, verify_selection_lineage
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
    report = {"schema_version": "adsorption-dft-readback-audit-2", "dataset_sha256": file_identity(path)["sha256"],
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
            try:
                coords = _bonded_image(full.lattice, molecular_graph, full.cart_coords[adsorbate])
            except ValueError as error:
                result["qualification"]["eligible"] = False
                result["qualification"]["reasons"].append(str(error))
                return None
            molecule = Molecule(expected_molecule, coords,
                charge=Chem.GetFormalCharge(molecular_graph), properties={"source_molblock": case["adsorbate_molblock"]})
            return full.cart_coords[substrate], molecule

        reference_endpoints = [endpoint(r) for r in references]
        if any(e is None for e in reference_endpoints) or not all(r["qualification"]["eligible"] for r in references):
            reasons.append("部分参考终点的晶胞或原子角色不可比。")
        matchers = [ReferenceMatcher(slab, e[1], heavy_only=False) if e is not None else None for e in reference_endpoints]
        for i, matcher in enumerate(matchers):
            if matcher is None:
                continue
            if not matcher.mapping_info["exhaustive"]:
                reasons.append("参考分子图置换未穷尽，无法排除盆地重复或漏配。")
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
            lineage = verify_selection_lineage(selection.get("selection_manifest"), attempts, base=path.parent)
            expected_context = {"input_sha256": identity, "seed": selection["seed"],
                                "raw_pose_budget": selection["raw_pose_budget"], "strategy": selection["strategy"],
                                "input_origin": "independent_slab_smiles"}
            context_matches = all(lineage["context"].get(k) == v for k, v in expected_context.items())
            measurements = []
            for k in sorted(set(ks)):
                hits = set()
                found_energies, new_groups = [], []
                minimum_ids = ({references[i]["basin_id"] for i, e in enumerate(energies) if e <= min(energies) + 1e-6}
                               if qualified else set())
                incomparable = sum(r.get("method_sha256") is not None and r["method_sha256"] not in methods for r in results[:k])
                pending_review = sum(r.get("numerically_relaxed", False) and not r["qualification"]["eligible"] for r in results[:k])
                input_mismatches = sum(r.get("files", {}).get("POSCAR", {}).get("sha256") is not None and
                    r["files"]["POSCAR"]["sha256"] != a.get("expected_input_sha256")
                    for r, a in zip(results[:k], attempts[:k], strict=True))
                for result, end in zip(results[:k], endpoints[:k], strict=True):
                    if not qualified or not comparable or not result["qualification"]["eligible"] or end is None or result["method_sha256"] not in methods:
                        continue
                    found_energies.append(result["energy_eV"])
                    matched_any = False
                    for index in range(len(references)):
                        if matchers[index].matches_interface(end[1].cart_coords, end[0], reference_endpoints[index][0]):
                            matched_any = True
                            if index in low_indices:
                                hits.add(references[index]["basin_id"])
                    if not matched_any and not any(m.matches_interface(end[1].cart_coords, end[0], substrate)
                                                   for m, substrate in new_groups):
                        new_groups.append((ReferenceMatcher(slab, end[1], heavy_only=False), end[0]))
                # Fewer returned attempts do not establish a fixed-K trial.
                prefix_lineage = verify_selection_lineage(selection.get("selection_manifest"), attempts[:k], base=path.parent)
                measured = (qualified and comparable and context_matches and prefix_lineage["verified"] and
                            len(results) >= k and not incomparable and not pending_review and not input_mismatches)
                unmeasured = []
                if not qualified:
                    unmeasured.extend(reasons)
                if not comparable or not context_matches:
                    unmeasured.append("独立输入、种子、预算或选样策略与冻结来源链不一致。")
                if not prefix_lineage["verified"]:
                    unmeasured.extend(prefix_lineage["reasons"])
                if len(results) < k:
                    unmeasured.append("返回尝试不足 K。")
                if incomparable or input_mismatches:
                    unmeasured.append("存在方法或输入身份不可比的尝试；不将其统计为漏召回。")
                if pending_review:
                    unmeasured.append("部分数值收敛终点尚未完成科学审核。")
                costs = [r["cost"] for r in results[:k]]
                measurements.append({"K": k, "attempts_returned": min(k, len(results)),
                    "qualified_attempts": sum(r["qualification"]["eligible"] for r in results[:k]),
                    "low_energy_reference_denominator": len(low_indices) if qualified else None,
                    "hit_basins": sorted(hits), "recall": len(hits) / len(low_indices) if measured else None,
                    "DFT_basin_recall_measured": measured,
                    "unmeasured_reasons": unmeasured,
                    "method_incomparable_attempts": incomparable, "input_incomparable_attempts": input_mismatches,
                    "scientific_review_pending_attempts": pending_review,
                    "unqualified_calculation_attempts": sum(not r.get("numerically_relaxed", False) for r in results[:k]),
                    "lowest_known_basin_hit": bool(hits & minimum_ids) if measured else None,
                    "lowest_known_energy_deviation_eV": min(found_energies) - min(energies) if measured and found_energies else None,
                    "new_relaxed_endpoint_groups_count": len(new_groups) if measured else None,
                    "new_group_definition": "reviewed_DFT_endpoints_unmatched_to_declared_references;not_landscape_completeness",
                    "known_cpu_seconds": sum(c["cpu_seconds"] or 0 for c in costs),
                    "unknown_cpu_cost_attempts": sum(c["cpu_seconds"] is None for c in costs),
                    "known_wall_seconds": sum(c["wall_seconds"] or 0 for c in costs),
                    "unknown_wall_cost_attempts": sum(c["wall_seconds"] is None for c in costs)})
                report["DFT_basin_recall_measured"] |= measured
            row["selections"].append({"strategy": selection["strategy"], "seed": selection["seed"],
                "raw_pose_budget": selection["raw_pose_budget"], "same_independent_input": comparable,
                "selection_lineage": lineage, "lineage_context_matches": context_matches,
                "results": results, "metrics": measurements})
        row["model_validation"] = audit_model_predictions(case.get("model_validation_samples", []), read, path.parent,
                                                         ks=ks, energy_window_eV=energy_window_eV)
        report["cases"].append(row)
    report["summaries"] = summarize_dft_trials(report["cases"])
    return report


def summarize_dft_trials(cases):
    """Preserve every case in each split; unknown/missing trials do not vanish."""
    keys = {(row["split"], trial["strategy"], trial["seed"], trial["raw_pose_budget"], metric["K"])
            for row in cases for trial in row["selections"] for metric in trial["metrics"]}
    summaries = []
    for split, strategy, seed, budget, k in sorted(keys):
        relevant = [row for row in cases if row["split"] == split]
        metrics = []
        for row in relevant:
            selected = [m for t in row["selections"] if (t["strategy"], t["seed"], t["raw_pose_budget"]) == (strategy, seed, budget)
                        for m in t["metrics"] if m["K"] == k]
            if len(selected) > 1:
                raise ValueError("同一 case 的策略、种子、预算和 K 记录重复。")
            metrics.extend(selected)
        measured = len(metrics) == len(relevant) and all(m["DFT_basin_recall_measured"] for m in metrics)
        energy_errors = [m["lowest_known_energy_deviation_eV"] for m in metrics if m["lowest_known_energy_deviation_eV"] is not None]
        denominator = sum(m["low_energy_reference_denominator"] or 0 for m in metrics)
        summaries.append({"split": split, "strategy": strategy, "seed": seed, "raw_pose_budget": budget, "K": k,
            "declared_case_count": len(relevant), "returned_case_count": len(metrics),
            "measured_case_count": sum(m["DFT_basin_recall_measured"] for m in metrics),
            "declared_reference_basins": sum(r["declared_reference_basins"] for r in relevant),
            "DFT_basin_recall_measured": measured,
            "reference_low_energy_basin_recall": sum(len(m["hit_basins"]) for m in metrics) / denominator if measured and denominator else None,
            "lowest_known_basin_hit_rate": sum(m["lowest_known_basin_hit"] for m in metrics) / len(relevant) if measured else None,
            "mean_lowest_known_energy_deviation_eV": float(np.mean(energy_errors)) if measured and len(energy_errors) == len(relevant) else None,
            "new_relaxed_endpoint_groups_count": sum(m["new_relaxed_endpoint_groups_count"] for m in metrics) if measured else None})
    return summaries


def relative_energy_errors(reference, predicted):
    """Offset-independent pairwise energy errors; at least two geometries required."""
    reference, predicted = np.asarray(reference, dtype=float), np.asarray(predicted, dtype=float)
    if reference.shape != predicted.shape or reference.ndim != 1 or len(reference) < 2 or not np.isfinite([reference, predicted]).all():
        raise ValueError("相对能量误差需要至少两个对应且有限的能量。")
    # Every pairwise error is a difference of residuals. In sorted order
    # residual i contributes positively i times and negatively n-1-i times.
    residual = np.sort(predicted - reference)
    n = len(residual)
    pairs = n*(n-1)//2
    centered = residual - residual.mean()
    return {"pair_count": pairs, "MAE_eV": float((2*np.arange(n)-n+1) @ centered / pairs),
            "RMSE_eV": float(np.sqrt(n * (centered @ centered) / pairs)),
            "maximum_absolute_error_eV": float(residual[-1]-residual[0])}


def ranking_diagnostics(reference, predicted, *, ks, energy_window_eV):
    """Matched geometries only. A truncated panel cannot measure pipeline attrition."""
    from scipy.stats import rankdata
    ref, pred = np.asarray(reference, dtype=float), np.asarray(predicted, dtype=float)
    if (ref.ndim != 1 or ref.shape != pred.shape or len(ref) < 2 or not np.isfinite([ref, pred]).all() or not ks
            or not np.isfinite(energy_window_eV) or energy_window_eV < 0
            or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks)):
        raise ValueError("排序审核需要可比的有限能量、非负窗口和正整数 K。")
    rho = (float(np.corrcoef(rankdata(ref), rankdata(pred))[0, 1])
           if np.ptp(ref) and np.ptp(pred) else None)
    low = ref <= ref.min() + energy_window_eV
    cutoffs = []
    for k in sorted(set(ks)):
        # Do not invent an order inside a tie at the cut, or silently use a smaller K.
        reason = None
        if k > len(ref):
            reason = "insufficient_pairs"
        else:
            mask = pred <= np.partition(pred, k-1)[k-1]
            if mask.sum() != k:
                reason = "tied_cutoff"
        cutoffs.append({"K": k, "unmeasured_reason": reason,
                        "missed_low_count": None if reason else int((low & ~mask).sum()),
                        "missed_low_fraction": None if reason else float((~mask)[low].mean()),
                        "best_energy_gap_eV": None if reason else float(ref[mask].min()-ref.min())})
    return {"spearman_rho": rho, "low_count": int(low.sum()), "energy_window_eV": energy_window_eV,
            "cutoffs": cutoffs, "scope": "matched_geometry_panel_only",
            "pipeline_false_elimination_measured": False, "DFT_basin_recall_measured": False}


def audit_model_predictions(samples, read_dft, base, *, ks=(5, 10, 20), energy_window_eV=.25):
    """Measure only matching, reviewed real prediction/DFT geometry pairs. No models are run or enabled."""
    from .provenance import file_identity
    groups, excluded = {}, []
    for sample in samples:
        try:
            dft = read_dft(sample["dft"])
            prediction_path = Path(base) / sample["prediction"]["path"]
            if file_identity(prediction_path)["sha256"] != sample["prediction"]["sha256"]:
                raise ValueError("模型预测文件散列不符。")
            prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
            if (not dft["qualification"]["eligible"] or dft.get("synthetic") or prediction.get("synthetic") is not False
                    or prediction.get("source_kind") != "existing_model_evaluation"
                    or not sample.get("reviewed_by") or not sample.get("evidence")):
                raise ValueError("缺少真实合格 DFT、模型预测或独立审核证据。")
            if (not dft.get("final_geometry_sha256") or not dft.get("method_sha256")
                    or prediction.get("geometry_sha256") != dft.get("final_geometry_sha256")
                    or prediction.get("reference_method_sha256") != dft.get("method_sha256")):
                raise ValueError("模型与 DFT 几何、原子顺序或参考方法不可比。")
            model = prediction.get("scientific_model_id")
            weights = prediction.get("weights_sha256", "")
            if (not isinstance(model, str) or not model or not isinstance(weights, str) or len(weights) != 64
                    or any(c not in "0123456789abcdef" for c in weights)):
                raise ValueError("模型科学身份或权重指纹缺失。")
            forces, target = np.asarray(prediction["forces_eV_A"], dtype=float), np.asarray(dft["forces_eV_A"], dtype=float)
            energy = float(prediction["energy_eV"])
            full = Structure.from_dict(dft["final_structure"])
            if (forces.shape != target.shape or forces.shape != (len(full), 3)
                    or not np.isfinite([forces, target]).all() or not np.isfinite([energy, dft["energy_eV"]]).all()):
                raise ValueError("模型返回的能量、力或原子对应无效。")
            composition = tuple(str(site.specie) for site in full)
            cell = tuple(full.lattice.matrix.ravel())
            key = (model, weights, dft["method_sha256"], composition, cell)
            group = groups.setdefault(key, {"reference": [], "prediction": [], "force_errors": [], "geometries": set()})
            if dft["final_geometry_sha256"] in group["geometries"]:
                raise ValueError("相同模型和 DFT 几何重复，不能扩大验证样本数。")
            group["geometries"].add(dft["final_geometry_sha256"])
            group["reference"].append(dft["energy_eV"])
            group["prediction"].append(energy)
            group["force_errors"].extend((forces - target).ravel().tolist())
        except (OSError, ValueError, KeyError, TypeError) as error:
            excluded.append(str(error))
    results = []
    for (model, weights, method, composition, cell), group in groups.items():
        errors = np.asarray(group["force_errors"])
        results.append({"scientific_model_id": model, "weights_sha256": weights, "reference_method_sha256": method,
            "ordered_species": list(composition), "cell_angstrom": np.asarray(cell).reshape(3, 3).tolist(),
            "geometry_count": len(group["reference"]),
            "relative_energy_measured": len(group["reference"]) >= 2, "forces_measured": True,
            "relative_energy": relative_energy_errors(group["reference"], group["prediction"]) if len(group["reference"]) >= 2 else None,
            "ranking": ranking_diagnostics(group["reference"], group["prediction"], ks=ks,
                energy_window_eV=energy_window_eV) if len(group["reference"]) >= 2 else None,
            "force_component_MAE_eV_A": float(np.mean(np.abs(errors))),
            "force_component_RMSE_eV_A": float(np.sqrt(np.mean(errors ** 2))),
            "force_component_count": len(errors), "force_scope": "ordered_all_atom_Cartesian_components",
            "scope": "declared_reviewed_geometries_only;not_general_model_qualification"})
    return {"measured": bool(results), "groups": results, "excluded_samples": excluded,
            "automatically_changes_model_applicability": False}


def audit_case(case, *, policy="chon", budget=256, rmsd_limit=.75, max_displacement_limit=1.25,
               site_sampling_policy="all"):
    from .coverage_assessment import DirectionVisits
    start = time.perf_counter()
    slab, molecule = load_reference(case)
    settings = SamplingOptions.from_dict({"chemistry_policy": policy, "conformers": 1,
                                         "site_sampling_policy": site_sampling_policy,
                                         "distance_scales": [1.], "off_symmetry": 0,
                                         "free_orientations": 4, "budget_per_stratum": 16,
                                         "azimuths": [0, 90, 180, 270], "tilts": [0, 45, 90, 135, 180],
                                         "rolls": [0, 90, 180, 270], "max_candidates": budget})
    settings._generation_work = {"fit_evaluations": 0}
    from adsorption_support.sites import enumerate_periodic_sites
    sites = enumerate_periodic_sites(slab, off_symmetry=0)
    visits = settings._direction_visits = DirectionVisits(
        sites, distinguish_patterns=settings.site_sampling_policy == "depth_v1")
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
              "settings": asdict(settings), "status": "completed",
              "generation_work": settings._generation_work,
              "screening_work": screen.diagnostics,
              "contact_status_counts": {}, "successful_repairs": 0}
    try:
        streams = pose_streams(molecule, sites, modes, settings, slab=slab)
        visits.plan(streams)
        if not streams:
            result["status"] = "no_streams"
            return result
        _, allocations = _plan(streams, settings)
    except ValueError as error:
        result.update(status="insufficient_budget", error=str(error))
        result["wall_seconds"] = time.perf_counter() - start
        return result
    matcher = ReferenceMatcher(slab, molecule)
    result["molecular_mapping"] = matcher.mapping_info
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
        visits.observe(pose)
        pending.append(si)
        for variant in screen.variants(pose, case["molecular_symbols"], molecule=molecule):
            visits.screen(pose["site"], variant)
            result["checked"] += 1
            if variant["reason"] is not None:
                continue
            result["retained_pose_count"] += 1
            status = variant["metrics"]["contact_status"]
            result["contact_status_counts"][status] = result["contact_status_counts"].get(status, 0) + 1
            result["successful_repairs"] += bool(variant.get("repair") and variant["repair"].get("success"))
            measured, match = matcher.geometry_evidence(variant["coords"], rmsd_limit=rmsd_limit,
                                                        max_displacement_limit=max_displacement_limit)
            if measured < best:
                best = measured
            if match is not None:
                result.setdefault("matching_witness", {**match, "checked_variant": result["checked"]})
                result["covered"] = True
    for stream in streams:
        stream["close"]()
    result["physical_visits"] = visits.summary(raw_budget_reached=result["sampled"] >= budget)
    if not result["covered"] and not matcher.mapping_info["exhaustive"]:
        result.update(status="incomplete_mapping", covered=None)
    if np.isfinite(best[0]):
        result.update(best_rmsd=best[0], best_max_displacement=best[1])
    result["wall_seconds"] = time.perf_counter() - start
    return result


def audit_references(path=DEFAULT_REFERENCES, *, budgets=(256,), policies=("geometry", "chon"), split=None,
                     site_sampling_policy="all"):
    raw = _canonical_reference_bytes(path)
    source = json.loads(raw)
    cases = [case for case in source["cases"] if split is None or case["split"] == split]
    results = [audit_case(case, policy=policy, budget=budget, site_sampling_policy=site_sampling_policy)
               for budget in budgets for policy in policies for case in cases]
    summaries = []
    for budget in budgets:
        for policy in policies:
            group = [row for row in results if row["budget"] == budget and row["policy"] == policy]
            completed = [row for row in group if row["status"] == "completed"]
            summaries.append({"budget": budget, "policy": policy, "reference_count": len(group),
                              "reference_filter_rejections": sum(row["reference_filter_reason"] is not None for row in group),
                              "geometry_coverage_count": (None if any(row["covered"] is None for row in group)
                                                          else sum(row["covered"] for row in completed)),
                              "geometry_coverage_denominator": len(group),
                              "status_counts": dict(Counter(row["status"] for row in group))})
    split_summaries = []
    for split_name in sorted({row["split"] for row in results}):
        for budget in budgets:
            for policy in policies:
                group = [r for r in results if (r["split"], r["budget"], r["policy"]) == (split_name, budget, policy)]
                split_summaries.append({"split": split_name, "budget": budget, "policy": policy,
                    "declared_cases": len(group), "completed": sum(r["status"] == "completed" for r in group),
                    "geometry_covered": (None if any(r["covered"] is None for r in group)
                                         else sum(r["covered"] for r in group)),
                    "actual_draws": sum(r["sampled"] for r in group),
                    "fit_evaluations": sum(r["generation_work"]["fit_evaluations"] for r in group),
                    "wall_seconds": sum(r.get("wall_seconds", 0.) for r in group)})
    return {"schema": "adsorption-reference-audit-1", "scientific_defaults_version": SCIENTIFIC_DEFAULTS_VERSION,
            "code_sha256": source_hashes(Path(__file__).resolve().parent.parent),
            "reference_sha256": hashlib.sha256(raw).hexdigest(), "source_doi": source["source_doi"],
            "experiment": "placement_only_using_deposited_adsorbate_geometry_on_deposited_substrate",
            "thresholds_angstrom": {"heavy_atom_rmsd": .75, "maximum_displacement": 1.25},
            "new_DFT_calculations": 0, "DFT_basin_recall_measured": False,
            "selection_or_relaxation_budget_K": None, "summaries": summaries,
            "split_summaries": split_summaries, "results": results}
