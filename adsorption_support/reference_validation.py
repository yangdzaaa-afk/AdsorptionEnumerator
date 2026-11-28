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

from adsorption_support.binding import _graph, enumerate_binding_modes, pose_streams
from adsorption_support.chemistry import annotate_surface_sites, apply_chemistry_policy, chemical_anchor_rejection
from adsorption_support.equivalence import graph_permutations
from adsorption_support.geometry import SamplingOptions, SurfaceDeduplicator, surface_frame, unwrap_slab
from adsorption_support.matching import add_surface_donor_modes, add_weak_contact_modes
from adsorption_support.pipeline import _plan, _redistribute_budget, SCIENTIFIC_DEFAULTS_VERSION
from adsorption_support.screening import ContactScreen
from adsorption_support.provenance import source_hashes


DEFAULT_REFERENCES = Path(__file__).with_name("reference_data") / "catbench_chon24.json"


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

    def __init__(self, slab, molecule):
        self.slab = slab
        self.reference = np.asarray(molecule.cart_coords)
        self.heavy = [i for i, atom in enumerate(molecule) if atom.specie.symbol != "H"] or list(range(len(molecule)))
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
