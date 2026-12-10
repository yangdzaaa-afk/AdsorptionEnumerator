"""Edge contracts and budget regions must not claim additional equivalences."""
from copy import deepcopy

import numpy as np
import pytest
from pymatgen.core import Lattice, Molecule, Structure
from rdkit import Chem
from scipy.spatial.transform import Rotation

from adsorption_support.binding import _direction_budget_groups
from adsorption_support.equivalence import ContactEquivalence
from adsorption_support.geometry import SamplingOptions


@pytest.mark.parametrize("three_edges", [False, True])
def test_distance_contract_follows_the_actual_anchor_and_endpoint_permutation(three_edges):
    slab = Structure(Lattice.cubic(20), ["Cu", "Zn", "Ag"], [[0, 0, 5], [2, 1, 5], [4, 2, 5]], coords_are_cartesian=True)
    graph = Chem.MolFromSmiles("OC(O)O" if three_edges else "O=C=O")
    molecule = Molecule(["O", "C", "O"]+(["O"] if three_edges else []),
                        [[0, 0, 7], [1, 0, 7], [2, 0, 7]]+([[1, 1, 8]] if three_edges else []),
                        properties={"source_molblock": Chem.MolToMolBlock(graph)})
    matcher = ContactEquivalence(slab, molecule, 1e-7, approximate=True,
                                 contact_tolerance=1e-7, edge_contract=True)
    edges = [{"molecule_index": i, "surface_index": j, "image": [0, 0, 0],
              "target_distance": d, "interval": [d-.1, d+.1]}
             for i, j, d in [(0, 0, 1.8), (2, 1, 2.1)]+([(3, 2, 2.4)] if three_edges else [])]
    assert matcher.match_or_add(molecule.cart_coords, edges, normal=[0, 0, 1]) is None
    swapped = deepcopy(edges)
    swapped[0]["surface_index"], swapped[1]["surface_index"] = 1, 0
    permutation = [2, 1, 0]+([3] if three_edges else [])
    assert matcher.match_or_add(molecule.cart_coords[permutation], swapped, normal=[0, 0, 1], add=False) is None
    swapped[0]["target_distance"], swapped[1]["target_distance"] = 2.1, 1.8
    swapped[0]["interval"], swapped[1]["interval"] = edges[1]["interval"], edges[0]["interval"]
    assert matcher.match_or_add(molecule.cart_coords[permutation], swapped, normal=[0, 0, 1], add=False)
    assert matcher.match_or_add(molecule.cart_coords, edges, normal=[1, 0, 0], add=False) is None


def test_endpoint_tolerance_is_independent_of_substrate_mapping_tolerance():
    slab = Structure(Lattice.cubic(20), ["Cu", "Cu"], [[0, 0, 5], [0.000002, 0, 5]], coords_are_cartesian=True)
    molecule = Molecule(["O"], [[0, 0, 7]])
    matcher = ContactEquivalence(slab, molecule, 1e-7, approximate=True,
                                 contact_tolerance=1e-7, edge_contract=True)
    edge = {"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0],
            "target_distance": 2., "interval": [1.9, 2.1]}
    matcher.match_or_add(molecule.cart_coords, [edge])
    assert matcher.match_or_add(molecule.cart_coords, [dict(edge, surface_index=1)], add=False) is None


def test_regions_retain_individual_evidence_without_numbered_direction_strata():
    sites = []
    for i, count in ((0, 15), (1, 1)):
        normals = [[j*.001, 0, 1] for j in range(count)]
        sites.append({"site_id": str(i), "environment": "same", "normals": normals,
                      "normal_labels": ["spatial_probe"]*count,
                      "direction_evidence": [{"certificate": f"{i}:{j}"} for j in range(count)]})
    assert len(_direction_budget_groups(sites)) == 15
    groups = _direction_budget_groups(sites, "regions_v1")
    assert len(groups) == 1
    members = next(iter(groups.values()))
    assert len(members) == 2
    assert sum(len(m["_direction_members"]) for m in members) == 16
    assert {d["direction_evidence"][0]["certificate"] for m in members for d in m["_direction_members"]} == {
        f"{i}:{j}" for i, count in ((0, 15), (1, 1)) for j in range(count)}


def test_direction_regions_rotate_with_the_structure_and_cell():
    cell = np.diag([7., 9., 20.])
    slab = Structure(Lattice(cell), ["Cu"], [[0, 0, 5]], coords_are_cartesian=True)
    directions = [[0., 0., 1.], [1., 0., 0.], [.5, -.5, .7]]
    sites = [{"normals": directions}]
    rotation = Rotation.from_rotvec([.2, .8, -.3]).as_matrix()
    rotated = Structure(Lattice(cell @ rotation.T), ["Cu"], slab.cart_coords @ rotation.T, coords_are_cartesian=True)
    before = _direction_budget_groups(sites, "regions_v1", slab)
    after = _direction_budget_groups([{"normals": (np.asarray(directions) @ rotation.T).tolist()}], "regions_v1", rotated)
    assert sorted(s["direction_budget_region"] for values in before.values() for s in values) == sorted(
        s["direction_budget_region"] for values in after.values() for s in values)
    assert SamplingOptions.from_dict({"direction_budget_policy": "方向区域共享预算（实验）"}).direction_budget_policy == "regions_v1"


def test_direction_regions_share_one_stratum_and_open_only_visited_children(monkeypatch):
    from itertools import islice, product
    from adsorption_support import binding
    calls = []
    def proposals(conformer, site, mode, options, rng, *args):
        calls.append((site["site_index"], site["direction_budget_region"]))
        yield {"site": site}
    monkeypatch.setattr(binding, "_site_poses", proposals)
    directions = [list(v) for v in product((-1., 0., 1.), repeat=3) if any(v)]
    sites = [{"site_type": "ontop", "site_index": i, "coordinate": [i*3., 0, 0], "environment": "same",
              "normals": directions, "surface_atoms": [{"index": i, "element": "Cu", "image": [0, 0, 0],
                                                         "coordinate": [i*3., 0, 0]}]} for i in range(25)]
    options = SamplingOptions(direction_budget_policy="regions_v1", max_candidates=20,
                              distance_scales=(1.,), chemistry_policy="geometry")
    streams = binding.pose_streams(Molecule(["O"], [[0, 0, 0]]), sites,
                                   [{"kind": "single", "anchors": (0,)}], options)
    assert len(streams) == 1 and not calls
    assert streams[0]["site_count"] == 25 and streams[0]["direction_count"] == 25*26
    assert len(list(islice(streams[0]["generator"], 20))) == len(calls) == 20
    assert len({sector for _, sector in calls}) == 20
    assert streams[0]["preparation"]["constructed"] == 20
    streams[0]["close"]()
    assert streams[0]["preparation"]["active"] == 0


def test_final_particle_gate_includes_exported_periodic_images():
    from adsorption_support.screening import ContactScreen, periodic_export_screen
    slab = Structure(Lattice(np.eye(3)*10, pbc=(False, False, False)), ["Cu"], [[.5, .5, .5]], coords_are_cartesian=True)
    options = SamplingOptions(geometry_mode="particle")
    screen = ContactScreen(slab, options)
    pose = {"coords": np.array([[9.5, .5, .5]]), "normal": np.array([1., 0., 0.]),
            "contacts": [], "mode": {"kind": "free", "anchors": ()}, "flags": []}
    assert screen.evaluate(pose["coords"], ["O"], [])[0] is None
    variants = list(screen.final_variants(pose, ["O"], export_screen=periodic_export_screen(slab, options)))
    assert variants[0]["reason"] == "periodic_collision"
    assert "particle_export_periodic_overlap" in variants[0]["flags"]


def test_audit_controls_have_same_budget_and_record_unvisited_without_mutating_sites():
    from ase.build import fcc111
    from pymatgen.io.ase import AseAtomsAdaptor
    from adsorption_support.site_backends import enumerate_joint_sites
    from adsorption_support.site_catalog import json_value, _site_id
    from tools.audit_site_quality import audit_case
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10.))
    sites, _ = enumerate_joint_sites(slab, backends=("native", "spatial"), off_symmetry=0)
    for site in sites:
        site["site_id"] = _site_id(site)
    metadata = {"sites": [{k: v for k, v in site.items() if k != "exposed_surface_indices"} for site in sites],
                "exposed_surface_indices": {"top": sorted({i for site in sites for i in site["exposed_surface_indices"]})}}
    before = json_value(metadata)
    result = audit_case({"case_id": "control", "split": "development", "sampling": {"geometry_mode": "slab"}},
        metadata, Molecule(["O"], [[0, 0, 0]]), slab, budget=3, site_limit=1,
        options=SamplingOptions(max_candidates=3, budget_per_stratum=3, chemistry_policy="geometry",
                                binding_kinds=("single",), max_denticity=1, distance_scales=(1.,)))
    assert json_value(metadata) == before
    assert all(row["actual_raw_poses"] <= 3 for row in result["sites"])
    assert any(row["geometry_outcome"] == "not_visited" for row in result["sites"])
    assert any(row["actual_raw_poses"] > 0 for row in result["sites"] if row["control_group"] == "native_control")
    assert all(row["physical_inaccessibility"] == "not_established_for_this_adsorbate" for row in result["sites"])


def test_native_audit_control_cannot_borrow_a_spatial_direction():
    from adsorption_support.tests.test_site_quality_scope import slab_and_records
    from adsorption_support.site_backends import merge_sites
    from tools.audit_site_quality import native_controls
    slab, native, spatial = slab_and_records()
    merged = merge_sites(slab, [native, spatial])[0]
    merged["site_id"] = "same_physical_bridge"
    control = native_controls([merged])[0]
    assert np.allclose(control["normals"], native["normals"])
    assert control["flags"] == native["flags"]
    assert all(e["sources"] == ["native"] for d in control["direction_evidence"] for e in d["observations"])
    assert control["exposed_surface_indices"] == merged["exposed_surface_indices"]


def test_actual_finite_fits_of_periodic_seeds_are_compared_before_reduction(monkeypatch):
    from adsorption_support import binding
    from adsorption_support.flexible import fit_contact_torsions
    from adsorption_support.geometry import SubstrateSymmetry
    slab = Structure(Lattice.cubic(20), ["Cu", "Zn"], [[0, 0, 5], [3.6, .2, 5]], coords_are_cartesian=True)
    graph = Chem.MolFromSmiles("OCCN")
    molecule = Molecule(["O", "C", "C", "N"], [[0, 0, 7.4], [1, .5, 7], [2, .7, 7], [3.3, .3, 7.5]],
                        properties={"source_molblock": Chem.MolToMolBlock(graph)})
    site = {"side": "top", "normals": [[0, 0, 1]], "surface_atoms": []}
    contacts = [{"molecule_index": i, "surface_index": j, "image": [0, 0, 0],
                 "target_distance": d, "interval": [d-.2, d+.2]} for i, j, d in ((0, 0, 2.), (3, 1, 2.2))]
    mode = {"kind": "pair", "anchors": [0, 3]}
    first = {"coords": molecule.cart_coords, "contacts": contacts, "normal": np.array([0., 0., 1.]),
             "site": site, "mode": mode, "flags": []}
    second = deepcopy(first)
    second["coords"] += slab.lattice.matrix[0]
    for edge in second["contacts"]:
        edge["image"][0] += 1
    fitted = [fit_contact_torsions(p["coords"], graph, p["contacts"], slab, p["normal"], max_evaluations=4)[0]
              for p in (first, second)]
    difference = np.max(np.linalg.norm(fitted[1]-slab.lattice.matrix[0]-fitted[0], axis=1))
    monkeypatch.setattr(binding, "_pair_poses", lambda *a, **k: iter([first, second]))
    options = SamplingOptions(joint_torsions=True, torsion_max_evaluations=4, site_sampling_policy="representative_first_v1")
    options._substrate_symmetry = SubstrateSymmetry(slab)
    options._prefit_registry = {"archives": {}, "count": 0, "work": {"proposed": 0, "omitted": 0, "archive_limit_retained": 0}}
    actual = list(binding._site_poses(molecule, site, mode, options, np.random.default_rng(17), [], None,
                                     binding._PeriodicSurfaceSearch(slab, [site])))
    assert len(actual) == (1 if difference <= 1e-7 else 2)
    assert options._prefit_registry["work"]["fit_verification_required"] == 1
    assert np.max(np.abs(actual[0]["coords"]-fitted[0])) < 1e-8
