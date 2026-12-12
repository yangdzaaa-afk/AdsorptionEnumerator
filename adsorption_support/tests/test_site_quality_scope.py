"""A merged identity must retain direction-specific evidence and search scope."""
from copy import deepcopy

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from adsorption_support import site_backends
from adsorption_support.binding import _PeriodicSurfaceSearch
from adsorption_support.site_catalog import json_value


def slab_and_records():
    slab = Structure(Lattice.cubic(20), ["Cu"]*3, [[0, 0, 5], [2.5, 0, 5], [5., 0, 5]],
                     coords_are_cartesian=True)
    endpoints = [{"index": i, "image": [0, 0, 0], "element": "Cu", "coordinate": slab[i].coords} for i in (0, 1)]
    native = {"side": "top", "site_type": "bridge", "coordinate": [1.25, 0, 5],
        "surface_atoms": endpoints, "normals": [[0., 0., 1.]], "normal_labels": ["top"],
        "sources": ["native"], "exposed_surface_indices": [0, 1], "flags": ["native_patch"],
        "environment": "native_env", "budget_features": {"origin": "native"}}
    spatial = deepcopy(native)
    spatial.update(sources=["spatial"], normals=[[0., 0., 1.], [1., 0., 0.]],
        normal_labels=["probe_up", "probe_side"], exposed_surface_indices=[0, 1, 2], flags=["probe_patch"],
        environment="spatial_env", accessibility={"status": "finite_range_accessible", "probe_radius_A": 1.2})
    return slab, native, spatial


def test_merge_preserves_flags_exposure_and_direction_evidence_independent_of_order():
    slab, native, spatial = slab_and_records()
    first = site_backends.merge_sites(slab, [native, spatial])
    second = site_backends.merge_sites(slab, [spatial, native])
    assert json_value(first) == json_value(second)
    merged = first[0]
    assert merged["flags"] == ["native_patch", "probe_patch"]
    assert merged["exposed_surface_indices"] == [0, 1, 2]
    assert {s for e in merged["site_evidence"] for s in e["sources"]} == {"native", "spatial"}
    upward = next(d for d in merged["direction_evidence"] if np.dot(d["normal"], [0, 0, 1]) > .99)
    assert {s for e in upward["observations"] for s in e["sources"]} == {"native", "spatial"}
    assert any(e["accessibility"]["probe_radius_A"] == 1.2 for e in upward["observations"]
               if e.get("accessibility"))
    side = next(d for d in merged["direction_evidence"] if np.dot(d["normal"], [1, 0, 0]) > .99)
    assert all(e["sources"] == ["spatial"] for e in side["observations"])


def test_limited_audit_alternates_sources_then_environments():
    from tools.audit_site_quality import audit_order
    sites = [{"site_id": i, "sources": [source], "budget_group": env}
             for i, (source, env) in enumerate([("a", 0), ("a", 0), ("a", 1), ("b", 0)])]
    assert [s["site_id"] for s in audit_order(reversed(sites))] == [0, 3, 2, 1]


def test_backend_coverage_distinguishes_topology_environment_and_actual_match():
    from adsorption_support.search_benchmark import site_candidate_audit
    slab, native, spatial = slab_and_records()
    merged = site_backends.merge_sites(slab, [native, spatial])[0]
    sites = [dict(merged, site_id=str(i), budget_group=str(i)) for i in range(3)]
    records = [{"reference_site_id": str(i), "geometry_valid": True, "contact_status": status}
               for i, status in enumerate(("contact_preserved", "contact_lost"))]
    report = site_candidate_audit(sites, records)["by_source"]["spatial"]
    coverage = report["all_contributions"]["coverage"]
    assert coverage["proposed"] == {"sites": 3, "topologies": 1, "environments": 3}
    assert coverage["sampled"]["environments"] == 2
    assert coverage["target_preserved"]["sites"] == 1
    assert report["exclusive_contributions"]["sites"] == 0


def test_merged_new_exposure_reaches_actual_multidentate_neighbor_search():
    slab, native, spatial = slab_and_records()
    merged = site_backends.merge_sites(slab, [native, spatial])
    search = _PeriodicSurfaceSearch(slab, merged)
    found = search.neighbors(merged[0]["surface_atoms"][0], 6., merged[0])
    assert any(atom["index"] == 2 for atom in found)


def test_nearby_direction_cannot_inherit_a_different_ray_certificate():
    slab, native, spatial = slab_and_records()
    angle = .01
    spatial.update(normals=[[np.sin(angle), 0., np.cos(angle)]], normal_labels=["probe_tilted"],
                   accessibility={"status": "verified_accessible", "probe_radius_A": 1.2})
    merged = site_backends.merge_sites(slab, [native, spatial])[0]
    assert len(merged["normals"]) == 2
    for direction in merged["direction_evidence"]:
        for evidence in direction["observations"]:
            if evidence.get("accessibility"):
                np.testing.assert_allclose(direction["normal"], evidence["normal"], atol=1e-7)
    assert merged["quality_summary"]["verified_accessible_directions"] == 1


def test_independent_spatial_does_not_call_native(monkeypatch):
    slab, _, _ = slab_and_records()
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise AssertionError("an unrequested Native backend must not execute")
    monkeypatch.setattr(site_backends, "enumerate_periodic_sites", fail)
    sites, info = site_backends.enumerate_joint_sites(slab, backends=("spatial",), off_symmetry=0)
    assert sites and info["surface_selection"]["spatial"] == "independent_3D_probe"
    assert not calls


def test_native_failure_does_not_block_spatial_and_marks_dependents(monkeypatch):
    slab, _, _ = slab_and_records()
    def fail(*args, **kwargs):
        raise RuntimeError("injected Native geometry failure")
    monkeypatch.setattr(site_backends, "enumerate_periodic_sites", fail)
    sites, info = site_backends.enumerate_joint_sites(slab, backends=("native", "spatial", "voronoi"), off_symmetry=0)
    assert sites
    assert info["backends"]["native"]["status"] == "failed"
    assert info["backends"]["voronoi"]["top"]["status"] == "dependency_missing"
    assert info["backends"]["spatial"]["top"]["status"] == "completed"


def test_shared_probe_contacts_all_unequal_endpoints_and_rejects_parallel_approach():
    from adsorption_support.sites import _common_probe_center
    positions = np.array([[0., 0., 0.], [2.7, 0., .3]])
    radii = np.array([1.32, 1.45])+1.2
    start, normal = _common_probe_center(positions, radii, np.array([0., 0., 1.]))
    np.testing.assert_allclose(np.linalg.norm(start-positions, axis=1), radii, atol=1e-10)
    assert abs(normal @ (positions[1]-positions[0])) < 1e-10
    assert _common_probe_center(positions, radii, positions[1]-positions[0]) is None


def test_probe_with_an_open_route_above_one_atom_is_not_joint_contact():
    from adsorption_support.sites import _common_probe_center
    positions = np.array([[0., 0., 0.], [0., 0., 3.]])
    start = np.array([0., 0., 5.52])
    gaps = np.linalg.norm(start-positions, axis=1)-2.52
    assert gaps[0] == pytest.approx(3.) and gaps[1] == pytest.approx(0.)
    assert _common_probe_center(positions, np.array([2.52, 2.52]), np.array([0., 0., 1.])) is None


def test_periodic_horizontal_probe_is_finite_range_while_vacuum_exit_is_verified():
    from adsorption_support.sites import _probe_path
    from adsorption_support.geometry import _radii
    slab, _, _ = slab_and_records()
    context = site_backends._Context(slab, [], sides=("top",))
    radii = _radii([a["element"] for a in context.cloud_atoms])
    horizontal = _probe_path(context, np.array([0., 0., 9.]), np.array([1., 0., 0.]), radii, 1.2)
    vertical = _probe_path(context, np.array([0., 0., 7.52]), np.array([0., 0., 1.]), radii, 1.2)
    assert horizontal["status"] == "finite_range_accessible"
    assert vertical["status"] == "verified_accessible"
    assert vertical["obstacle_scope"] == "all_images_intersecting_vacuum_exit_segment"


def test_third_atom_can_shield_an_otherwise_feasible_two_endpoint_probe():
    from adsorption_support.sites import _common_probe_center, _probe_path
    from adsorption_support.geometry import _radii
    positions = np.array([[0., 0., 5.], [2.5, 0., 5.]])
    start, direction = _common_probe_center(positions, np.array([2.52, 2.52]), np.array([0., 0., 1.]))
    slab = Structure(Lattice.cubic(20), ["Cu"]*3, np.vstack((positions, start)), coords_are_cartesian=True)
    context = site_backends._Context(slab, [], sides=("top",))
    radii = _radii([a["element"] for a in context.cloud_atoms])
    assert _probe_path(context, start, direction, radii, 1.2) is None


@pytest.mark.parametrize("distinct_fit", [False, True])
def test_multidentate_reduction_verifies_torsion_fit_and_keeps_distinct_images(monkeypatch, distinct_fit):
    from adsorption_support import binding, flexible
    from adsorption_support.geometry import SamplingOptions, SubstrateSymmetry
    from pymatgen.core import Molecule
    from rdkit import Chem
    slab, native, _ = slab_and_records()
    molecule = Molecule(["O", "C", "C", "O"], [[0., 0., 7.], [.8, .7, 7.], [1.7, .7, 7.], [2.5, 0., 7.]],
                        properties={"source_molblock": Chem.MolToMolBlock(Chem.MolFromSmiles("OCCO"))})
    mode = {"kind": "pair", "anchors": [0, 3]}
    contacts = [{"molecule_index": m, "surface_index": s, "image": [0, 0, 0],
                 "interval": [1.8, 2.3], "target_distance": 2.} for m, s in [(0, 0), (3, 1)]]
    first = {"coords": molecule.cart_coords, "contacts": contacts, "normal": np.array([0., 0., 1.]),
             "site": native, "mode": mode, "flags": []}
    duplicate = deepcopy(first)
    duplicate["coords"] += slab.lattice.matrix[0]
    for edge in duplicate["contacts"]:
        edge["image"][0] += 1
    different = deepcopy(duplicate)
    different["contacts"][1]["image"][0] += 1
    monkeypatch.setattr(binding, "_pair_poses", lambda *a, **k: iter([first, duplicate, different]))
    calls = []
    def fit(coords, *args, **kwargs):
        calls.append(1)
        if distinct_fit and len(calls) == 2:
            coords = coords.copy()
            coords[0] += [.2, .1, .05]
        return coords, {"status": "reference_retained"}
    monkeypatch.setattr(flexible, "fit_contact_torsions", fit)
    options = SamplingOptions(joint_torsions=True, site_sampling_policy="representative_first_v1")
    options._substrate_symmetry = SubstrateSymmetry(slab)
    work = {"proposed": 0, "omitted": 0, "archive_limit_retained": 0}
    options._prefit_registry = {"archives": {}, "count": 0, "work": work}
    periodic = binding._PeriodicSurfaceSearch(slab, [native])
    poses = list(binding._site_poses(molecule, native, mode, options, np.random.default_rng(17), [], None, periodic))
    assert len(poses) == (3 if distinct_fit else 2) and len(calls) == 3
    assert work["proposed"] == 6 and work["omitted"] == (0 if distinct_fit else 1)
    assert work["fit_verification_required"] == 1
    assert work.get("postfit_omitted", 0) == (0 if distinct_fit else 1)
    assert work.get("fitted_distinct_retained", 0) == int(distinct_fit)


def test_unverified_patch_does_not_promote_its_shielded_endpoints_to_exposed_atoms():
    slab, _, spatial = slab_and_records()
    spatial["exposed_surface_indices"] = []
    spatial["quality"] = {"common_contact": "not_verified"}
    site = site_backends.merge_sites(slab, [spatial])[0]
    assert site["exposed_surface_indices"] == []
    assert site["surface_atoms"]  # The exploratory topology remains reviewable.


@pytest.mark.parametrize("backend", ["pymatgen", "acat", "autoadsorbate"])
def test_independent_backends_complete_without_native_and_supply_their_own_exposure(monkeypatch, backend):
    from pathlib import Path
    from importlib.util import find_spec
    from ase.build import fcc111
    from pymatgen.io.ase import AseAtomsAdaptor
    if backend != "pymatgen" and not (Path(__file__).parents[2]/".backends/site-tools"/backend).is_dir() and find_spec(backend) is None:
        pytest.skip("optional site algorithm not installed")
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10.))
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise AssertionError("unrequested Native must not execute")
    monkeypatch.setattr(site_backends, "enumerate_periodic_sites", fail)
    sites, info = site_backends.enumerate_joint_sites(slab, backends=(backend,), off_symmetry=0)
    assert sites and info["backends"][backend]["top"]["status"] == "completed"
    assert all(site["exposed_surface_indices"] for site in sites)
    assert not calls


def test_acat_worker_uses_current_numpy_membership_without_modifying_numpy():
    import json
    from pathlib import Path
    import subprocess
    import sys
    from importlib.util import find_spec
    from ase.build import fcc111
    root = Path(__file__).parents[2]
    package_path = root/".backends/site-tools"
    if not (package_path/"acat").is_dir() and find_spec("acat") is None:
        pytest.skip("optional ACAT not installed")
    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=10.)
    request = {"backend": "acat", "symbols": atoms.get_chemical_symbols(),
               "positions": atoms.positions.tolist(), "cell": atoms.cell.tolist(),
               "pbc": atoms.pbc.tolist(), "package_path": str(package_path) if package_path.is_dir() else None}
    script = """import numpy as np
np.__dict__.pop('in1d', None)
np.__all__ = [name for name in np.__all__ if name != 'in1d']
from adsorption_support.site_worker import main
code = main()
assert not hasattr(np, 'in1d')
raise SystemExit(code)
"""
    result = subprocess.run([sys.executable, "-c", script], input=json.dumps(request),
                            text=True, capture_output=True, cwd=root, timeout=90)
    reply = json.loads(result.stdout)
    assert result.returncode == 0 and reply["ok"], reply
    assert reply["sites"] and reply["input_atoms"] == len(atoms)


def test_cancelled_backend_is_not_reclassified_as_partial_failure(monkeypatch):
    slab, _, _ = slab_and_records()
    def cancel(*args, **kwargs):
        raise InterruptedError("cancelled Native")
    monkeypatch.setattr(site_backends, "enumerate_periodic_sites", cancel)
    with pytest.raises(InterruptedError, match="cancelled Native"):
        site_backends.enumerate_joint_sites(slab, backends=("native", "spatial"), off_symmetry=0)


def test_real_backend_order_does_not_change_merged_scientific_evidence():
    from ase.build import fcc111
    from pymatgen.io.ase import AseAtomsAdaptor
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    first, _ = site_backends.enumerate_joint_sites(slab, backends=("native", "spatial", "pymatgen"), off_symmetry=0)
    second, _ = site_backends.enumerate_joint_sites(slab, backends=("pymatgen", "spatial", "native"), off_symmetry=0)
    assert json_value(first) == json_value(second)


def test_disallowed_symmetric_seed_cannot_suppress_the_selected_combination(monkeypatch):
    from adsorption_support import binding, flexible
    from adsorption_support.geometry import SamplingOptions, SubstrateSymmetry
    from pymatgen.core import Molecule
    slab = Structure(Lattice.cubic(20), ["Cu", "Cu"], [[0, 0, 5], [10, 0, 5]], coords_are_cartesian=True)
    molecule = Molecule(["O", "C", "O"], [[-1., 0., 7.], [0., 1., 7.], [1., 0., 7.]])
    native = {"side": "top", "normals": [[0., 0., 1.]], "surface_atoms": []}
    mode = {"kind": "pair", "anchors": [0, 2]}
    first = {"coords": molecule.cart_coords, "normal": np.array([0., 0., 1.]), "site": native,
        "mode": mode, "flags": [], "contacts": [{"molecule_index": m, "surface_index": 0, "image": [0, 0, 0],
            "interval": [1.8, 2.3], "target_distance": 2.} for m in (0, 2)]}
    selected = deepcopy(first)
    selected["coords"] += [10., 0., 0.]
    for edge in selected["contacts"]:
        edge["surface_index"] = 1
    monkeypatch.setattr(binding, "_pair_poses", lambda *a, **k: iter([first, selected]))
    monkeypatch.setattr(flexible, "fit_contact_torsions", lambda coords, *a, **k: (coords, {"status": "reference_retained"}))
    options = SamplingOptions(joint_torsions=True, site_selection_mode="pool")
    options._selected_endpoint_pool = {(1, (0, 0, 0))}
    options._selected_site_groups = [options._selected_endpoint_pool]
    options._substrate_symmetry = SubstrateSymmetry(slab)
    options._prefit_registry = {"archives": {}, "count": 0, "work": {"proposed": 0, "omitted": 0, "archive_limit_retained": 0}}
    poses = list(binding._site_poses(molecule, native, mode, options, np.random.default_rng(17), [], None,
                                   binding._PeriodicSurfaceSearch(slab, [native])))
    assert len(poses) == 1
    assert all(c["surface_index"] == 1 for c in poses[0]["contacts"])
    assert options._prefit_registry["work"]["proposed"] == 1


def test_dependency_missing_catalog_retries_when_native_dependency_recovers(tmp_path, monkeypatch):
    from ase.build import fcc111
    from ase.io import write
    from adsorption_support import site_catalog
    path = tmp_path/"POSCAR"
    write(path, fcc111("Cu", size=(2, 2, 3), vacuum=10.), format="vasp")
    parameters = site_catalog.site_parameters(backends=("pymatgen", "voronoi"))
    native = site_backends.enumerate_periodic_sites
    def fail(*args, **kwargs):
        raise RuntimeError("temporary native dependency failure")
    monkeypatch.setattr(site_backends, "enumerate_periodic_sites", fail)
    first = site_catalog.analyze_substrate(path, directory=tmp_path/"cache", parameters=parameters)
    assert first["catalog"]["diagnostics"]["backends"]["voronoi"]["top"]["status"] == "dependency_missing"
    monkeypatch.setattr(site_backends, "enumerate_periodic_sites", native)
    second = site_catalog.analyze_substrate(path, directory=tmp_path/"cache", parameters=parameters)
    assert not second["cache_hit"]
    assert second["catalog"]["diagnostics"]["backends"]["voronoi"]["top"]["status"] == "completed"
