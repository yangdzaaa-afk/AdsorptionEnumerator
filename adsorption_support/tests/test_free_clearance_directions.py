"""Periodic weak clearance must hold for tilted and side approach directions."""

from itertools import product

from ase.data import atomic_numbers, vdw_radii
import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
import pytest
from scipy.spatial.distance import pdist

from adsorption_support import binding
from adsorption_support.binding import _PeriodicSurfaceSearch, _face_poses
from adsorption_support.tests.test_binding import options


MODE = {"kind": "free", "anchors": (), "denticity": 0}


def setup_surface(matrix, *, stored_image=(0, 0, 0), side="top"):
    matrix = np.asarray(matrix, dtype=float)
    outward = np.cross(matrix[0], matrix[1])
    outward /= np.linalg.norm(outward)
    if side == "bottom":
        outward *= -1
    origin = 5. * outward
    stored = origin + np.asarray(stored_image) @ matrix
    slab = Structure(Lattice(matrix), ["Cu"], [stored], coords_are_cartesian=True, to_unit_cell=False)
    endpoint = {"index": 0, "image": (-np.asarray(stored_image)).tolist(),
                "coordinate": origin, "element": "Cu"}
    reference = {"site_type": "ontop", "site_index": 1, "coordinate": origin,
                 "surface_atoms": [endpoint], "side": side, "exposed_surface_indices": [0]}
    return slab, reference, outward


def poses(slab, reference, normal, *, scale=1., molecule=None, diagnostics=None):
    molecule = molecule or Molecule(["C"], [[0., 0., 0.]])
    periodic = _PeriodicSurfaceSearch(slab, [reference])
    found = list(_face_poses(molecule, reference, MODE,
        options(distance_policy="auto", distance_scales=(scale,), free_orientations=1,
                _distance_search_diagnostics=diagnostics),
        normal, np.random.default_rng(17), surface_atoms=reference["surface_atoms"], periodic=periodic))
    return molecule, found


def check_periodic_clearance(slab, molecule, pose, scale):
    targets = np.asarray([float(vdw_radii[atomic_numbers[site.specie.symbol]] + vdw_radii[29]) * scale
                          for site in molecule])
    # Query true a/b images around the actual output, independent of the
    # endpoint set and neighbour choices used by the placement algorithm.
    lattice = Lattice(slab.lattice.matrix, pbc=(True, True, False))
    for i, coordinate in enumerate(pose["coords"]):
        for _, distance, _, image in lattice.get_points_in_sphere(
                slab.frac_coords, coordinate, float(targets[i]) + 1e-6):
            assert int(image[2]) == 0
            assert distance >= targets[i] - 1e-7
    np.testing.assert_allclose(pdist(pose["coords"]), pdist(molecule.cart_coords), atol=1e-9)
    solver = pose["distance_plan"]["clearance_solver"]
    assert solver["status"] == "verified"
    assert 1 <= solver["steps"] <= solver["max_steps"] == 64
    assert solver["max_distance_violation"] == 0.
    assert solver["shift"] <= solver["max_shift"] + 1e-7
    assert solver["coordinate_scope"] == "generated_pose_before_any_rigid_repair"
    shift = float((pose["coords"].mean(axis=0) - pose["site"]["coordinate"]) @ pose["normal"])
    assert solver["shift"] == pytest.approx(shift, abs=1e-8)


@pytest.mark.parametrize("side", ["top", "bottom"])
@pytest.mark.parametrize("scale", [.85, 1., 1.15])
def test_tilted_normal_rechecks_periodic_images_after_outward_translation(side, scale):
    slab, reference, outward = setup_surface(np.diag([3., 10., 30.]), side=side)
    normal = .94 * np.array([1., 0., 0.]) + .341 * outward
    normal /= np.linalg.norm(normal)
    molecule, found = poses(slab, reference, normal, scale=scale)
    assert len(found) == 1
    check_periodic_clearance(slab, molecule, found[0], scale)


@pytest.mark.parametrize("matrix", [np.diag([3., 10., 30.]),
                                    [[3., 0., .5], [1.2, 10., .4], [.5, 0., 30.]]])
@pytest.mark.parametrize("side", ["top", "bottom"])
def test_wrapped_atom_storage_does_not_change_the_physical_free_pose(matrix, side):
    results = []
    for stored_image in [(0, 0, 0), (2, 0, 0), (-2, 1, 0)]:
        slab, reference, outward = setup_surface(matrix, stored_image=stored_image, side=side)
        tangent = np.asarray(matrix[0]) / np.linalg.norm(matrix[0])
        normal = .94 * tangent + .341 * outward
        normal /= np.linalg.norm(normal)
        molecule, found = poses(slab, reference, normal)
        assert len(found) == 1
        check_periodic_clearance(slab, molecule, found[0], 1.)
        results.append(found[0]["coords"])
    for value in results[1:]:
        np.testing.assert_allclose(value, results[0], atol=1e-7)


@pytest.mark.parametrize("side,skewed", list(product(["top", "bottom"], [False, True])))
def test_slab_normal_clearance_stays_valid_in_triclinic_cells(side, skewed):
    matrix = [[3., 0., .5], [1.2, 10., .4], [.5, 0., 30.]] if skewed else np.diag([3., 10., 30.])
    slab, reference, outward = setup_surface(matrix, stored_image=(-2, 1, 0), side=side)
    molecule, found = poses(slab, reference, outward)
    assert len(found) == 1
    check_periodic_clearance(slab, molecule, found[0], 1.)


def test_dense_periodic_side_channel_stops_without_returning_a_weak_distance_violation(monkeypatch):
    reports = []
    original = binding._periodic_free_clearance
    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        reports.append(result[2])
        return result
    monkeypatch.setattr(binding, "_periodic_free_clearance", record)
    slab, reference, _ = setup_surface(np.diag([3., 10., 30.]))
    _, found = poses(slab, reference, np.array([1., 0., 0.]))
    assert found == []
    assert len(reports) == 1
    assert reports[0]["status"] in {"shift_budget_exhausted", "iteration_budget_exhausted"}
    assert reports[0]["steps"] <= 64
    assert reports[0]["bound_basis"] == "engineering_lateral_search_budget_not_physical_threshold"
    assert reports[0]["max_shift"] == pytest.approx(4 * (3 + 10 + 3.1))


def test_open_periodic_side_channel_can_keep_a_valid_free_pose():
    slab, reference, _ = setup_surface(np.diag([10., 10., 30.]))
    molecule, found = poses(slab, reference, np.array([1., 0., 0.]))
    assert len(found) == 1
    check_periodic_clearance(slab, molecule, found[0], 1.)


def test_shared_search_diagnostics_count_successes_and_periodic_budget_skip():
    diagnostics = {}
    slab, reference, outward = setup_surface(np.diag([3., 10., 30.]))
    _, vertical = poses(slab, reference, outward, diagnostics=diagnostics)
    normal = .94 * np.array([1., 0., 0.]) + .341 * outward
    normal /= np.linalg.norm(normal)
    _, tilted = poses(slab, reference, normal, diagnostics=diagnostics)
    _, blocked = poses(slab, reference, np.array([1., 0., 0.]), diagnostics=diagnostics)
    assert len(vertical) == len(tilted) == 1 and blocked == []
    assert diagnostics["scope"] == "generator_evaluated_auto_free_proposals"
    assert diagnostics["evaluated"] == 3 and diagnostics["verified"] == 2
    assert sum(diagnostics["skipped_by_reason"].values()) == 1
    assert set(diagnostics["skipped_by_reason"]) <= {"shift_budget_exhausted", "iteration_budget_exhausted"}
    successful_iterations = sum(pose["distance_plan"]["clearance_solver"]["steps"]
                                for pose in [vertical[0], tilted[0]])
    assert successful_iterations < diagnostics["total_iterations"] <= successful_iterations + 64


@pytest.mark.parametrize("mapping_options", [False, True])
def test_unconstrained_nonperiodic_and_periodic_skips_remain_observable(mapping_options):
    diagnostics = {}
    slab, reference, outward = setup_surface(np.diag([30., 30., 30.]))
    molecule = Molecule(["C", "C"], [[-4., 0., 0.], [4., 0., 0.]])
    configuration = options(distance_policy="auto", distance_scales=(1.,), free_orientations=1,
                            _distance_search_diagnostics=diagnostics)
    if mapping_options:
        configuration = vars(configuration).copy()
    for periodic in [None, _PeriodicSurfaceSearch(slab, [reference])]:
        found = list(_face_poses(molecule, reference, MODE, configuration, outward, np.random.default_rng(17),
                                surface_atoms=reference["surface_atoms"], periodic=periodic))
        assert found == []
    assert diagnostics["evaluated"] == 2 and diagnostics["verified"] == 0
    assert diagnostics["skipped_by_reason"] == {"no_contact_constraint": 2}
    assert diagnostics["total_iterations"] == 1
