"""Free poses use real surface neighbours, including coherent a/b images."""

from itertools import product

from ase.data import atomic_numbers, vdw_radii
import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
import pytest
from scipy.spatial.distance import pdist

from adsorption_support.binding import (
    _PeriodicSurfaceSearch,
    _face_poses,
    _surface_atoms,
    iter_binding_poses,
)
from adsorption_support.tests.test_binding import atom, options, site


MODE = {"kind": "free", "anchors": (), "denticity": 0}
NORMAL = np.array([0., 0., 1.])
# Rotation.random(..., default_rng(17)) places the second end at this lateral
# offset. Its projection lies outside the reference Cu atom's vdW sphere.
END_LATERAL = np.array([2.9869831562828257, 2.627167220538764, 0.])


def molecule():
    return Molecule(["C", "C"], [[-4., 0., 0.], [4., 0., 0.]])


def copper(index, coordinate, image=(0, 0, 0)):
    return atom(index, coordinate, "Cu", image=image, target_distance=None)


def target(scale):
    return float(vdw_radii[atomic_numbers["C"]] + vdw_radii[atomic_numbers["Cu"]]) * scale


def face_poses(mol, reference, *, scale=1., policy="auto", pool=None, periodic=None):
    return list(_face_poses(
        mol, reference, MODE, options(distance_policy=policy, distance_scales=(scale,), free_orientations=1),
        NORMAL, np.random.default_rng(17), surface_atoms=pool, periodic=periodic))


def assert_rigid_and_clear(pose, mol, endpoints, scale, *, tight=False):
    assert pose["contacts"] == []
    np.testing.assert_allclose(pdist(pose["coords"]), pdist(mol.cart_coords), atol=1e-9)
    differences = np.asarray(pose["coords"])[:, None] - np.asarray([value["coordinate"] for value in endpoints])[None]
    assert np.min(np.linalg.norm(differences, axis=-1)) >= target(scale) - 1e-7
    limiting = pose["distance_plan"]["limiting_clearance"]
    assert limiting is not None
    assert limiting["distance_prior"]["basis"] == "vdw_sum"
    assert limiting["distance_prior"]["target_distance"] == pytest.approx(target(scale))
    endpoint = next(value for value in endpoints
                    if value["index"] == limiting["surface_index"] and value["image"] == limiting["image"])
    actual = np.linalg.norm(pose["coords"][limiting["molecule_index"]] - endpoint["coordinate"])
    assert actual >= target(scale) - 1e-7
    if tight:
        assert actual == pytest.approx(target(scale), abs=1e-7)


@pytest.mark.parametrize("scale", [.85, 1., 1.15])
def test_long_free_molecule_clears_nonreference_atom_from_the_full_nonperiodic_site_pool(scale):
    mol = molecule()
    first = site([copper(0, [0., 0., 0.])], index=1)
    second = site([copper(1, END_LATERAL)], index=2)
    pool = _surface_atoms([first, second])
    poses = face_poses(mol, first, scale=scale, pool=pool)
    assert len(poses) == 1
    assert_rigid_and_clear(poses[0], mol, pool, scale, tight=True)
    assert poses[0]["distance_plan"]["limiting_clearance"]["surface_index"] == 1


def test_iter_binding_poses_passes_the_nonperiodic_multisite_pool_into_free_placement():
    mol = molecule()
    first = site([copper(0, [0., 0., 0.])], index=1)
    second = site([copper(1, END_LATERAL)], index=2)
    pool = _surface_atoms([first, second])
    poses = list(iter_binding_poses(
        mol, [first, second], [MODE], options(distance_policy="auto", free_orientations=48), seed=17))
    assert poses
    assert any(pose["distance_plan"]["limiting_clearance"]["surface_index"]
               != pose["site"]["surface_atoms"][0]["index"] for pose in poses)
    for pose in poses:
        assert_rigid_and_clear(pose, mol, pool, 1.)


@pytest.mark.parametrize("crosses_boundary", [False, True])
@pytest.mark.parametrize("scale", [.85, 1., 1.15])
def test_periodic_free_placement_finds_real_exposed_neighbours_and_cross_ab_images(crosses_boundary, scale):
    mol = molecule()
    matrix = np.diag([10., 10., 30.])
    origin = np.array([9., 9., 5.]) if crosses_boundary else np.array([3., 3., 5.])
    physical_neighbor = origin + END_LATERAL
    stored_neighbor = physical_neighbor.copy()
    stored_neighbor[:2] %= 10.
    slab = Structure(Lattice(matrix), ["Cu", "Cu"], [origin, stored_neighbor], coords_are_cartesian=True)
    first = site([copper(0, origin)], index=1)
    first.update(side="top", exposed_surface_indices=[0, 1])
    periodic = _PeriodicSurfaceSearch(slab, [first])
    # The neighbour is exposed in the actual slab but absent from reference
    # endpoints and the explicit pool. It must come from the periodic query.
    poses = face_poses(mol, first, scale=scale, pool=first["surface_atoms"], periodic=periodic)
    assert len(poses) == 1
    endpoints = [copper(index, slab[index].coords + np.array(image) @ matrix, image=image)
                 for image in product((-1, 0, 1), repeat=2)
                 for image in [(*image, 0)] for index in range(len(slab))]
    assert_rigid_and_clear(poses[0], mol, endpoints, scale, tight=True)
    limiting = poses[0]["distance_plan"]["limiting_clearance"]
    assert limiting["surface_index"] == 1
    assert limiting["image"] == ([1, 1, 0] if crosses_boundary else [0, 0, 0])
    assert limiting["image"][2] == 0


def test_auto_skips_unconstrained_zero_height_pose_while_legacy_keeps_old_placement():
    mol = molecule()
    reference = site([copper(0, [0., 0., 0.])])
    assert not face_poses(mol, reference, pool=reference["surface_atoms"])
    legacy = face_poses(mol, reference, policy="legacy", pool=reference["surface_atoms"])
    assert len(legacy) == 1
    np.testing.assert_allclose(legacy[0]["coords"].mean(axis=0), [0., 0., 0.], atol=1e-12)
    np.testing.assert_allclose(pdist(legacy[0]["coords"]), pdist(mol.cart_coords), atol=1e-9)
    assert legacy[0]["distance_plan"]["limiting_clearance"] is None
