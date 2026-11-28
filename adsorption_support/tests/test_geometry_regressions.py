"""Independent regressions for slab-relative enumeration and screening."""

import numpy as np
import pytest
from pymatgen.core import Lattice, Molecule, Structure
from scipy.spatial.transform import Rotation

from adsorption_support.geometry import (
    GeometryFilter,
    SamplingOptions,
    SurfaceDeduplicator,
    orient_coordinates,
    surface_frame,
)


@pytest.fixture
def slab():
    return Structure(
        Lattice(np.diag([6.0, 6.0, 20.0])),
        ["Cu", "Cu"],
        [[0.0, 0.0, 5.0], [0.0, 0.0, 7.0]],
        coords_are_cartesian=True,
        site_properties={"selective_dynamics": [[False] * 3, [True] * 3]},
    )


def test_frame_follows_tilted_surface_and_is_right_handed(slab):
    rotation = Rotation.from_euler("xyz", [28, 33, 17], degrees=True).as_matrix()
    tilted = Structure(
        Lattice(slab.lattice.matrix @ rotation.T),
        slab.species,
        slab.cart_coords @ rotation.T,
        coords_are_cartesian=True,
        site_properties=slab.site_properties,
    )
    normal, frame = surface_frame(slab)
    tilted_normal, tilted_frame = surface_frame(tilted)
    np.testing.assert_allclose(tilted_normal, rotation @ normal, atol=1e-8)
    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(tilted_frame.T @ tilted_frame, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(frame[:, 2], normal, atol=1e-8)
    assert np.linalg.det(frame) == pytest.approx(1.0)
    np.testing.assert_allclose(tilted_frame, rotation @ frame, atol=1e-8)


def test_orienting_molecule_is_covariant_under_rotating_slab(slab):
    molecule = Molecule(["O", "C", "O"], [[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]])
    rotation = Rotation.from_euler("xyz", [11, 49, -20], degrees=True).as_matrix()
    _, frame = surface_frame(slab)
    oriented = orient_coordinates(molecule, 1, frame, 90, 45, 30)
    tilted = orient_coordinates(molecule, 1, rotation @ frame, 90, 45, 30)
    np.testing.assert_allclose(tilted, oriented @ rotation.T, atol=1e-8)
    np.testing.assert_allclose(oriented[1], np.zeros(3), atol=1e-8)
    np.testing.assert_allclose(
        np.linalg.norm(oriented[0] - oriented[1]), 1.16, atol=1e-8
    )


def test_dedup_allows_atom_permutation_and_lattice_translation(slab):
    species = ["O", "C", "O"]
    coords = np.array([[-1.16, 0, 9], [0, 0, 9], [1.16, 0, 9]])
    dedup = SurfaceDeduplicator(slab, species, tolerance=0.15)
    assert not dedup.is_duplicate(coords)
    assert dedup.is_duplicate(coords[[2, 1, 0]])
    assert dedup.is_duplicate(coords + slab.lattice.matrix[0])


def test_dedup_uses_slab_symmetry_without_free_molecule_rotation(slab):
    species = ["O", "C", "O"]
    horizontal = np.array([[-1.16, 0, 9], [0, 0, 9], [1.16, 0, 9]])
    ninety = np.array([[0, -1.16, 9], [0, 0, 9], [0, 1.16, 9]])
    vertical = np.array([[0, 0, 7.84], [0, 0, 9], [0, 0, 10.16]])
    dedup = SurfaceDeduplicator(slab, species, tolerance=0.15)
    assert not dedup.is_duplicate(horizontal)
    assert dedup.is_duplicate(ninety)
    assert not dedup.is_duplicate(vertical)


def test_dedup_near_coordinate_rounding_boundaries(slab):
    dedup = SurfaceDeduplicator(slab, ["C"], tolerance=0.15)
    assert not dedup.is_duplicate(np.array([[0.074, 0.074, 9.074]]))
    assert dedup.is_duplicate(np.array([[0.076, 0.076, 9.076]]))


def test_dedup_does_not_equate_opposite_slab_faces(slab):
    dedup = SurfaceDeduplicator(slab, ["C"], tolerance=0.15)
    assert not dedup.is_duplicate(np.array([[0, 0, 9.0]]))
    assert not dedup.is_duplicate(np.array([[0, 0, 3.0]]))


def test_dedup_does_not_translate_across_vacuum(slab):
    dedup = SurfaceDeduplicator(slab, ["C"], tolerance=0.15)
    coords = np.array([[0, 0, 9.0]])
    assert not dedup.is_duplicate(coords)
    assert not dedup.is_duplicate(coords + slab.lattice.matrix[2])


def test_dedup_respects_directional_selective_constraints(slab):
    slab.add_site_property("selective_dynamics", [[False] * 3, [True, False, False]])
    dedup = SurfaceDeduplicator(slab, ["C"], tolerance=0.15)
    assert not dedup.is_duplicate(np.array([[1.0, 0, 9.0]]))
    # Rotating the slab 90 degrees would exchange the free a displacement
    # direction with its frozen b direction; that is not a valid symmetry of
    # this constrained relaxation problem.
    assert not dedup.is_duplicate(np.array([[0, 1.0, 9.0]]))


def test_directional_constraints_follow_lattice_axes_in_tilted_cell(slab):
    slab.add_site_property("selective_dynamics", [[False] * 3, [True, False, False]])
    rotation = Rotation.from_euler("xyz", [15, 20, 31], degrees=True).as_matrix()
    tilted = Structure(
        Lattice(slab.lattice.matrix @ rotation.T),
        slab.species,
        slab.cart_coords @ rotation.T,
        coords_are_cartesian=True,
        site_properties=slab.site_properties,
    )
    dedup = SurfaceDeduplicator(tilted, ["C"], tolerance=0.15)
    first = np.array([[0.8, 0.3, 9.0]]) @ rotation.T
    mirror = np.array([[0.8, -0.3, 9.0]]) @ rotation.T
    assert not dedup.is_duplicate(first)
    # Reflection across the plane containing lattice a and the slab normal
    # preserves its free a direction even when it is not a Cartesian axis.
    assert dedup.is_duplicate(mirror)


def test_collision_with_slab_across_periodic_boundary(slab):
    screen = GeometryFilter(slab, SamplingOptions.from_dict({}, height=2.0))
    coords = np.array([[5.95, 0.0, 7.02]])
    reason, _ = screen.check(coords, ["C"], np.array([0.0, 0.0, 9.0]))
    assert reason in {"collision", "below_surface"}


def test_noncolliding_adsorbate_is_retained(slab):
    screen = GeometryFilter(slab, SamplingOptions.from_dict({}, height=2.0))
    coords = np.array([[0.0, 0.0, 9.0]])
    reason, _ = screen.check(coords, ["C"], coords[0])
    assert reason is None


def test_periodic_self_overlap_is_rejected(slab):
    screen = GeometryFilter(slab, SamplingOptions.from_dict({}, height=2.0))
    coords = np.array([[0.0, 0.0, 10.0], [5.98, 0.0, 10.0]])
    reason, _ = screen.check(coords, ["C", "C"], coords[0])
    assert reason == "periodic_collision"


@pytest.mark.parametrize("height", [float("nan"), float("inf"), 0.0, -1.0])
def test_sampling_rejects_invalid_heights(height):
    with pytest.raises(ValueError):
        SamplingOptions.from_dict({}, height=height)
