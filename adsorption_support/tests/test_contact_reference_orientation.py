"""Macroscopic reference poses supplement, rather than alter, Sobol streams."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from adsorption_support.orientation import contact_reference_rotations


PLANAR = np.array([[-1.3, -0.8, 0.], [1.1, -0.7, 0.], [1.2, 1.1, 0.], [-0.6, 1.2, 0.]])
NONPLANAR = np.array([[-2.3, -0.7, -0.9], [2.5, -0.8, 0.9], [1.3, 0.8, -0.7], [-1.2, 0.7, 0.8]])


def principal_vectors(points):
    return np.linalg.svd(points - points.mean(axis=0), full_matrices=True)[2]


@pytest.mark.parametrize("angles", [[0, 0, 0], [36, 79, 23], [90, 0, 180], [-84, 54, 122]])
def test_arbitrarily_oriented_free_plane_gets_flat_and_upright_references(angles):
    points = PLANAR @ Rotation.from_euler("xyz", angles, degrees=True).as_matrix().T + [3.2, -1.4, 7.]
    references = contact_reference_rotations(points)
    assert [label for _, label in references] == ["flat", "upright"]
    flat = principal_vectors(points @ references[0][0].T)[-1]
    upright = principal_vectors(points @ references[1][0].T)[-1]
    assert abs(flat @ [0., 0., 1.]) == pytest.approx(1.)
    assert abs(upright @ [1., 0., 0.]) == pytest.approx(1.)


def test_canonical_anchored_plane_keeps_anchor_axis_then_becomes_parallel():
    points = PLANAR @ Rotation.from_euler("y", 90, degrees=True).as_matrix().T
    references = contact_reference_rotations(points, anchored=True)
    assert [label for _, label in references] == ["anchor_axis_normal", "plane_parallel"]
    np.testing.assert_array_equal(references[0][0], np.eye(3))
    np.testing.assert_array_equal(references[0][0] @ [0., 0., 1.], [0., 0., 1.])
    normal = principal_vectors(points @ references[1][0].T)[-1]
    assert abs(normal @ [0., 0., 1.]) == pytest.approx(1.)


@pytest.mark.parametrize("normal", [[1., -1., 0.], [1., 0., -1.], [0., 1., -1.], [1., 1., -1.]])
def test_tied_crystal_direction_components_do_not_flip_under_translation(normal):
    normal = np.asarray(normal) / np.linalg.norm(normal)
    tangent = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    tangent /= np.linalg.norm(tangent)
    frame = np.column_stack((tangent, np.cross(normal, tangent), normal))
    points = PLANAR @ frame.T
    base = contact_reference_rotations(points)
    shifted = contact_reference_rotations(points + [17.2, -38.4, 61.8])
    for (matrix, label), (translated, shifted_label) in zip(base, shifted, strict=True):
        assert label == shifted_label
        np.testing.assert_allclose(matrix, translated, atol=1e-13)


@pytest.mark.parametrize("anchored", [False, True])
def test_linear_reference_axis_is_normal_then_parallel_without_axial_roll(anchored):
    points = np.array([[0., 0., -1.2], [0., 0., 0.], [0., 0., 1.7]])
    references = contact_reference_rotations(points, anchored=anchored, linear=True)
    assert [label for _, label in references] == ["axis_normal", "axis_parallel"]
    np.testing.assert_array_equal(references[0][0], np.eye(3))
    np.testing.assert_allclose(references[1][0] @ [0., 0., 1.], [1., 0., 0.], atol=1e-15)


@pytest.mark.parametrize("anchored,linear", [(False, False), (True, False), (False, True), (True, True)])
def test_atom_always_has_only_one_identity_reference(anchored, linear):
    references = contact_reference_rotations([[3., -7., 2.]], anchored=anchored, linear=linear)
    assert len(references) == 1
    assert references[0][1] == "identity"
    np.testing.assert_array_equal(references[0][0], np.eye(3))


def test_nonplanar_free_references_align_the_principal_axis():
    points = NONPLANAR @ Rotation.from_euler("xyz", [63, 21, -36], degrees=True).as_matrix().T
    references = contact_reference_rotations(points)
    assert [label for _, label in references] == ["principal_axis_normal", "principal_axis_parallel"]
    first = principal_vectors(points @ references[0][0].T)[0]
    second = principal_vectors(points @ references[1][0].T)[0]
    assert abs(first @ [0., 0., 1.]) == pytest.approx(1.)
    assert abs(second @ [1., 0., 0.]) == pytest.approx(1.)


def test_nonplanar_anchored_references_keep_then_tilt_anchor_axis():
    references = contact_reference_rotations(NONPLANAR, anchored=True)
    assert [label for _, label in references] == ["anchor_axis_normal", "anchor_axis_parallel"]
    np.testing.assert_array_equal(references[0][0], np.eye(3))
    np.testing.assert_allclose(references[1][0] @ [0., 0., 1.], [1., 0., 0.], atol=1e-15)


def test_slightly_bent_free_co2_covers_axis_directions_without_straightening():
    points = np.array([[-1.16, 0., 0.], [0., .015, 0.], [1.16, 0., 0.]])
    points = points @ Rotation.from_euler("xyz", [30, 81, -42], degrees=True).as_matrix().T
    original = points.copy()
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    assert singular[0] * 1e-5 < singular[1] < singular[0] * .05
    references = contact_reference_rotations(points)
    assert [label for _, label in references] == ["principal_axis_normal", "principal_axis_parallel"]
    for (matrix, _), target in zip(references, ([0., 0., 1.], [1., 0., 0.]), strict=True):
        transformed = points @ matrix.T
        assert abs(principal_vectors(transformed)[0] @ target) == pytest.approx(1.)
        np.testing.assert_allclose(pdist(transformed), pdist(points), atol=1e-14)
        np.testing.assert_allclose(np.linalg.svd(transformed - transformed.mean(axis=0), compute_uv=False),
                                   singular, atol=1e-14)
    np.testing.assert_array_equal(points, original)


@pytest.mark.parametrize("points,kwargs", [
    (PLANAR, {}), (PLANAR, {"anchored": True}), (NONPLANAR, {}), (NONPLANAR, {"anchored": True}),
    (np.array([[0., 0., -1.2], [0., 0., 1.2]]), {"linear": True}), (np.zeros((1, 3)), {}),
])
def test_references_are_proper_rigid_translation_invariant_and_preserve_input(points, kwargs):
    original = points.copy()
    base = contact_reference_rotations(points, **kwargs)
    shifted = contact_reference_rotations(points + [17.2, -38.4, 61.8], **kwargs)
    np.testing.assert_array_equal(points, original)
    assert [label for _, label in base] == [label for _, label in shifted]
    for (matrix, _), (translated, _) in zip(base, shifted, strict=True):
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-14)
        assert np.linalg.det(matrix) == pytest.approx(1., abs=1e-14)
        np.testing.assert_allclose(pdist(points @ matrix.T), pdist(points), atol=1e-14)
        np.testing.assert_allclose(matrix, translated, atol=1e-13)


@pytest.mark.parametrize("points", [[], np.empty((0, 3)), [1, 2, 3], [[1, 2]], np.zeros((2, 3, 1)),
                                    [[0, 0, np.nan]], [[0, np.inf, 0]], [[0, -np.inf, 0]],
                                    [[1 + 1j, 2, 3]], [["invalid", 1, 2]], None])
def test_invalid_shape_and_nonfinite_coordinates_are_rejected(points):
    with pytest.raises(ValueError, match="finite, nonempty N-by-3"):
        contact_reference_rotations(points)
