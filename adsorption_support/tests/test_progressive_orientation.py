"""Progressive rigid-orientation prefixes keep their geometry and provenance."""

from copy import deepcopy
import json
import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from adsorption_support.orientation import (
    _shortest_z_rotation,
    progressive_rotations,
    sampling_seed,
)


@pytest.mark.parametrize("manifold", ["so3", "sphere"])
@pytest.mark.parametrize("count", [0, 1, 2, 3, 7, 8, 17, 65])
def test_quantities_and_exact_prefixes_include_metadata(manifold, count):
    reference = list(progressive_rotations(65, 417, manifold=manifold))
    prefix = list(progressive_rotations(count, 417, manifold=manifold))
    assert len(prefix) == count
    for (matrix, metadata), (expected, provenance) in zip(prefix, reference, strict=False):
        np.testing.assert_array_equal(matrix, expected)
        assert metadata == provenance
        json.dumps(metadata, allow_nan=False)


@pytest.mark.parametrize("manifold,dimension", [("so3", 3), ("sphere", 2)])
def test_cube_sequence_has_no_skipping_or_thinning_or_arbitrary_n_warning(manifold, dimension):
    seed = 2**127 + 9283
    expected = qmc.Sobol(d=dimension, scramble=True, bits=30, seed=np.random.default_rng(seed)).random_base2(5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        samples = list(progressive_rotations(23, seed, manifold=manifold))
    np.testing.assert_array_equal([m["unit_cube_coordinate"] for _, m in samples], expected[:23])
    for index, (_, metadata) in enumerate(samples):
        assert metadata["sequence_index"] == index
        assert metadata["unit_cube_prefix_length"] == index + 1
        assert metadata["unit_cube_prefix_power_of_two"] == (index + 1 in {1, 2, 4, 8, 16})
        assert metadata["balance_scope"] == "unit_cube_only"
        assert metadata["rotation_discrepancy_guarantee"] is False


@pytest.mark.parametrize("manifold", ["so3", "sphere"])
def test_seeds_are_reproducible_and_independent_without_global_rng_mutation(manifold):
    before = np.random.get_state()
    first = list(progressive_rotations(32, 0, manifold=manifold))
    again = list(progressive_rotations(32, np.int64(0), manifold=manifold))
    different = list(progressive_rotations(32, 1, manifold=manifold))
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    np.testing.assert_array_equal([r for r, _ in first], [r for r, _ in again])
    assert [m for _, m in first] == [m for _, m in again]
    assert not np.array_equal([r for r, _ in first], [r for r, _ in different])


@pytest.mark.parametrize("manifold", ["so3", "sphere", "identity"])
def test_every_matrix_is_a_proper_rotation(manifold):
    rotations = np.asarray([r for r, _ in progressive_rotations(512, 92, manifold=manifold)])
    np.testing.assert_allclose(rotations @ np.swapaxes(rotations, 1, 2),
                               np.broadcast_to(np.eye(3), rotations.shape), atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-14)


def test_so3_has_expected_uniform_measure_moments():
    rotations = np.asarray([r for r, _ in progressive_rotations(4096, 381)])
    np.testing.assert_allclose(np.mean(rotations, axis=0), 0, atol=0.015)
    np.testing.assert_allclose(np.mean(rotations**2, axis=0), 1 / 3, atol=0.015)
    directions = rotations[:, :, 2]
    np.testing.assert_allclose(directions.T @ directions / len(directions), np.eye(3) / 3, atol=0.01)


def test_sphere_samples_direction_without_redundant_linear_axis_roll():
    samples = list(progressive_rotations(4096, 92, manifold="sphere"))
    rotations = np.asarray([r for r, _ in samples])
    directions = rotations[:, :, 2]
    np.testing.assert_allclose(np.mean(directions, axis=0), 0, atol=0.01)
    np.testing.assert_allclose(directions.T @ directions / len(directions), np.eye(3) / 3, atol=0.01)
    # The shortest rotation's axis is perpendicular to +z; no third roll degree.
    np.testing.assert_allclose(Rotation.from_matrix(rotations).as_rotvec()[:, 2], 0, atol=1e-14)
    assert len(np.unique(np.round(directions, 12), axis=0)) == len(directions)
    linear = np.array([[0.0, 0.0, -1.1], [0.0, 0.0, 0.0], [0.0, 0.0, 1.3]])
    transformed = linear @ rotations[0].T
    np.testing.assert_allclose(np.linalg.norm(transformed, axis=1), np.linalg.norm(linear, axis=1))
    assert all(m["axial_roll_sampled"] is False for _, m in samples)


@pytest.mark.parametrize("direction,expected", [
    ([0, 0, 1], np.eye(3)),
    ([0, 0, -1], np.diag([1, -1, -1])),
])
def test_shortest_rotation_has_deterministic_poles(direction, expected):
    rotation = _shortest_z_rotation(direction)
    np.testing.assert_array_equal(rotation, expected)
    np.testing.assert_array_equal(rotation @ [0, 0, 1], direction)


@pytest.mark.parametrize("count,expected_count", [(0, 0), (1, 1), (100, 1)])
def test_atoms_have_at_most_one_identity_sample(count, expected_count):
    samples = list(progressive_rotations(count, 6, manifold="identity"))
    assert len(samples) == expected_count
    if samples:
        np.testing.assert_array_equal(samples[0][0], np.eye(3))
        assert samples[0][1] == list(progressive_rotations(1, 6, manifold="identity"))[0][1]
        json.dumps(samples[0][1], allow_nan=False)


def test_sampling_seed_is_stable_for_dict_order_and_separates_streams_and_sites():
    identity = {"root_seed": 0, "stream_spawn_key": [1, 2], "identity_version": "stream-key-sha256-1"}
    snapshot = deepcopy(identity)
    reordered = dict(reversed(list(identity.items())))
    baseline = sampling_seed(identity)
    assert baseline == sampling_seed(reordered, np.int64(0))
    assert 0 <= baseline < 2**128
    assert len({baseline, sampling_seed(identity, 1), sampling_seed({**identity, "root_seed": 1})}) == 3
    assert identity == snapshot


@pytest.mark.parametrize("field,value,error", [
    ("count", -1, ValueError), ("count", True, TypeError),
    ("count", 1.0, TypeError), ("count", "2", TypeError),
    ("count", 2**30 + 1, ValueError),
    ("seed", -1, ValueError), ("seed", False, TypeError), ("seed", 1.2, TypeError),
    ("manifold", "euler", ValueError), ("manifold", None, ValueError),
])
def test_invalid_rotation_inputs_fail_explicitly(field, value, error):
    kwargs = {"count": 1, "seed": 2, "manifold": "so3", field: value}
    with pytest.raises(error):
        progressive_rotations(**kwargs)


@pytest.mark.parametrize("identity,site_rank,error", [
    ("stream", 0, TypeError), ({}, -1, ValueError), ({}, True, TypeError), ({}, 1.5, TypeError),
    ({"value": float("nan")}, 0, ValueError), ({"value": float("inf")}, 0, ValueError),
    ({"value": object()}, 0, TypeError),
])
def test_invalid_seed_identity_or_site_rank_fails_explicitly(identity, site_rank, error):
    with pytest.raises(error):
        sampling_seed(identity, site_rank)
