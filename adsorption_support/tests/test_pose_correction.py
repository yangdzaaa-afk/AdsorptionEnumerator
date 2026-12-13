"""Geometry and independent action policy for the offline CO comparison."""
import json

import numpy as np
from pymatgen.core import Structure
import pytest
from scipy.spatial.transform import Rotation

from adsorption_support import pose_correction as pose
from tools.fit_pose_response import forecast, held_sets


def surface(symbol="Cu", bridge=False):
    # One surface atom and its images. Two different partners at the bridge
    # have the same atom index, so matching only by index cannot pass this test.
    slab = Structure(np.diag([2.55, 2.55, 20.]), [symbol], [[0., 0., .5]])
    carbon = np.array([1.275, 0., 11.65]) if bridge else np.array([0., 0., 12.])
    return slab, np.array([carbon, carbon + [0., 0., 1.14]])


def synthetic(shift, turn, *, bridge=False, gains=(.02, .03, .04), votes=(9, 9, 9), support=1.):
    slab, co = surface(bridge=bridge)
    env = pose.features("Cu", np.vstack((slab.cart_coords, co)), slab.lattice.matrix)
    bond = co[1] - co[0]
    rotated = Rotation.from_euler("y", turn, degrees=True).apply(bond)
    raw = np.column_stack((shift, .5 * (rotated - bond)))
    proposals = pose.decompose(raw[None], bond[None])[0]
    for delta in proposals:
        np.testing.assert_allclose(pose.norm(bond + delta[1] - delta[0]), 1.14, atol=1e-12)
    return pose.assess(slab, env, proposals, gains, votes, support)


@pytest.mark.parametrize("distance, turn, expected", [
    (.28, 5., "rotation"), (.09, 18., "translation"), (.25, 15., "joint"), (.31, 21., "original"),
])
def test_limits_apply_to_each_action(distance, turn, expected):
    result = synthetic([0., 0., distance], turn)
    assert result["suggestion"] == expected
    versions = result["variants"]
    assert versions["rotation"]["allowed"] == (turn <= 15.)
    assert versions["translation"]["allowed"] == (distance <= .25)
    assert versions["joint"]["allowed"] == (expected == "joint")
    np.testing.assert_allclose(np.mean(versions["rotation"]["delta"], axis=0), 0., atol=1e-12)
    assert versions["translation"]["angle"] == 0.


def test_bridge_preserves_the_actual_periodic_images():
    result = synthetic([.2, 0., 0.], 4., bridge=True)
    assert result["environment"]["partners"] == [[0, 0, 0, 0], [0, 1, 0, 0]]
    assert result["variants"]["translation"]["reason"] == "伙伴或镜像变化"
    assert not result["variants"]["joint"]["allowed"]
    assert result["suggestion"] == "rotation"


def test_no_evidence_keeps_manual_options_and_no_op_is_not_repeated():
    for args in (dict(gains=(.009, -.01, .002)), dict(votes=(7, 0, 3)), dict(support=3.1)):
        result = synthetic([0., 0., .07], 4., **args)
        assert result["suggestion"] == "original"
        assert all(v["allowed"] for v in result["variants"].values())
    no_turn = synthetic([0., 0., .04], 0.)
    assert no_turn["suggestion"] == "translation"
    assert no_turn["variants"]["joint"]["duplicate"]
    zero = synthetic([0., 0., 0.], 0.)
    assert zero["suggestion"] == "original"
    assert not any(v["allowed"] for v in zero["variants"].values())


def test_different_coordination_or_distant_examples_do_not_vote():
    distances = np.r_[np.ones(12), np.full(11, 4.), 10.]
    gains = np.full((24, 3), .04)
    matching = np.arange(24) >= 12
    mean, votes, radius, count = pose.evidence(distances, gains, matching)
    assert count == 11 and radius == 2.
    np.testing.assert_array_equal(votes, [11, 11, 11])
    slab, co = surface()
    env = pose.features("Cu", np.vstack((slab.cart_coords, co)), slab.lattice.matrix)
    offsets = np.zeros((3, 2, 3))
    offsets[0, :, 2] = .07
    review = pose.assess(slab, env, offsets, mean, votes, radius, count)
    assert review["suggestion"] == "original"
    assert review["variants"]["translation"]["allowed"]
    none = pose.evidence(distances, gains, np.zeros_like(matching))
    review = pose.assess(slab, env, offsets, *none)
    assert review["variants"]["translation"]["gain"] is None
    assert review["environment"]["support_count"] == 0
    json.dumps(review, allow_nan=False)


def test_local_response_matches_batch_and_is_equivariant():
    slab, co = surface(bridge=True)
    co[1] = co[0] + [.32, -.1, 1.08]
    cell = slab.lattice.matrix
    env = pose.features("Cu", np.vstack([slab.cart_coords, co]), cell)
    expected = pose.predict_pose(slab, co)
    x, weights, _, _ = pose._response()
    k = np.exp(-.5 * pose.distances(env.scalar[None], x))
    offsets = forecast(env.basis[None], k, weights, (co[1] - co[0])[None])[0]
    turn = Rotation.from_rotvec([.71, -.39, 1.14]).as_matrix()
    move = np.array([.12, .31, -.2])
    other = Structure(cell @ turn, ["Cu"], slab.cart_coords @ turn + move, coords_are_cartesian=True)
    wrapped = (co + cell[0]) @ turn + move
    wrapped[1] += cell[1] @ turn
    actual = pose.predict_pose(other, wrapped)
    assert expected["suggestion"] == actual["suggestion"]
    for key, delta in zip(pose.ACTIONS, offsets, strict=True):
        first = expected["variants"][key]
        second = actual["variants"][key]
        assert first["allowed"] == second["allowed"]
        np.testing.assert_allclose(first["delta"], delta, atol=1e-12)
        np.testing.assert_allclose(delta @ turn, second["delta"], atol=1e-12)
    json.dumps(actual, allow_nan=False)


def test_adaptive_similarity_is_not_just_nearest_distance():
    slab, co = surface()
    env = pose.features("Cu", np.vstack([slab.cart_coords, co]), slab.lattice.matrix)
    # A vacancy behind the surface changes the metal partner's coordination,
    # without changing the nearest C contact or the multiplicity.
    dense = pose.features("Cu", np.vstack([slab.cart_coords, [0., 0., 7.45], co]), slab.lattice.matrix)
    assert env.nearest == dense.nearest and env.contacts == dense.contacts
    assert dense.surface_cn == env.surface_cn + 1
    assert pose.distances(env.scalar[None], dense.scalar[None])[0, 0] > 0
    cu = pose.predict_pose(slab, co)
    pd = pose.predict_pose(surface("Pd")[0], co)
    assert cu["environment"]["coordination"] == pd["environment"]["coordination"] == 1
    assert not np.allclose(cu["variants"]["translation"]["delta"], pd["variants"]["translation"]["delta"])


def test_outside_domain_is_not_silently_treated_as_c_bound_co():
    slab, co = surface()
    alloy = Structure(slab.lattice, ["Cu", "Ag"], [[0., 0., .5], [.5, .5, .4]])
    for system, xyz in ((alloy, co), (surface("Al")[0], co), (slab, co[::-1]),
                        (slab, co * np.nan), (slab, co + [0., 0., 5.])):
        with pytest.raises(ValueError):
            pose.predict_pose(system, xyz)


def test_grouped_evaluation_has_disjoint_train_and_test():
    metals = np.repeat(["Cu", "Pt", "Mo"], 3)
    paths = np.tile(["A3", "A4", "A5"], 3)
    for mode in ("metal", "path", "crossed"):
        seen = np.zeros(len(metals), dtype=int)
        for train, test, groups in held_sets(metals, paths, mode):
            seen += test
            assert not set(groups[train]) & set(groups[test])
            if mode == "crossed":
                assert not set(paths[train]) & set(paths[test])
        assert (seen == 1).all()
