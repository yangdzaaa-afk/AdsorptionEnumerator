"""Geometry and independent action policy for the offline CO comparison."""
import json

import numpy as np
from pymatgen.core import Structure
import pytest
from scipy.spatial.transform import Rotation

from adsorption_support import pose_correction as pose
from tools.fit_pose_response import forecast, held_sets, matched_actions, review_breakdown, summarize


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


def test_matched_arms_freeze_one_support_shell_and_deduplicate_before_selection():
    unchanged = {k: "original" for k in ("original", *pose.ACTIONS, "decomposed")}
    alone = synthetic([0., 0., .05], 0.)
    assert matched_actions(alone) == {**unchanged, "translation": "translation", "decomposed": "translation"}
    crossed = synthetic([.2, 0., 0.], 4., bridge=True)
    assert matched_actions(crossed) == {**unchanged, "rotation": "rotation", "decomposed": "rotation"}
    unsupported = synthetic([0., 0., .05], 4., support=3.01)
    assert matched_actions(unsupported) == unchanged
    tied = synthetic([0., 0., .05], 4., gains=(.01, .02, .0205), votes=(8, 8, 8))
    assert matched_actions(tied) == {**{k: k for k in ("original", *pose.ACTIONS)}, "decomposed": "rotation"}
    assert matched_actions(synthetic([0., 0., .05], 4., votes=(7, 7, 7))) == unchanged


def test_matched_summary_keeps_rejections_in_denominator_and_never_selects_on_error():
    rows = []
    for i, support in enumerate((1., 4.)):
        review = synthetic([0., 0., .05], 4., support=support)
        choices = matched_actions(review)
        # Force an excellent observed rotation that the frozen policy did not select.
        caution = dict(within_bounds=False, references=20, model_suggestion=choices["decomposed"], review_suggestion="original")
        row = dict(id=i, coordination_review=caution, error=dict(original=.25, translation=.15, rotation=.01, joint=.35),
                   matched=choices, joint_only="joint", broad="joint",
                   anchor0=0., anchor=0., axis0=0., axis=0., **review)
        assert matched_actions(row) == choices
        rows.append(row)
    summary = summarize(rows, np.array(["Cu", "Pt"]))
    arms = summary["matched"]
    assert arms["original"]["mean"] == .25
    assert arms["rotation"]["mean"] == pytest.approx(.13)
    assert arms["decomposed"]["gain"] == pytest.approx(-.05)
    assert arms["joint"]["comparable"] == 2 and arms["joint"]["suggested"] == 1
    assert arms["joint"]["worse"] == 1 and arms["joint"]["mean"] == pytest.approx(.30)
    assert summary["decomposed_vs_matched_joint"]["metal_gain"] == 0
    assert summary["joint_only"]["mean"] == .35
    assert summary["coordination_review"]["changed_ids"] == [0]
    overall = summary["review_breakdown"]["overall"]
    assert overall["outside"] == overall["kept"] == 2
    assert overall["outcomes"] == {"review_abstains": 1, "sparse_neighborhood": 1}
    assert overall["fixed_on_kept"]["rotation"]["better"] == overall["fixed_on_kept"]["joint"]["worse"] == 2
    json.dumps(summary, allow_nan=False)


def test_review_accounting_separates_geometry_data_and_vote_limits_before_endpoint_scoring():
    blocked = synthetic([0., 0., 0.], 0.)
    sparse = synthetic([0., 0., .06], 0., support=4.)
    voted_down = synthetic([0., 0., .05], 0., votes=(7, 7, 7))
    moved = synthetic([.2, 0., 0.], 4., bridge=True)
    rows = []
    for review in (blocked, sparse, voted_down, moved):
        coverage = dict(within_bounds=True, references=5 if review is sparse else 18,
                        review_suggestion=review["suggestion"])
        rows.append(dict(coordination_review=coverage, error=dict(original=.1, translation=.12), **review))
    summary = review_breakdown(rows)
    assert summary["overall"]["outcomes"] == {
        "no_distinct_geometry": 1, "too_few_references": 1, "gain_or_votes": 1, "move": 1}
    assert summary["by_c_contacts"]["2"]["kept"] == 0
    single = summary["by_c_contacts"]["1"]["fixed_on_kept"]
    assert single["translation"]["comparable"] == single["translation"]["worse"] == 2
    assert single["joint"]["comparable"] == 0 and single["joint"]["mean_gain_A"] is None
    for row in rows:
        row["error"]["translation"] = 0.
    changed = review_breakdown(rows)["overall"]
    assert changed["outcomes"] == summary["overall"]["outcomes"]
    assert changed["fixed_on_kept"]["translation"]["better"] == 2
    json.dumps(summary, allow_nan=False)


def test_twelve_votes_do_not_establish_coverage_for_undercoordinated_sites():
    from ase.build import fcc111

    atoms = fcc111("Cu", (3, 3, 3), a=3.61, vacuum=8)
    co = atoms.positions[22] + np.array([[0., 0., 2.], [0., 0., 3.14]])
    for removed, count in (([], 9), ([19, 21, 23], 6), ([19, 21, 23, 25], 5)):
        points = np.delete(atoms.positions, removed, axis=0)
        slab = Structure(atoms.cell.array, ["Cu"] * len(points), points, coords_are_cartesian=True)
        report = pose.predict_pose(slab, co)
        assert report["environment"]["support_count"] == 12
        coverage = report["coordination_review"]
        assert coverage["mean"] == count
        assert coverage["within_bounds"] == (not removed)
        assert coverage["bounds"]["mean"] == [7., 11.]
        if removed:
            assert coverage["review_suggestion"] == "original"
        slab.replace(0, "Ag")
        with pytest.raises(ValueError, match="纯金属"):
            pose.predict_pose(slab, co)


def test_review_uses_only_provided_rows_of_matching_contact_multiplicity():
    scalar = np.zeros(16)
    scalar[[6, 12, 13]] = [2 / 1.5, 8 / 3, .5]
    peers = np.stack([scalar, scalar, scalar])
    peers[:, 12] = [7 / 3, 9 / 3, 8 / 3]
    peers[:, 13] = [0., 0., 1.]
    peers[2, 6] = 1 / 1.5
    out = pose.coordination_review(scalar, peers, "rotation")
    assert out["model_suggestion"] == "rotation" and out["review_suggestion"] == "original"
    assert out["references"] == 2 and out["bounds"]["std"] == [0., 0.]
    assert pose.coordination_review(scalar, peers[2:], "joint")["bounds"] is None
    peers[1, 13] = 1.
    assert pose.coordination_review(scalar, peers, "joint")["review_suggestion"] == "joint"
