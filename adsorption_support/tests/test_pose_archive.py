"""Endpoint diagnostics must not redefine the frozen CO cohort or suggestions."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.fit_pose_response import trajectory_sensitivity
from tools.pose_archive import trajectory_geometry


CELL = np.diag([8., 8., 20.])


def frame(x, length=1.14):
    return np.array([[.1, 0., 10.], [3., 0., 10.], [x, 0., 12.], [x, 0., 12. + length]])


def test_full_trajectory_checks_intermediate_bond_without_counting_periodic_wrap_as_exchange():
    coords = np.array([frame(.1), frame(0., 1.7), frame(7.9)])
    coords[-1, 0, 0] += 8.  # the same metal is also written in another image
    audit = trajectory_geometry(coords, CELL)
    assert audit["frames"] == 3 and audit["outside_frames"] == [2]
    assert audit["first_A"] == audit["last_A"] == pytest.approx(1.14)
    assert audit["max_A"] == pytest.approx(1.7)
    assert audit["consistent_images"] and audit["shell_change"] == "same"
    assert audit["initial_partners"] == audit["final_partners"]
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("xs,change", [
    ([.1, 1.55], "partial"), ([.1, 3.], "disjoint"), ([.1, 3., 6., .1], "unresolved"),
])
def test_contact_exchange_distinguishes_overlap_and_nonunique_image_tracking(xs, change):
    audit = trajectory_geometry(np.array([frame(x) for x in xs]), CELL)
    assert audit["shell_change"] == change
    assert audit["consistent_images"] == (change != "unresolved")


def test_trajectory_sensitivity_keeps_both_sets_and_checks_frozen_identity():
    pairs = [SimpleNamespace(digest=d, frame_check={"outside_frames": indices})
             for d, indices in (("a", []), ("b", [2, 4]))]
    rows = [dict(sha256=d, error={"original": .1, "translation": .05},
                 coordination_review={"review_suggestion": choice})
            for d, choice in (("a", "original"), ("b", "translation"))]
    report = trajectory_sensitivity(pairs, rows)
    assert report["all_in_window"]["n"] == report["outside_window"]["n"] == 1
    assert report["all_in_window"]["mean_gain_A"] == 0
    assert report["outside_window"]["mean_gain_A"] == pytest.approx(.05)
    with pytest.raises(ValueError, match="顺序"):
        trajectory_sensitivity(pairs, rows[::-1])
