"""External Co transfer audit: fixed archive, initial-only plans, endpoint checks."""

from copy import deepcopy

from ase import Atoms
import numpy as np
import pytest

from adsorption_support.pose_correction import features
from tools.audit_co_transfer import audit, plan, score


def cobalt():
    return Atoms("CoCO", positions=[[0, 0, 10], [0, 0, 12], [0, 0, 13.14]],
                 cell=[2.55, 2.55, 20], pbc=[True, True, False])


def test_audit_cannot_accept_arbitrary_or_mixed_archives(tmp_path):
    path = tmp_path / "geometry-optimizations.zip"
    path.write_bytes(b"not the frozen archive")
    with pytest.raises(ValueError, match="MD5"):
        audit(path)
    first = cobalt()
    train = features("Co", first.positions, first.cell.array).scalar[None]
    assert plan(first, train)["excluded"] == "training_descriptor_match"
    assert plan(first + Atoms("CO"), train)["excluded"] == "not_single_CO"
    assert plan(first + Atoms("Al"), train)["excluded"] == "outside_pure_cobalt"
    assert plan(first[[0, 2, 1]], train)["excluded"] == "unexpected_atom_mapping"


def test_transfer_scoring_does_not_feed_labels_back_into_a_frozen_plan():
    first = cobalt()
    prediction = plan(first, np.empty((0, 16)))
    frozen = deepcopy(prediction)
    last = first.copy()
    last.positions[-2:] += [.04, 0, 0]
    last.positions[-1] += first.cell[0]
    result = score([first, last], prediction)
    assert result["policy_rmsd_A"]["original"] == pytest.approx(.04)
    for arm, key in frozen["matched"].items():
        assert result["policy_rmsd_A"][arm] == result["available_rmsd_A"][key]
    last.positions[-1, 2] += 1.
    assert "unscored" in score([first, last, first], prediction)
    assert prediction == frozen
