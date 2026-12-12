"""Protocol/arithmetic fixtures only. These tests are not scientific benchmark data."""

import hashlib
import json

import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.reference_validation import audit_model_predictions, relative_energy_errors, summarize_dft_trials, audit_dft_results
from adsorption_support.tests.test_vasp_readback import dataset
from adsorption_support.vasp_readback import geometry_identity


def test_relative_energy_errors_remove_only_common_offset_and_preserve_pairwise_error():
    result = relative_energy_errors([0, 1, 2], [10, 11.2, 11.9])
    assert result["pair_count"] == 3
    assert result["MAE_eV"] == pytest.approx(.2)
    assert result["RMSE_eV"] == pytest.approx(np.sqrt(.14 / 3))
    assert result == pytest.approx(relative_energy_errors([100, 101, 102], [-10, -8.8, -8.1]))
    with pytest.raises(ValueError):
        relative_energy_errors([1], [2])


def test_matched_panel_reports_rank_reversals_but_not_pipeline_attrition_or_basin_recall():
    from adsorption_support.reference_validation import ranking_diagnostics
    report = ranking_diagnostics([0., .1, 1., 2.], [9., 8., 7., 6.], ks=(2, 5), energy_window_eV=.2)
    assert report["spearman_rho"] == pytest.approx(-1.)
    assert report["low_count"] == 2
    assert report["cutoffs"][0]["missed_low_fraction"] == 1.
    assert report["cutoffs"][0]["best_energy_gap_eV"] == 1.
    assert report["cutoffs"][1]["missed_low_count"] is None
    assert not report["pipeline_false_elimination_measured"] and not report["DFT_basin_recall_measured"]
    ties = ranking_diagnostics([0., .1], [1., 1.], ks=(1,), energy_window_eV=0.)
    assert ties["spearman_rho"] is None
    assert ties["cutoffs"][0]["unmeasured_reason"] == "tied_cutoff"


def test_model_metric_protocol_binds_geometry_method_weights_and_rejects_synthetic_samples(tmp_path):
    # The read callback is a protocol stub. No DFT result/report is produced.
    structure = Structure(Lattice.cubic(10), ["Cu", "O"], [[0, 0, 0], [0, 0, .2]])
    facts = {"qualification": {"eligible": True}, "synthetic": False,
             "final_geometry_sha256": geometry_identity(structure), "method_sha256": "method",
             "forces_eV_A": [[0, 0, 0], [0, 0, 0]], "energy_eV": -10., "final_structure": structure.as_dict()}
    prediction = {"synthetic": False, "source_kind": "existing_model_evaluation", "scientific_model_id": "protocol-model",
                  "weights_sha256": "a" * 64, "geometry_sha256": facts["final_geometry_sha256"],
                  "reference_method_sha256": "method", "energy_eV": 123., "forces_eV_A": [[1, 0, 0], [0, 0, 0]]}
    path = tmp_path / "prediction.json"

    def evaluate():
        path.write_text(json.dumps(prediction), encoding="utf-8")
        sample = {"dft": {}, "prediction": {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                  "reviewed_by": "protocol fixture", "evidence": "unit test, not scientific evidence"}
        return audit_model_predictions([sample], lambda entry: facts, tmp_path)

    report = evaluate()
    assert report["measured"] and not report["automatically_changes_model_applicability"]
    metric = report["groups"][0]
    assert metric["relative_energy"] is None and not metric["relative_energy_measured"]
    assert metric["force_component_MAE_eV_A"] == pytest.approx(1 / 6)
    assert metric["force_component_RMSE_eV_A"] == pytest.approx(np.sqrt(1 / 6))
    prediction["forces_eV_A"] = [[1., 0., 0.]]
    assert not evaluate()["measured"]
    prediction["forces_eV_A"].append([0., 0., 0.])
    prediction["synthetic"] = True
    assert not evaluate()["measured"]
    prediction["synthetic"] = False
    prediction["geometry_sha256"] = "different"
    assert not evaluate()["measured"]
    prediction["geometry_sha256"] = facts["final_geometry_sha256"]
    prediction["reference_method_sha256"] = "different"
    assert not evaluate()["measured"]


def test_missing_case_does_not_disappear_from_split_hit_rate_denominator():
    metric = {"K": 5, "DFT_basin_recall_measured": True, "lowest_known_energy_deviation_eV": .1,
              "low_energy_reference_denominator": 2, "hit_basins": ["a"], "lowest_known_basin_hit": True,
              "new_relaxed_endpoint_groups_count": 1}
    cases = [{"id": "a", "split": "holdout", "declared_reference_basins": 2, "selections": [
        {"strategy": "protocol", "seed": 17, "raw_pose_budget": 32, "metrics": [metric]}]},
        {"id": "b", "split": "holdout", "declared_reference_basins": 3, "selections": []}]
    result = summarize_dft_trials(cases)[0]
    assert result["declared_case_count"] == 2 and result["measured_case_count"] == 1
    assert result["declared_reference_basins"] == 5
    assert result["lowest_known_basin_hit_rate"] is None and not result["DFT_basin_recall_measured"]


def test_different_dft_methods_remain_scientifically_incomparable_with_cost_retained(tmp_path):
    path, case = dataset(tmp_path)
    from adsorption_support.tests.test_vasp_readback import synthetic_run
    other = tmp_path / "different"
    digest = synthetic_run(other, nsw=11)
    case["selections"][0]["attempts"][0].update(directory="different", expected_input_sha256=digest)
    path.write_text(json.dumps({"schema_version": "adsorption-dft-benchmark-1", "cases": [case]}), encoding="utf-8")
    result = audit_dft_results(path, ks=(1,))
    metric = result["cases"][0]["selections"][0]["metrics"][0]
    assert metric["method_incomparable_attempts"] == 1
    assert metric["recall"] is None and metric["lowest_known_basin_hit"] is None
    assert metric["attempts_returned"] == 1 and metric["unknown_cpu_cost_attempts"] == 1
    assert any("不可比" in reason for reason in metric["unmeasured_reasons"])
