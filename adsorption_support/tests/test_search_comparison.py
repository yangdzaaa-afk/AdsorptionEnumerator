"""Paired comparison reports must retain failures, cost, and input mismatches."""

from copy import deepcopy
import importlib.util
from pathlib import Path


def comparison():
    path = Path(__file__).resolve().parents[2] / "tools/compare_search.py"
    spec = importlib.util.spec_from_file_location("search_comparison_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pairs_record_fixed_input_seed_budget_cost_and_failed_or_missing_policy():
    tool = comparison()
    successful = {"case_id": "case", "seed": 17, "raw_pose_budget": 32, "input_sha256": "input",
                  "smiles": "O", "strategy": "stratified", "status": "completed", "actual_raw_poses": 32,
                  "cpu_seconds": .1, "wall_seconds": .2, "stats": {"accepted": 8}, "split": "holdout"}
    failed = dict(successful, strategy="adaptive", status="failed", actual_raw_poses=None)
    result = tool.paired_summaries([successful, failed], ["stratified", "adaptive"])[0]
    assert result["same_input"] and result["strategies_complete"] and result["split"] == "holdout"
    assert not result["all_completed"] and not result["same_actual_draws"]
    assert len(result["strategies"]) == 2
    assert result["strategies"][1]["status"] == "failed"
    mismatched = deepcopy(failed)
    mismatched.update(input_sha256="different", status="completed", actual_raw_poses=32)
    assert not tool.paired_summaries([successful, mismatched])[0]["same_input"]
    assert not tool.paired_summaries([successful], ["stratified", "adaptive"])[0]["strategies_complete"]
