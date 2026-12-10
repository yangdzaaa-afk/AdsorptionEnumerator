"""Shared classifications, immutable export preflight, and bounded coverage."""

import hashlib
import threading

import pytest

from adsorption_support.result_catalog import in_category
from adsorption_support.result_selection import export_preview, export_selected
from adsorption_support.selection_groups import geometry_plan, training_pool_ids
from adsorption_support.tests.test_result_selection import make_run
from adsorption_support.workflow import validate_runtime
from adsorption_support.workflow_controls import snapshot_production


def test_export_preview_deduplicates_and_changes_no_files(tmp_path):
    root, rows = make_run(tmp_path)
    row = {**rows[0], "training_proposal": {"parent_candidate_id": 3}}
    source = root / row["file"]
    row["source_file_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    before = set(root.rglob("*"))
    preview = export_preview(root, [row, row])
    assert preview["count"] == preview["non_equilibrium_count"] == 1
    assert set(root.rglob("*")) == before
    source.write_text("changed source", encoding="utf-8")
    with pytest.raises(ValueError, match="散列"):
        export_preview(root, [row])
    destination = tmp_path / "must-not-be-created"
    with pytest.raises(ValueError, match="散列"):
        export_selected(root, [row], destination)
    assert not destination.exists()


@pytest.mark.parametrize("row,category,expected", [
    ({"site_type": "ontop"}, "top", True), ({"site_type": "bridge"}, "顶位", False),
    ({"anchor_indices": "[1, 3]"}, "multidentate", True),
    ({"training_proposal": '{"parent_candidate_id": 1}'}, "非平衡扰动", True),
    ({"model_status": "not_evaluated"}, "unknown_prediction", True)])
def test_categories_use_the_shared_source_records(row, category, expected):
    assert in_category(row, category) is expected


def test_old_task_restores_stable_choices_instead_of_current_training_settings():
    values = snapshot_production({"adsorbate": "name:CO"})
    assert values["training_perturbations"] is False
    assert values["fit_evaluation_budget"] is None
    assert values["screening_strategy"] == "full_ml"
    assert values["model_evaluation_budget"] is None
    assert values["training_output"] == "representative"


@pytest.mark.parametrize("count", [100, 1000, 5000])
def test_large_coverage_pools_are_bounded_and_cancellable(count):
    rows = [{"candidate_id": i+1, "conformer_id": i % 5, "contact_class": str(i % 9),
             "geometry_summary": {"kind": "linear", "label": str(i % 7), "side": "top"}}
            for i in range(count)]
    ids = training_pool_ids(rows, 37)
    plan = geometry_plan(rows, 20, "training_data")
    assert len(ids) == 37 and len(plan["indices"]) == 20
    assert len({rows[i]["contact_class"] for i in plan["indices"]}) == 9
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        geometry_plan(rows, 20, "training_data", cancel_event=stop)


@pytest.mark.parametrize("backend", [{"screening_strategy": "geometry"}, {"research_goal": "training_data", "training_output": "all"}])
def test_geometry_and_all_output_start_without_optional_soap(monkeypatch, backend):
    monkeypatch.setattr("adsorption_support.workflow.importlib.util.find_spec", lambda name: None)
    validate_runtime({"backend": {"site_backends": ["native"], **backend}})
