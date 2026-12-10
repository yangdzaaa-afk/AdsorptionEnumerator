"""Goal-specific retention is distinct from a scoring/optimization technique."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import threading

import numpy as np
import pytest

from adsorption_support.backend_config import BackendOptions, load_backend_config
from adsorption_support.refinement import refine_result
from adsorption_support.result_catalog import screening_summary, view_rows
from adsorption_support.result_selection import export_selected, load_run
from adsorption_support.selection_groups import grouped_plan, training_plan, training_pool_ids
from adsorption_support.single_point import reselect_result
from adsorption_support.tests.test_single_point import CoordinateScore, ROOT, geometric_run, options, model_factory
from adsorption_support.workflow import screening_plan_text
from adsorption_support.workflow_controls import fields, from_values


def candidates():
    # Protocol probes deliberately have the same local descriptor, nearby
    # geometries and very different predictions; they are not scientific data.
    return [{"candidate_id": i + 1, "status": "evaluated", "energy_eV": energy,
             "max_force_eV_per_angstrom": force, "contact_class": "same", "conformer_id": 0,
             "coords": [[0., 0., 3. + i * .01]],
             "geometry_summary": {"kind": "atom", "label": "单原子", "side": "top", "height_angstrom": 3.}}
            for i, (energy, force) in enumerate([(0., .01), (.05, .02), (3., 1.), (10., 5.), (30., 50.)])]


def features(count):
    return [{"vectors": np.array([[1., 0.]]), "labels": ["O"]} for _ in range(count)]


def training_options(**changes):
    return {**options(), "research_goal": "training_data", "model_mode": "screen_relax", **changes}


def test_training_retains_near_high_energy_large_force_candidates_search_does_not():
    rows = candidates()
    search = grouped_plan(rows, features(len(rows)), 4, 0.)
    train = training_plan(rows, features(len(rows)), 4)
    assert len(search["indices"]) == 1
    assert search["indices"] == [0]
    assert len(train["indices"]) == 4 and 4 in train["indices"]
    assert not train["energy_window_applied"] and not train["force_cutoff_applied"]
    assert not train["one_per_similarity_group"]
    assert train["prediction_regions"]["energy_eV"]["minimum"] == 0.
    assert train["prediction_regions"]["energy_eV"]["maximum"] == 30.
    assert train["prediction_regions"]["max_force_eV_per_angstrom"]["maximum"] == 50.
    assert {detail["vasp_task"] for detail in train["selection_details"].values()} == {"single_point_energy_forces"}


def test_unscored_valid_geometry_has_an_exploration_opportunity_and_pool_is_bounded():
    rows = candidates()
    rows.append({**rows[0], "candidate_id": 9, "status": "failed", "energy_eV": None,
                 "max_force_eV_per_angstrom": None})
    train = training_plan(rows, features(len(rows)), 2)
    assert 5 in train["indices"]
    assert train["reasons"][5] == "training_prediction_unknown"
    assert len(training_pool_ids(rows, 3)) == 3
    assert 9 in training_pool_ids(rows, 2)
    assert training_pool_ids(rows, 3) == training_pool_ids(list(reversed(rows)), 3)
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        training_plan(rows, features(len(rows)), 3, cancel_event=stop)


@pytest.mark.parametrize("value", [None, True, [], {}, "unknown"])
def test_invalid_goals_are_not_silently_replaced(value):
    with pytest.raises(ValueError, match="research_goal"):
        BackendOptions.from_dict({"research_goal": value})


def test_goal_preserves_saved_search_mode_and_disables_pruning_and_relaxation():
    old = BackendOptions.from_dict({})
    train = BackendOptions.from_dict({"research_goal": "training_data", "model_mode": "screen_relax",
                                     "descriptor_budget": 20, "selection_budget": 20})
    assert old.research_goal == "structure_search" and old.effective_model_mode == "screen_relax"
    assert train.model_mode == "screen_relax" and train.effective_model_mode == "single_point"
    values = fields(train.as_dict(), enabled=True)
    assert from_values(values)["research_goal"] == "training_data"
    with pytest.raises(ValueError, match="能量窗"):
        from_values({**values, "energy_prune": True})
    text = screening_plan_text({"backend": train.as_dict()})
    assert "训练数据准备" in text and "单点能量/力标注" in text and "不做模型预优化" in text


@pytest.mark.parametrize("with_model", [False, True])
def test_real_generation_training_selection_export_and_zero_relaxation(tmp_path, with_model):
    pytest.importorskip("dscribe", reason="真实训练选样需要真实 SOAP")
    result = geometric_run(tmp_path / "source")
    originals = {Path(p).name: Path(p).read_bytes() for p in result["files"]}
    record = refine_result(result["output"], training_options(models=options()["models"] if with_model else []),
                           calculator_factory=model_factory if with_model else None)
    assert record["status"] == "completed", record.get("error")
    assert record["research_goal"] == "training_data" and record["requested_model_mode"] == "screen_relax"
    assert len(record["recommended"]) == 2
    assert record["counts"]["model_relaxation_attempts"] == 0
    assert record["counts"]["model_single_point_successes"] == (len(originals) if with_model else 0)
    assert record["retention_audit"]["selection_deleted_files"] == 0
    assert sum(record["retention_audit"]["dispositions"].values()) == len(originals)
    assert not list(Path(result["output"]).glob("refinement_*/pre_relaxed"))
    for row in record["recommended"]:
        assert (Path(record["manifest"]).parent / row["file"]).read_bytes() == originals[row["source_file"]]
        assert row["numerical_converged"] is None and row["vasp_task"] == "single_point_energy_forces"
    catalog, rows, _ = load_run(result["output"])
    assert not catalog.get("catalog_warnings")
    assert "训练数据准备" in "\n".join(screening_summary(catalog, rows))
    selected = view_rows(rows, "recommended", active=catalog["active_refinement"])
    assert all(row["research_goal"] == "training_data" for row in selected)
    exported = export_selected(result["output"], selected, tmp_path / "export", layout="directories")
    frozen = json.loads((Path(exported["output"]) / "selection.json").read_text(encoding="utf-8"))
    assert all(row["vasp_task"] == "single_point_energy_forces" for row in frozen["candidates"])
    reopened, exported_rows, _ = load_run(exported["output"])
    assert not reopened.get("catalog_warnings")
    assert all(row["research_goal"] == "training_data" for row in exported_rows)
    assert all(Path(p).read_bytes() == originals[Path(p).name] for p in result["files"])


def test_model_load_failure_and_missing_predictions_do_not_empty_training_selection(tmp_path):
    pytest.importorskip("dscribe")
    result = geometric_run(tmp_path / "source")
    @contextmanager
    def broken(config):
        raise ValueError("deliberate model load failure")
        yield  # pragma: no cover
    record = refine_result(result["output"], training_options(), calculator_factory=broken)
    assert record["status"] == "completed_with_errors", record.get("error")
    assert record["model_load_error"]
    assert len(record["recommended"]) == 2
    assert record["counts"]["model_energy_force_evaluations"] == 0
    assert all(row["primary_model_energy_eV"] is None for row in record["recommended"])
    assert record["screening_basis"] == "training_geometry_diversity"


def test_unscored_training_round_reselects_without_inventing_model_failures(tmp_path):
    pytest.importorskip("dscribe")
    result = geometric_run(tmp_path / "source")
    record = refine_result(result["output"], training_options(models=[]))
    reused = reselect_result(result["output"])
    assert reused["status"] == "completed", reused.get("error")
    assert len(reused["recommended"]) == 2
    assert reused["counts"]["model_energy_force_evaluations"] == 0
    assert reused["counts"]["model_single_point_failures"] == 0
    assert reused["counts"]["model_single_point_unknown"] == record["counts"]["original_candidates"]


def test_changed_source_is_not_treated_as_a_valid_training_geometry(tmp_path):
    pytest.importorskip("dscribe")
    result = geometric_run(tmp_path / "source")
    changed = Path(result["files"][0])
    changed.write_bytes(changed.read_bytes() + b"\n")
    record = refine_result(result["output"], training_options(models=[]))
    assert record["status"] == "completed_with_errors", record.get("error")
    assert record["retention_audit"]["dispositions"]["invalid_source_identity"] == 1
    assert record["counts"]["source_identity_failures"] == 1
    assert record["counts"]["model_single_point_failures"] == 0
    assert changed.name not in {r["source_file"] for r in record["recommended"]}
    assert hashlib.sha256(changed.read_bytes()).hexdigest() == next(
        r["input_sha256"] for r in record["candidates"] if r["source_file"] == changed.name)


def test_failed_prediction_can_be_selected_for_training_without_invented_energy(tmp_path):
    pytest.importorskip("dscribe")
    result = geometric_run(tmp_path / "source")
    @contextmanager
    def partly_failing(config):
        class PartlyFailing(CoordinateScore):
            attempts = 0
            def calculate(self, *args, **kwargs):
                self.attempts += 1
                if self.attempts == 2:
                    raise ValueError("deliberate one-candidate prediction failure")
                super().calculate(*args, **kwargs)
        yield PartlyFailing()
    record = refine_result(result["output"], training_options(), calculator_factory=partly_failing)
    assert record["status"] == "completed_with_errors", record.get("error")
    failed = next(row for row in record["candidates"] if row["status"] == "failed")
    assert failed["geometry_valid"]
    selected = next(row for row in record["recommended"] if row["candidate_id"] == failed["candidate_id"])
    assert selected["prediction_status"] == "unknown" and selected["primary_model_energy_eV"] is None
    assert selected["selection_reason"] == "training_prediction_unknown"


def test_explicit_cli_goal_and_terminal_summary_use_the_same_task_contract():
    from adsorption_support.terminal_ui import TerminalApp
    from adsorption_support.task_store import cli_argv
    spec = importlib.util.spec_from_file_location("goal_cli", ROOT / "adsorption-C.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    config = program.cli_settings(program.parser().parse_args(["--cli", "--research-goal", "training_data"]))
    assert config["backend"]["research_goal"] == "training_data"
    assert config["backend"]["site_backends"] == ("native", "pymatgen")
    replay = program.cli_settings(program.parser().parse_args(cli_argv(config)[2:]))
    assert replay["backend"]["research_goal"] == "training_data"
    assert "单点能量/力标注" in TerminalApp.brief_plan(replay)


def test_loading_tool_configuration_does_not_override_the_users_research_goal(tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(json.dumps({"site_backends": ["native"]}), encoding="utf-8")
    assert load_backend_config(path, research_goal_default="training_data").research_goal == "training_data"
    assert load_backend_config(path).research_goal == "structure_search"
    path.write_text(json.dumps({"site_backends": ["native"], "research_goal": "structure_search"}), encoding="utf-8")
    assert load_backend_config(path, research_goal_default="training_data").research_goal == "structure_search"


def test_terminal_adopts_desktop_training_settings_and_restores_an_old_task(tmp_path):
    from adsorption_support.terminal_ui import TerminalApp
    app = TerminalApp(None, None, None, {"options": {}, "backend": None}, store_path=tmp_path / "tasks.json")
    app.adopt(fields(training_options(models=[]), enabled=True))
    assert app.config["backend"]["research_goal"] == "training_data"
    app.adopt({"backend": {"site_backends": ["native"]}, "options": {}})
    assert BackendOptions.from_dict(app.config["backend"]).research_goal == "structure_search"


def test_terminal_can_select_training_without_prompting_for_search_optimization():
    from types import SimpleNamespace
    from adsorption_support.terminal_ui import TerminalApp
    from adsorption_support.geometry import SamplingOptions
    prompts = []
    def choice(label, choices, default):
        prompts.append(label)
        return "training_data" if "科研用途" in label else default
    app = SimpleNamespace(config={"backend": BackendOptions(site_backends=("native",), models=tuple(options()["models"]),
                                                           model_mode="screen_relax").as_dict(),
                                  "options": asdict(SamplingOptions())},
                          choice=choice, ask=lambda label, default: default,
                          number=lambda label, default, **kwargs: default, write=lambda message: None)
    TerminalApp.workflow_step(app)
    assert app.config["backend"]["research_goal"] == "training_data"
    assert not any("模型模式" in label for label in prompts)


def test_direct_staged_entry_cannot_relax_training_candidates(monkeypatch):
    from adsorption_support import staged_screening
    marker = {}
    monkeypatch.setattr(staged_screening, "screen_single_points", lambda *args, **kwargs: marker)
    settings = BackendOptions.from_dict({"research_goal": "training_data"})
    assert staged_screening.screen_relax("unused", settings) is marker
    with pytest.raises(ValueError, match="新建轮次"):
        staged_screening.screen_relax("unused", settings, resume="old/backend.json")
