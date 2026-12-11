"""Native goal controls share CLI semantics and preserve historical choices."""

import json

import pytest

from adsorption_support import gui
from adsorption_support.tests import test_gui as base
from adsorption_support.task_store import cli_argv


@pytest.fixture
def ui_root(monkeypatch):
    yield from base.tk_root.__wrapped__(monkeypatch)


@pytest.fixture
def ui_settings(tmp_path):
    return base.settings.__wrapped__(tmp_path)


def test_goal_production_and_evaluation_controls_roundtrip(ui_root, ui_settings):
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    app._apply_settings({"backend": {"site_backends": ["native"], "research_goal": "training_data",
        "screening_strategy": "geometry", "training_output": "all", "model_evaluation_budget": 7},
        "options": {"training_perturbations": True, "fit_evaluation_budget": 29,
                    "conformer_policy": "reference_ensemble", "terminal_hydrogen_rotations": 3,
                    "constrained_internal_samples": 2, "joint_torsions": True,
                    "experimental_multidentate": True, "max_denticity": 3,
                    "perturbation_scales": {"contact": .04, "position": .03, "rotation": .06, "internal": .01}}})
    actual = app.collect_config()
    assert actual["backend"]["screening_strategy"] == "geometry"
    assert actual["backend"]["training_output"] == "all"
    assert actual["backend"]["model_evaluation_budget"] == 7
    assert actual["options"]["training_perturbations"]
    assert actual["options"]["perturbation_scales"]["contact"] == .04
    assert actual["options"]["fit_evaluation_budget"] == 29
    assert actual["options"]["conformer_policy"] == "reference_ensemble"
    assert actual["options"]["terminal_hydrogen_rotations"] == 3
    assert actual["options"]["constrained_internal_samples"] == 2
    assert actual["options"]["joint_torsions"] and actual["options"]["experimental_multidentate"]
    assert actual["options"]["max_denticity"] == 3
    argv = cli_argv(app._settings_snapshot())
    assert "--training-perturbations" in argv
    assert json.loads(argv[argv.index("--perturbation-scales")+1])["internal"] == .01
    assert argv[argv.index("--conformer-policy")+1] == "reference_ensemble"
    assert argv[argv.index("--constrained-internal-samples")+1] == "2"
    assert "--joint-torsions" in argv and "--experimental-multidentate" in argv
    report = app.show_search_coverage()
    assert report.master is app.preview_frame
    report.destroy()
    app.clear_filters()
    assert app.category_filter.get() == "全部类别"


def test_old_settings_do_not_inherit_new_production_controls(ui_root, ui_settings, tmp_path, monkeypatch):
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    app.values["training_perturbations"].set(True)
    app.values["fit_evaluation_budget"].set("22")
    app.values["conformer_policy"].set(gui.CONFORMER_POLICIES["reference_ensemble"])
    app.values["terminal_hydrogen_rotations"].set("3")
    app.values["constrained_internal_samples"].set("2")
    saved = tmp_path / "old.json"
    saved.write_text(json.dumps({"schema_version": "adsorption-settings-3", "settings": {"backend_enabled": False}}), encoding="utf-8")
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kwargs: str(saved))
    app.load_settings()
    assert not app.values["training_perturbations"].get()
    assert app.values["fit_evaluation_budget"].get() == ""
    assert app.values["conformer_policy"].get() == gui.CONFORMER_POLICIES["auto_ensemble"]
    assert app.values["terminal_hydrogen_rotations"].get() == "0"
    assert app.values["constrained_internal_samples"].get() == "0"


def test_parent_comparison_uses_structure_identity(ui_root, ui_settings):
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    app._result_rows = [
        {"candidate_id": 4, "structure_id": "parent", "file": "parent.vasp", "structure_state": "original"},
        {"candidate_id": 7, "file": "child.vasp", "structure_state": "original",
         "training_proposal": json.dumps({"parent_candidate_id": 4})}]
    app._current_index = 1
    app.pin_parent()
    assert app._reference_index == 0
    assert "#4" in app.compare_text.get()
