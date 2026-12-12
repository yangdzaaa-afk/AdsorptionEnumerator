"""Chinese search choices and historical GUI settings keep one explicit strategy."""

from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from adsorption_support import gui
from adsorption_support.geometry import SEARCH_STRATEGIES
from adsorption_support.task_store import atomic_json, cli_argv
from adsorption_support.tests import test_gui as base_gui


@pytest.fixture
def values(tmp_path):
    path = tmp_path / "POSCAR"
    path.touch()
    return {**gui.DEFAULTS, "poscar": str(path), "adsorbate": "smiles:O", "output": str(tmp_path / "results")}


@pytest.mark.parametrize("strategy", SEARCH_STRATEGIES)
@pytest.mark.parametrize("chinese", [False, True])
def test_strategy_parses_chinese_or_machine_choice_and_cli_replays_it(values, strategy, chinese):
    values["search_strategy"] = SEARCH_STRATEGIES[strategy] if chinese else strategy
    before = deepcopy(values)
    config = gui.parse_settings(values)
    assert config["options"]["search_strategy"] == strategy
    argv = cli_argv(values)
    assert argv[argv.index("--search-strategy") + 1] == strategy
    assert values == before


@pytest.mark.parametrize("value", [None, True, [], {}, "", "invalid"])
def test_explicit_invalid_gui_strategy_is_not_replaced_with_a_default(values, value):
    values["search_strategy"] = value
    with pytest.raises(gui.InputError) as caught:
        gui.parse_settings(values)
    assert caught.value.field == "search_strategy"


def test_partial_gui_patch_keeps_current_strategy_and_nested_choice_has_precedence():
    strategy, path = Mock(), Mock()
    app = SimpleNamespace(values={"search_strategy": strategy, "poscar": path},
                          site_values={}, binding_values={}, result=True)
    gui.AdsorptionApp._apply_settings_values(app, {"poscar": "new/POSCAR"})
    strategy.set.assert_not_called()
    gui.AdsorptionApp._apply_settings_values(app, {
        "search_strategy": "stratified", "options": {"search_strategy": SEARCH_STRATEGIES["adaptive"]}})
    strategy.set.assert_called_once_with(SEARCH_STRATEGIES["adaptive"])


@pytest.mark.parametrize("source", ["task_settings", "effective_config"])
@pytest.mark.parametrize("strategy", [None, "adaptive", SEARCH_STRATEGIES["adaptive"]])
def test_run_reopen_restores_recorded_strategy_and_missing_old_field_is_stable(tmp_path, source, strategy):
    options = {"conformers": 1}
    if strategy is not None:
        options["search_strategy"] = strategy
    metadata = {}
    if source == "task_settings":
        atomic_json(tmp_path / "task_settings.json", {"schema_version": "adsorption-task-settings-2", "settings": {"adsorbate": "smiles:O", **options}})
    elif source == "effective_config":
        metadata = {"effective_config": {"adsorbate": "smiles:O", "options": options}}
    else:
        metadata = {"input": "smiles:O", "sampling": options}
    app = SimpleNamespace(_append_log=Mock())
    restored = gui.AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, metadata)
    assert restored["search_strategy"] == ("stratified" if strategy is None else "adaptive")


def test_old_settings_file_and_trial_restore_explicit_stable_strategy(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    atomic_json(path, {"schema_version": "adsorption-settings-3", "settings": {"conformers": 1}})
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **_: str(path))
    app = SimpleNamespace(root=None, _apply_settings=Mock(), status=Mock(), result=False, _molecule_editor=Mock())
    gui.AdsorptionApp.load_settings(app)
    assert app._apply_settings.call_args.args[0]["search_strategy"] == "stratified"
    app._molecule_editor.supersede_save.assert_called_once_with()
    atomic_json(tmp_path / "task_settings.json", {"schema_version": "adsorption-task-settings-2", "settings": {"adsorbate": "smiles:O"},
                                                 "trial_full_settings": {"conformers": 12}})
    app = SimpleNamespace(_append_log=Mock())
    gui.AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {})
    assert app._trial_full_settings["search_strategy"] == "stratified"


@pytest.fixture
def ui_root(monkeypatch):
    yield from base_gui.tk_root.__wrapped__(monkeypatch)


def test_native_advanced_choice_and_full_chinese_snapshot_roundtrip(ui_root, tmp_path):
    values = base_gui.settings.__wrapped__(tmp_path)
    app = gui.create_app(ui_root, lambda **_: {}, values)
    variable = app.values["search_strategy"]
    assert variable.get() == SEARCH_STRATEGIES["stratified"]
    widget = next(widget for widget in app._editable
                  if isinstance(widget, gui.ttk.Combobox) and str(widget.cget("textvariable")) == str(variable))
    assert widget.master is app.experimental_form
    assert tuple(widget.cget("values")) == tuple(SEARCH_STRATEGIES.values())
    assert not app.angle_notice.winfo_manager()
    app._apply_settings({"options": {"search_strategy": "adaptive"}})
    assert variable.get() == SEARCH_STRATEGIES["adaptive"]
    assert app.angle_notice.winfo_manager() == "grid"
    assert "不受角度网格限制" in gui.generation_summary(app.collect_config())
    assert app.collect_config()["options"]["search_strategy"] == "adaptive"
    snapshot = app._settings_snapshot()
    argv = cli_argv(snapshot)
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("gui_search_replay", root / "adsorption-C.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    replay = program.cli_settings(program.parser().parse_args(argv[2:]))
    assert replay["options"]["search_strategy"] == "adaptive"
    assert replay["options"]["pipeline"] == "periodic_contact_v3"
    assert replay["options"]["surface_side"] == "top"
    app._apply_settings(snapshot)
    assert variable.get() == SEARCH_STRATEGIES["adaptive"]


def test_native_experiment_controls_restore_full_configuration_and_old_settings_reset(ui_root, tmp_path, monkeypatch):
    settings = base_gui.settings.__wrapped__(tmp_path)
    app = gui.create_app(ui_root, lambda **_: {}, settings)
    assert not app.show_experimental.get()
    options = {"search_strategy": "adaptive", "novelty_policy": "structural", "novelty_archive": "stratified",
               "local_refinement": True, "local_search_policy": "multiscale", "local_max_depth": 2}
    app._apply_settings({"options": options})
    assert app.show_experimental.get()
    config = app.collect_config()
    for field, value in options.items():
        assert config["options"][field] == value
    assert app.values["novelty_archive"].get() == gui.NOVELTY_ARCHIVES["stratified"]
    assert str(app._experiment_widgets["local_search_policy"].cget("state")) == "readonly"
    new_path, old_path = tmp_path / "new.json", tmp_path / "old.json"
    atomic_json(new_path, {"schema_version": "adsorption-settings-3", "settings": app._settings_snapshot()})
    atomic_json(old_path, {"schema_version": "adsorption-settings-3", "settings": {"conformers": 1, "search_strategy": "stratified"}})
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **_: str(old_path))
    app.load_settings()
    assert app.collect_config()["options"]["novelty_policy"] == "retention"
    assert app.collect_config()["options"]["local_refinement"] is False
    assert str(app._experiment_widgets["novelty_policy"].cget("state")) == "disabled"
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **_: str(new_path))
    app.load_settings()
    assert app.collect_config()["options"]["local_search_policy"] == "multiscale"


@pytest.mark.parametrize("source", ["task_settings", "effective_config"])
def test_experiment_history_restores_all_options_without_promoting_old_tasks(tmp_path, source):
    options = {"search_strategy": "adaptive", "novelty_policy": "structural", "novelty_archive": "stratified",
               "local_refinement": True, "local_search_policy": "multiscale", "local_max_depth": 2}
    if source == "task_settings":
        atomic_json(tmp_path / "task_settings.json", {"schema_version": "adsorption-task-settings-2", "settings": {"options": options}})
        metadata = {}
    elif source == "effective_config":
        metadata = {"effective_config": {"options": options}}
    else:
        metadata = {"sampling": options}
    app = SimpleNamespace(_append_log=Mock())
    restored = gui.AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, metadata)
    for field, value in options.items():
        assert restored[field] == value
