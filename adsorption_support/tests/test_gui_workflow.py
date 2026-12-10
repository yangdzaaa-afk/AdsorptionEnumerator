"""Native result views share identities, exact export bytes and saved choices."""

import json
import pytest

from adsorption_support import gui
from adsorption_support.result_selection import load_browser_state, load_run
from adsorption_support.tests import test_gui as base_gui
from adsorption_support.tests.test_result_catalog import add_round, catalog_export_byte_stubs
from adsorption_support.tests.test_result_selection import make_run
from adsorption_support.workflow_controls import fields


@pytest.fixture
def ui_root(monkeypatch):
    yield from base_gui.tk_root.__wrapped__(monkeypatch)


@pytest.fixture
def ui_settings(tmp_path):
    return base_gui.settings.__wrapped__(tmp_path)


def test_research_goal_controls_restore_search_preferences_and_replay_cli(ui_root, ui_settings, tmp_path, monkeypatch):
    from adsorption_support.task_store import cli_argv, atomic_json
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    app._apply_settings({"backend": {"site_backends": ["native"], "research_goal": "training_data",
                                     "model_mode": "screen_relax", "descriptor_budget": 20, "relaxation_budget": 10}})
    assert app.collect_config()["backend"]["research_goal"] == "training_data"
    assert all(str(w.cget("state")) == "disabled" for w in app._search_workflow_widgets)
    assert str(app._entries["secondary_enabled"].cget("state")) == "normal"
    app.values["research_goal"].set("structure_search")
    assert app.collect_config()["backend"]["model_mode"] == "screen_relax"
    assert all(str(w.cget("state")) == "normal" for w in app._search_workflow_widgets)
    app.values["research_goal"].set("training_data")
    argv = cli_argv(app._settings_snapshot())
    assert json.loads(argv[argv.index("--backend-json") + 1])["research_goal"] == "training_data"
    tools = tmp_path / "tools.json"
    atomic_json(tools, {"site_backends": ["native"]})
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kwargs: str(tools))
    load_button = next(w for w in app._editable if isinstance(w, gui.ttk.Button)
                       and w.cget("text") == "加载位点 / 本地模型配置…")
    load_button.invoke()
    assert app.values["research_goal"].get() == "training_data"
    old = tmp_path / "old.json"
    atomic_json(old, {"schema_version": "adsorption-settings-3", "settings": {"backend_enabled": False}})
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kwargs: str(old))
    app.load_settings()
    assert app.values["research_goal"].get() == "structure_search"


@pytest.mark.parametrize("source", ["task_settings", "effective_config"])
def test_research_goal_history_restores_goal_and_old_task_does_not_inherit_training(tmp_path, source):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from adsorption_support.task_store import atomic_json
    config = {"backend": {"research_goal": "training_data"}}
    if source == "task_settings":
        atomic_json(tmp_path / "task_settings.json", {"schema_version": "adsorption-task-settings-2", "settings": config})
        metadata = {}
    else:
        metadata = {"effective_config": config}
    app = SimpleNamespace(_append_log=Mock())
    restored = gui.AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, metadata)
    assert restored["research_goal"] == "training_data"
    if source == "task_settings":
        atomic_json(tmp_path / "task_settings.json", {"schema_version": "adsorption-task-settings-2", "settings": {"adsorbate": "smiles:O"}})
        metadata = {}
    else:
        metadata = {"effective_config": {"adsorbate": "smiles:O"}}
    restored = gui.AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, metadata)
    assert restored["research_goal"] == "structure_search"


def test_model_views_keep_original_and_endpoint_checks_and_actual_preview_path(ui_root, ui_settings, tmp_path, monkeypatch):
    catalog_export_byte_stubs.__wrapped__(monkeypatch)
    root, _ = make_run(tmp_path)
    add_round(root, "refinement_one")
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    result, rows, metadata = load_run(root)
    app._run_metadata = metadata
    app._task_kind = "reopen"
    app._finished(result, rows, False)
    assert app.result_view.get() == "推荐结构"
    assert len(app._visible_rows()) == 1
    endpoint = app._result_rows[app._current_index]
    assert endpoint["structure_state"] == "pre_relaxed"
    app._load_selected_preview()
    assert app.embedded_preview.loads[-1][0] == root / endpoint["file"]
    app.toggle_checked()
    app.note_text.set("终点备注")
    app.result_view.set("全部几何初态")
    app._filter_changed()
    original = app._result_rows[app._current_index]
    app.toggle_checked()
    assert len(app._checked_files) == 2 and original["structure_id"] != endpoint["structure_id"]
    app._browser_key("Down")
    app._browser_key("Up")
    app._save_browser_state()
    saved = load_browser_state(root)
    assert len(saved["checked_structure_ids"]) == 2
    assert saved["result_view"] == "original"
    from adsorption_support.terminal_results import ResultBrowser
    terminal = ResultBrowser(root, write=lambda text: None)
    assert terminal.view == "original" and len(terminal.checked) == 2
    terminal.command("view endpoints")
    assert len(terminal.visible()) == 1
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(tmp_path / "export"))
    (tmp_path / "export").mkdir()
    app.export_checked()
    # Poll exactly this operation, keeping the Tk main thread active.
    from adsorption_support.tests.test_gui_real_flow import wait_for
    wait_for(ui_root, lambda: not app._selection_busy)
    selection = next((tmp_path / "export").glob("*/selection.json"))
    exported = json.loads(selection.read_text(encoding="utf-8"))
    assert {r["structure_state"] for r in exported["candidates"]} == {"original", "pre_relaxed"}
    for item in exported["candidates"]:
        assert (selection.parent / item["file"]).read_bytes() == (root / item["source_file"]).read_bytes()
    terminal.command("view endpoints")
    app._finished(*load_run(root)[:2], False)
    assert len(app._checked_files) == 2 and app._notes[endpoint["file"]] == "终点备注"
    assert app.result_view.get() == "模型终点"


def test_flow_controls_survive_settings_restore_and_copy_cli(ui_root, ui_settings):
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    values = fields({"site_backends": ["native", "voronoi"], "selection_budget": 7}, enabled=True)
    app._apply_settings(values)
    app.values["soap_enabled"].set(False)
    config = app.collect_config()
    assert config["backend"]["site_backends"] == ("native", "voronoi")
    assert config["backend"]["selection_budget"] == 7 and not config["backend"]["postprocess"]
    from adsorption_support.task_store import cli_argv
    argv = cli_argv(app._settings_snapshot())
    assert json.loads(argv[argv.index("--backend-json") + 1])["postprocess"] is False
    app._apply_settings({"backend": None})
    assert "backend" not in app.collect_config()
