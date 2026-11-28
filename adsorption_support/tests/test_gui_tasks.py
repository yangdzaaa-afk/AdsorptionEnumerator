"""Run-setting restoration and recent-task transitions without native Tk."""

from types import SimpleNamespace

from adsorption_support.gui import AdsorptionApp, DEFAULTS
from adsorption_support.task_store import TaskStore, atomic_json


def loader():
    messages = []
    return SimpleNamespace(_append_log=messages.append), messages


def test_run_local_settings_take_precedence_and_do_not_import_old_atom_ids(tmp_path):
    app, messages = loader()
    atomic_json(tmp_path / "task_settings.json", {
        "settings": {"poscar": "old/POSCAR", "adsorbate": "name:CO2",
                     "anchors": "1,3", "surface_region_indices": [8, 9]},
    })
    value = AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {
        "effective_config": {"poscar": "wrong/POSCAR", "adsorbate": "name:O2"},
    })
    assert value["adsorbate"] == "name:CO2"
    assert value["anchors"] == "1,3"
    assert value["surface_region_indices"] == [8, 9]
    assert value["required_anchor_indices"] == DEFAULTS["required_anchor_indices"]
    assert not messages


def test_core_effective_config_flattens_options_without_losing_inputs(tmp_path):
    app, _messages = loader()
    value = AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {
        "effective_config": {"poscar": "surface.vasp", "adsorbate": "name:NH3",
                             "offline": True, "repeat": [2, 2, 1],
                             "options": {"anchors": "2", "surface_side": "bottom", "seed": 19}},
    })
    assert value["adsorbate"] == "name:NH3" and value["offline"] is True
    assert value["anchors"] == "2" and value["surface_side"] == "bottom"
    assert value["repeat"] == [2, 2, 1] and value["seed"] == 19
    assert "options" not in value


def test_pre_chemistry_run_keeps_its_original_geometric_search_policy(tmp_path):
    app, _ = loader()
    value = AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {
        "software": {"version": "3.2"},
        "effective_config": {"adsorbate": "smiles:CO", "options": {"anchors": "heavy"}},
    })
    assert value["chemistry_policy"] == "geometry"


def test_chemical_run_keeps_its_explicit_policy_on_reopen(tmp_path):
    app, _ = loader()
    value = AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {
        "effective_config": {"adsorbate": "smiles:CO", "options": {"chemistry_policy": "chon"}},
    })
    assert value["chemistry_policy"] == "chon"


def test_legacy_metadata_uses_input_as_molecule_and_reports_unknown_settings(tmp_path):
    app, messages = loader()
    value = AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {
        "input": "smiles:O", "source": "PubChem", "poscar": "legacy/POSCAR",
        "repeat": [1, 1, 1], "sampling": {"anchors": "all", "surface_side": "top"},
    })
    assert value["adsorbate"] == "smiles:O"
    assert value["poscar"] == "legacy/POSCAR"
    assert value["anchors"] == "all"
    assert messages and "未记录" in messages[0]


def test_malformed_task_settings_fall_back_to_core_metadata(tmp_path):
    app, messages = loader()
    atomic_json(tmp_path / "task_settings.json", {"settings": ["invalid"]})
    value = AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {
        "effective_config": {"adsorbate": "name:H2", "poscar": "POSCAR"},
    })
    assert value["adsorbate"] == "name:H2"
    assert "读取失败" in messages[0]


def test_unrecorded_legacy_settings_do_not_pretend_current_settings_are_run_inputs(tmp_path):
    app, messages = loader()
    assert AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {}) is None
    assert "未记录可复用设置" in messages[0]


def test_recent_transition_flushes_pending_browser_state_before_open(tmp_path):
    events = []
    app = SimpleNamespace(
        running=False, _selection_busy=False, _closing=False,
        recent_combo=SimpleNamespace(current=lambda: 0),
        _recent_records=[{"output": str(tmp_path)}],
        _save_browser_state=lambda: events.append("save"),
        _cancel_browser_save=lambda: events.append("cancel"),
        _run_selection_task=lambda kind, callback: events.append(kind),
    )
    AdsorptionApp.open_recent(app)
    assert events == ["save", "cancel", "open"]
    app.running = True
    AdsorptionApp.open_recent(app)
    assert events == ["save", "cancel", "open"]


def test_remembering_run_keeps_submitted_settings_separate_from_editor_defaults(tmp_path):
    store = TaskStore(tmp_path / "history.json")
    app = SimpleNamespace(
        task_store=store, result={"output": str(tmp_path / "run")},
        _run_settings_snapshot={"adsorbate": "name:CO2", "task_name": "saved run"},
        _settings_snapshot=lambda: {"adsorbate": "name:NH3", "task_name": "edited"},
        _refresh_recent=lambda: None,
        _append_log=lambda _message: None,
    )
    AdsorptionApp._remember_current_settings(app)
    record = store.load()
    assert record["defaults"]["adsorbate"] == "name:NH3"
    assert record["recent_tasks"][0]["settings"]["adsorbate"] == "name:CO2"
    assert record["recent_tasks"][0]["name"] == "saved run"
