"""History restoration does not silently opt an old run into new distances."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from adsorption_support import gui
from adsorption_support.contact_distances import POLICIES
from adsorption_support.task_store import atomic_json


@pytest.mark.parametrize("source", ["task_settings", "effective_config", "legacy_sampling"])
@pytest.mark.parametrize("with_scales", [False, True])
def test_gui_old_run_is_legacy_before_defaults_are_merged(tmp_path, source, with_scales):
    app = SimpleNamespace(_append_log=Mock())
    options = {"conformers": 1, **({"distance_scales": [1.]} if with_scales else {})}
    metadata = {}
    if source == "task_settings":
        atomic_json(tmp_path / "task_settings.json", {"settings": {"adsorbate": "smiles:O", **options}})
    elif source == "effective_config":
        metadata = {"effective_config": {"adsorbate": "smiles:O", "options": options}}
    else:
        metadata = {"input": "smiles:O", "sampling": options}
    restored = gui.AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, metadata)
    assert restored["distance_policy"] == "legacy"


@pytest.mark.parametrize("policy", ["auto", "legacy"])
def test_gui_run_with_an_explicit_distance_policy_retains_it(tmp_path, policy):
    app = SimpleNamespace(_append_log=Mock())
    restored = gui.AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {
        "effective_config": {"options": {"distance_policy": policy, "distance_scales": [1.]}}})
    assert restored["distance_policy"] == policy


def test_partial_gui_setting_patch_keeps_current_distance_policy():
    policy = Mock()
    poscar = Mock()
    app = SimpleNamespace(values={"distance_policy": policy, "poscar": poscar},
                          site_values={}, binding_values={}, result=True)
    gui.AdsorptionApp._apply_settings_values(app, {"poscar": "new/POSCAR"})
    policy.set.assert_not_called()
    poscar.set.assert_called_once_with("new/POSCAR")


def test_gui_apply_accepts_nested_options_and_chinese_distance_choice():
    policy, scales = Mock(), Mock()
    app = SimpleNamespace(values={"distance_policy": policy, "distance_scales": scales},
                          site_values={}, binding_values={}, result=True)
    gui.AdsorptionApp._apply_settings_values(app, {
        "options": {"distance_policy": POLICIES["auto"], "distance_scales": [1.]}})
    policy.set.assert_called_once_with(POLICIES["auto"])
    scales.set.assert_called_once()


def test_old_settings_file_is_migrated_at_the_load_boundary(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    atomic_json(path, {"settings": {"conformers": 1}})
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **_: str(path))
    app = SimpleNamespace(root=None, _apply_settings=Mock(), status=Mock(), result=False)
    gui.AdsorptionApp.load_settings(app)
    assert app._apply_settings.call_args.args[0]["distance_policy"] == "legacy"


def test_old_trial_full_settings_are_migrated_for_later_restore(tmp_path):
    atomic_json(tmp_path / "task_settings.json", {
        "settings": {"adsorbate": "smiles:O"}, "trial_full_settings": {"conformers": 12}})
    app = SimpleNamespace(_append_log=Mock())
    gui.AdsorptionApp._load_run_settings(app, {"output": str(tmp_path)}, {})
    assert app._trial_full_settings["distance_policy"] == "legacy"


def test_malformed_settings_file_reports_failure_and_does_not_apply(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    atomic_json(path, {"settings": [1, 2]})
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **_: str(path))
    showerror = Mock()
    monkeypatch.setattr(gui.messagebox, "showerror", showerror)
    app = SimpleNamespace(root=None, _apply_settings=Mock(), status=Mock(), result=False)
    gui.AdsorptionApp.load_settings(app)
    app._apply_settings.assert_not_called()
    showerror.assert_called_once()
    assert showerror.call_args.args[0] == "设置读取失败"
