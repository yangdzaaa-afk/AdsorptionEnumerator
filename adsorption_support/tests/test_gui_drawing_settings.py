"""Native sketching and configuration selection use the actual desktop flow."""
from copy import deepcopy
from types import SimpleNamespace
import json
from threading import Event, current_thread
import time

import pytest

from adsorption_support import gui
from adsorption_support.drawing_chemistry import drawing_from_source
from adsorption_support.desktop_settings import recommended_values, effective_text, DESKTOP_PRESET
from adsorption_support.molecule_editor import MoleculeEditor
from adsorption_support.tests import test_gui as base_gui
from adsorption_support.workflow_controls import fields, from_values


@pytest.fixture
def ui_root(monkeypatch):
    yield from base_gui.tk_root.__wrapped__(monkeypatch)


def test_recommendation_is_explicit_preserves_input_and_model_references():
    original = dict(gui.DEFAULTS, **fields({"models": [{"kind": "mace", "name": "existing", "path": "/local/model"}]}, enabled=True),
                    distance_policy="auto", poscar="/input/POSCAR", adsorbate="[NH]O")
    before = deepcopy(original)
    new = recommended_values(original)
    assert original == before
    assert new["poscar"] == original["poscar"] and new["adsorbate"] == original["adsorbate"]
    assert new["distance_policy"] == "auto" and new["conformer_policy"] == "auto_ensemble"
    assert new["workflow_preset"] == DESKTOP_PRESET
    assert new["model_enabled"]
    backend = from_values(new)
    assert backend["models"][0]["path"] == "/local/model"
    assert backend["model_evaluation_budget"] is None


def test_effective_summary_does_not_claim_ml_when_backend_is_off():
    text = effective_text({"backend_enabled": False, "model_enabled": True, "soap_enabled": True,
                           "distance_policy": "auto"}, "恢复上次保存配置")
    assert "ML 关闭" in text and "SOAP 关闭" in text
    assert "恢复上次保存配置" in text and "自动识别" in text


def test_compact_summary_shows_the_budget_when_postprocessing_is_off():
    text = effective_text({"backend_enabled": True, "model_enabled": True, "soap_enabled": False,
                           "max_candidates": "64"}, "当前配置", compact=True)
    assert "总起点预算 64" in text
    assert "SOAP 关 · ML 关" in text
    assert "允许锚点 重原子" in text and "必需锚点 无" in text and "拟合评价 未设上限" in text
    bounded = effective_text(dict(fit_evaluation_budget=0, anchors="1,4", required_anchor_indices="4"),
                             "当前配置", compact=True)
    assert "允许锚点 1,4" in bounded and "必需锚点 4" in bounded and "拟合评价 0" in bounded


def test_advanced_parameters_round_trip_and_validate():
    settings = fields(enabled=True)
    settings.update(model_fmax="0.05", model_maxstep="0.08", model_energy_window="0.3")
    backend = from_values(settings)
    assert backend["relaxation"]["fmax"] == .05
    assert backend["relaxation"]["maxstep"] == .08
    assert backend["grouping"]["energy_window_eV"] == .3
    restored = fields(backend, enabled=True)
    assert restored["model_fmax"] == .05 and restored["model_energy_window"] == .3
    settings["model_fmax"] = "nan"
    with pytest.raises(ValueError):
        from_values(settings)


def wait(root, predicate):
    deadline = time.monotonic() + 15
    while not predicate() and time.monotonic() < deadline:
        root.update()
        time.sleep(.01)
    assert predicate()


def test_sketch_draw_edit_anchor_undo_validate_and_accept_3d(ui_root, tmp_path):
    accepted = []
    editor = MoleculeEditor(ui_root, tmp_path, accepted.append)
    try:
        ui_root.update()
        editor.element.set("N")
        editor.press(SimpleNamespace(x=220, y=180))
        editor.element.set("O")
        editor.move(SimpleNamespace(x=290, y=180))
        editor.release(SimpleNamespace(x=290, y=180))
        assert len(editor.drawing["atoms"]) == 2
        assert len(editor.drawing["bonds"]) == 1
        assert editor.atom_status.get().startswith("N  #1")
        assert editor.element.get() == "O"
        editor.apply_atom()
        assert editor.drawing["atoms"][0]["symbol"] == "N"
        editor.tool.set("吸附锚点")
        editor.press(SimpleNamespace(x=220, y=180))
        assert editor.drawing["anchors"] == [0]
        editor.undo()
        assert editor.drawing["anchors"] == []
        editor.redo()
        assert editor.drawing["anchors"] == [0]
        editor.check()
        wait(ui_root, lambda: not editor.busy)
        assert editor.checked_revision == editor.revision, editor.status.get()
        assert "H 数 3" in editor.status.get()
        editor.accept()
        wait(ui_root, lambda: bool(accepted))
        assert accepted[0]["anchors"] == [1]
        assert accepted[0]["formula"] == "H3NO"
        assert editor.closed
    finally:
        editor.close()


def test_workbench_footer_guides_a_drawing_from_review_to_generation(ui_root, tmp_path, monkeypatch):
    from adsorption_support import task_store

    monkeypatch.setattr(task_store, "default_store_path", lambda: tmp_path / "task-history.json")
    settings = base_gui.settings.__wrapped__(tmp_path)
    settings["adsorbate"] = ""
    app = gui.create_app(ui_root, lambda **_kwargs: None, settings)
    app.draw_molecule()
    ui_root.update()
    editor = app._molecule_editor
    assert app.next_molecule_button.cget("text") == "输入吸附物"
    panes = app.workspaces[str(app.basic_tab)]
    panes.toggle(panes.left)
    app.next_molecule_button.invoke()
    assert str(panes.left) in panes.panes()

    drawing = drawing_from_source("smiles:[OH-]")
    drawing["anchors"] = [0]
    editor.restore(drawing)
    assert app.next_molecule_button.cget("text") == "核对化学身份"
    app.notebook.select(app.enumeration_tab)
    ui_root.update()
    assert "绘图草稿待使用" in app.generation_inputs.get()
    assert "disabled" in app.start_button.state()
    app.values["adsorbate"].set("name:CO2")
    assert "name:CO2\n绘图草稿待使用" in app.generation_inputs.get()
    assert "disabled" not in app.start_button.state()
    app.generation_molecule_button.invoke()
    assert app.notebook.select() == str(app.basic_tab)
    assert app.next_molecule_button.cget("text") == "核对化学身份"
    app.preview_molecule_input()
    assert app.next_molecule_button.cget("text") == "生成设置 →"
    app.show_drawing()

    app.next_molecule_button.invoke()
    wait(ui_root, lambda: editor.checked_revision == editor.revision)
    assert "电荷 -1" in editor.status.get() and "锚点 [1]" in editor.status.get()
    assert app.next_molecule_button.cget("text") == "生成三维并使用"
    app.next_molecule_button.invoke()
    wait(ui_root, lambda: app.molecule_view_visible and not editor.busy)
    assert app.values["molecular_charge"].get() == "-1"
    assert app.values["molecular_multiplicity"].get() == ""
    assert app.values["anchors"].get() == "1"
    assert "绘图草稿待使用" not in app.generation_inputs.get()
    assert app._desktop_snapshot()["drawing_applied"]
    assert app.next_molecule_button.cget("text") == "生成设置 →"
    app.next_molecule_button.invoke()
    assert app.notebook.select() == str(app.enumeration_tab)


def test_drawing_spin_is_validated_and_applied_with_the_drawing(ui_root, tmp_path, monkeypatch):
    from adsorption_support import task_store

    monkeypatch.setattr(task_store, "default_store_path", lambda: tmp_path / "task-history.json")
    settings = base_gui.settings.__wrapped__(tmp_path)
    settings.update(adsorbate="name:CO2", molecular_multiplicity=1)
    app = gui.create_app(ui_root, lambda **_kwargs: None, settings)
    app.draw_molecule()
    editor = app._molecule_editor
    drawing = drawing_from_source("smiles:[OH]")
    drawing["anchors"] = [0]
    editor.restore(drawing)
    assert editor.multiplicity.get() == ""
    editor.drawing["atoms"][0]["radicals"] = 0
    app.next_molecule_button.invoke()
    wait(ui_root, lambda: not editor.busy)
    assert "自由基电子填写为 0" in editor.status.get()
    assert editor.selected == 0
    assert editor.drawing["atoms"][0]["radicals"] == 0
    assert app.values["adsorbate"].get() == "name:CO2"
    editor.radicals.set("1")
    editor.apply_atom()
    editor.multiplicity_entry.insert(0, "1")
    app.next_molecule_button.invoke()
    wait(ui_root, lambda: not editor.busy)
    assert "分子电荷与多重度不相容" in editor.status.get()
    assert app.values["adsorbate"].get() == "name:CO2"

    editor.multiplicity.set("2")
    editor.undo()
    assert editor.multiplicity.get() == "1"
    editor.redo()
    assert app._desktop_snapshot()["drawing"]["spin_multiplicity"] == "2"
    assert app.values["molecular_multiplicity"].get() == "1"
    app.next_molecule_button.invoke()
    wait(ui_root, lambda: editor.checked_revision == editor.revision)
    for detail in ("电荷 0", "H 数 1", "自由基电子 1", "多重度 2", "锚点 [1]"):
        assert detail in editor.status.get()
    app.next_molecule_button.invoke()
    wait(ui_root, lambda: app.molecule_view_visible and not editor.busy)
    options = app.collect_config()["options"]
    assert (options["molecular_charge"], options["molecular_multiplicity"], options["anchors"]) == (0, 2, "1")
    payload = json.loads(next((tmp_path / "drawn_molecules").glob("*.drawing.json")).read_text(encoding="utf-8"))
    assert payload["spin_multiplicity"] == 2
    app.values["adsorbate"].set("name:CO2")
    assert app.values["molecular_multiplicity"].get() == ""


def test_drawing_clipboard_restores_whole_spin_and_prompts_when_metadata_is_missing(ui_root, tmp_path, monkeypatch):
    app = gui.create_app(ui_root, lambda **_kwargs: None, base_gui.settings.__wrapped__(tmp_path))
    app.draw_molecule()
    editor = app._molecule_editor
    clipboard = []
    monkeypatch.setattr(editor.canvas, "clipboard_clear", clipboard.clear)
    monkeypatch.setattr(editor.canvas, "clipboard_append", clipboard.append)
    monkeypatch.setattr(editor.canvas, "clipboard_get", lambda: clipboard[0])
    drawing = drawing_from_source("[NH]O")
    drawing.update(spin_multiplicity="2", anchors=[1])
    editor.restore(drawing)
    editor.select({1})
    editor.copy_selection()
    wait(ui_root, lambda: not editor.busy)
    assert "AdsorptionAnchors" in clipboard[0]
    assert "AdsorptionSpinMultiplicity" not in clipboard[0]

    editor.select({0, 1})
    editor.copy_selection()
    wait(ui_root, lambda: not editor.busy)
    full = clipboard[0]
    assert "AdsorptionSpinMultiplicity" in full
    editor.clear()
    editor.paste()
    wait(ui_root, lambda: not editor.busy)
    assert editor.multiplicity.get() == "2" and editor.drawing["anchors"] == [1]

    editor.paste()
    wait(ui_root, lambda: not editor.busy)
    assert editor.multiplicity.get() == ""
    assert "合并" in editor.status.get() and "自旋多重度" in editor.status.get()
    editor.undo()
    assert editor.multiplicity.get() == "2"
    app.next_molecule_button.invoke()
    wait(ui_root, lambda: editor.checked_revision == editor.revision)
    assert "多重度 2" in editor.status.get()
    app.next_molecule_button.invoke()
    wait(ui_root, lambda: app.molecule_view_visible and not editor.busy)
    options = app.collect_config()["options"]
    assert (options["molecular_multiplicity"], options["anchors"]) == (2, "2")

    clipboard[:] = [full.split(">  <", 1)[0]]
    app.draw_molecule()
    editor.clear()
    editor.paste()
    wait(ui_root, lambda: not editor.busy)
    assert editor.multiplicity.get() == ""
    assert "核对自旋多重度" in editor.status.get()
    assert app.values["molecular_multiplicity"].get() == "2"


@pytest.mark.parametrize("change", ["replace_input", "new_task", "reuse_surface"])
def test_pending_drawing_cannot_replace_the_new_adsorbate(ui_root, tmp_path, monkeypatch, change):
    settings = base_gui.settings.__wrapped__(tmp_path)
    settings["adsorbate"] = "name:CO2" if change == "replace_input" else ""
    app = gui.create_app(ui_root, lambda **_kwargs: None, settings)
    app.draw_molecule()
    editor = app._molecule_editor
    drawing = drawing_from_source("smiles:[OH-]")
    drawing["anchors"] = [0]
    editor.restore(drawing)
    app.next_molecule_button.invoke()
    wait(ui_root, lambda: editor.checked_revision == editor.revision)

    release = Event()
    workers = []

    def finish_drawing(*_args, **_kwargs):
        workers.append(current_thread())
        assert release.wait(10)
        return {"path": str(tmp_path / "old-drawing.mol"), "charge": -1, "anchors": [1], "formula": "HO-",
                "spin_multiplicity": 1}

    monkeypatch.setattr("adsorption_support.drawing_chemistry.save_drawing", finish_drawing)
    app.next_molecule_button.invoke()
    try:
        wait(ui_root, lambda: bool(workers))
        assert "disabled" in app.start_button.state()
        assert "正在从绘图生成三维" in app.generation_inputs.get()
        if change == "replace_input":
            app.values["adsorbate"].set("smiles:N")
            expected_source = "smiles:N"
            assert "disabled" not in app.start_button.state()
        elif change == "new_task":
            app.toolbar_buttons["new"].invoke()
            expected_source = ""
        else:
            app.reuse_task("molecule")
            expected_source = ""
        assert "正在从绘图生成三维" not in app.generation_inputs.get()
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=5)
    wait(ui_root, lambda: not editor.busy)
    assert app.values["adsorbate"].get() == expected_source
    assert app.values["molecular_charge"].get() == ""
    assert app.values["molecular_multiplicity"].get() == ""
    assert app.values["anchors"].get() == "heavy"
    if change == "new_task":
        assert editor.drawing["atoms"] == []
    else:
        assert editor.drawing == drawing


def test_restored_config_is_visible_and_recommended_button_changes_only_on_request(ui_root, tmp_path):
    settings = base_gui.settings.__wrapped__(tmp_path)
    settings.update(distance_policy="auto", backend_enabled=False)
    app = gui.create_app(ui_root, lambda **kwargs: None, settings)
    assert "自动识别接触机制" in app.effective_settings.get()
    assert "ML 关闭" in app.effective_settings.get()
    app.use_recommended_settings()
    assert app.values["distance_policy"].get() == gui.DISTANCE_POLICIES["auto"]
    assert app.values["conformer_policy"].get() == "按柔性分配（保留参考）"
    assert DESKTOP_PRESET in app.effective_settings.get()
    assert app.values["poscar"].get() == settings["poscar"]


def test_explicit_backend_json_does_not_inherit_new_control_defaults(ui_root, tmp_path):
    backend = {"relaxation": {"fmax": .04, "maxstep": .06}, "grouping": {"energy_window_eV": .25}}
    settings = base_gui.settings.__wrapped__(tmp_path)
    settings.update(backend_json=json.dumps(backend), backend_enabled=False)
    app = gui.create_app(ui_root, lambda **kwargs: None, settings)
    assert app.values["model_fmax"].get() == "0.04"
    assert app.values["model_maxstep"].get() == "0.06"
    assert app.values["model_energy_window"].get() == "0.25"
    assert not app.values["backend_enabled"].get()
    app._apply_settings({"backend_json": json.dumps({"relaxation": {"fmax": .08}}), "backend_enabled": False})
    assert app.values["model_fmax"].get() == "0.08"
