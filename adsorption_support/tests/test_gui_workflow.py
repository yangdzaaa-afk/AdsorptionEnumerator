"""Native result views share identities, exact export bytes and saved choices."""

import json
from pathlib import Path
import pytest

from adsorption_support import gui
from adsorption_support.result_selection import load_browser_state, load_run
from adsorption_support.tests import test_gui as base_gui
from adsorption_support.tests.test_gui_real_flow import wait_for
from adsorption_support.tests.test_result_catalog import add_round, catalog_export_byte_stubs
from adsorption_support.tests.test_result_selection import make_run
from adsorption_support.workflow_controls import fields


@pytest.fixture
def ui_root(monkeypatch):
    yield from base_gui.tk_root.__wrapped__(monkeypatch)


@pytest.fixture
def ui_settings(tmp_path):
    return base_gui.settings.__wrapped__(tmp_path)


def test_co_pose_review_preserves_parent_and_exports_only_manual_choice(ui_root, ui_settings, tmp_path, monkeypatch):
    from adsorption_support.tests.test_input_integrity import program, run

    source = run(program.__wrapped__(), tmp_path, "name:CO", options={"anchors": "1", "tilts": [15.]})
    # The selected earlier round is for training even though the latest is for search.
    for name, goal in (("refinement_a", "training_data"), ("refinement_b", "structure_search")):
        folder = Path(source["output"]) / name
        folder.mkdir()
        (folder / "backend.json").write_text(json.dumps({"status": "completed", "research_goal": goal}), encoding="utf-8")
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    result, rows, app._run_metadata = load_run(source["output"])
    app._task_kind = "restore"
    app._finished(result, rows, False)
    app.refinement_filter.set("refinement_a")
    app._filter_changed()
    app.toggle_checked()
    app.note_text.set("原结果备注")
    original = app._checked_files.copy()
    app._custom_columns = ["candidate"]
    app._table_columns_changed()
    app.values["adsorbate"].set("name:NH3")
    inputs = app._settings_snapshot()
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(tmp_path))
    app.pose_button.invoke()
    wait_for(ui_root, lambda: not app._selection_busy)
    comparison = app.result["output"]
    assert comparison != source["output"] and app.pose_button.cget("text") == "返回原结果"
    assert app._settings_snapshot() == inputs and not app._checked_files
    assert "邻例提示" in app.progress_text.get() and "保持 C 近邻" in app.result_detail.get()
    assert app._run_metadata["pose_comparison"]["source"]["selection_refinement_id"] == "refinement_a"
    assert "改善" in app.result_detail.get()
    assert gui._pose_measure(0.0001) == "0.0001" and gui._pose_measure(1e-15) == "0"
    assert tuple(app.tree.cget("displaycolumns"))[:3] == ("checked", "candidate", "pose_variant")
    assert app.tree.set("0", "pose_variant") == "原始构型" and "原始构型" in app.reference_label.cget("text")
    assert app._reference_index == 0 and app._current_index == 1
    left, right = app._reference_previews
    wait_for(ui_root, lambda: right.loads and right.loads[-1][-1].get("pose_variant"))
    assert left.loads[-1][-1]["pose_variant"] == "original"
    turn = next(i for i, row in enumerate(app._result_rows) if row["pose_variant"] == "rotation")
    app._show_page(0, preferred_index=turn)
    wait_for(ui_root, lambda: right.loads[-1][-1]["pose_variant"] == "rotation")
    current = app._result_rows[app._current_index]
    assert right.loads[-1][-1]["pose_variant"] == current["pose_variant"] == "rotation"
    title = app.tree.set(str(turn), "pose_variant")
    assert title in app.preview_title.get() and "°" in app.preview_title.get()
    assert "C→O 倾角" in app.pose_differences.get() and "C–Cu #" in app.pose_differences.get()
    original_delta = app.pose_differences.get()
    app.pin_reference()
    assert "不变" in app.pose_differences.get()
    app._show_page(0, preferred_index=0)
    app.pin_reference()
    app._show_page(0, preferred_index=turn)
    assert app.pose_differences.get() == original_delta
    app.toggle_checked()
    app.note_text.set("选择这个修正版")
    app.sort_results("pose_variant")
    app.pose_button.invoke()
    wait_for(ui_root, lambda: not app._selection_busy)
    assert app.result["output"] == source["output"] and app._settings_snapshot() == inputs
    assert app._checked_files == original and app.note_text.get() == "原结果备注"
    assert tuple(app.tree.cget("displaycolumns")) == ("candidate",)
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: comparison)
    app.open_existing()
    wait_for(ui_root, lambda: not app._selection_busy)
    assert app._settings_snapshot() == inputs and app._reference_window is not None
    assert app.pose_differences.get() == original_delta
    # A late callback from the previous comparison cannot act for the new left pane.
    right = app._reference_previews[1]
    state = right.get_state()
    left.callbacks["on_state"]({"display": {"show_labels": True}})
    assert right.get_state() == state
    assert app._checked_files == {current["file"]} and app.note_text.get() == "选择这个修正版"
    app.preview_export()
    listing = next(w for w in app.analysis_frame.winfo_children() if isinstance(w, gui.ttk.Treeview))
    assert listing.set(listing.get_children()[0], "state") == title
    advice = gui._pose_advice(app._run_metadata["pose_comparison"])
    assert any(advice in w.cget("text") and "不代表能量排序" in w.cget("text")
               for w in app.analysis_frame.winfo_children() if isinstance(w, gui.ttk.Label))
    target = tmp_path / "out"
    target.mkdir()
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(target))
    app.export_checked()
    wait_for(ui_root, lambda: not app._selection_busy)
    selection = next(target.glob("*/selection.json"))
    item, = json.loads(selection.read_text(encoding="utf-8"))["candidates"]
    assert item["pose_variant"] == current["pose_variant"] and item["user_note"] == "选择这个修正版"
    assert item["research_goal"] == "training_data" and item["vasp_task"] == "single_point_energy_forces"
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(selection.parent))
    app.open_existing()
    wait_for(ui_root, lambda: not app._selection_busy)
    assert app._reference_index is None and app._reference_window is None
    assert not app.pose_differences.get()
    assert "仅转动" in app.preview_title.get() and "导出" in app.progress_text.get()
    assert not app._checked_files and app.note_text.get() == "选择这个修正版"
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda title, text, **kwargs: errors.append(text))
    path = Path(source["metadata"])
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    app.pose_button.invoke()
    wait_for(ui_root, lambda: not app._selection_busy)
    assert errors and "任务信息已改变" in errors[-1]
    assert app.result["output"] == str(selection.parent.resolve())


def test_co_subset_relocates_only_a_verified_source(ui_root, ui_settings, tmp_path, monkeypatch):
    import csv

    from adsorption_support.pose_versions import create_pose_comparison
    from adsorption_support.result_selection import export_selected
    from adsorption_support.tests.test_input_integrity import program, run

    source = Path(run(program.__wrapped__(), tmp_path, "name:CO", options={"anchors": "1", "tilts": [15.]})["output"])
    row = load_run(source)[1][0]
    comparison = tmp_path / "对照"
    _, versions, _ = create_pose_comparison(source, row, comparison)
    rotation = next(r for r in versions if r["pose_variant"] == "rotation")
    subset = Path(export_selected(comparison, [rotation], tmp_path)["output"]).rename(tmp_path / "转交 子集")
    moved = source.rename(tmp_path / "新位置")
    candidate = moved / row["file"]
    original = candidate.read_bytes()
    metadata = (subset / "metadata.json").read_bytes()
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda title, text, **kwargs: errors.append(text))
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(subset))
    app.open_existing()
    wait_for(ui_root, lambda: not app._selection_busy)
    app.toggle_checked()
    app.note_text.set("核对仅转动")
    checked = app._checked_files.copy()

    def locate(folder):
        monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(folder))
        app.pose_button.invoke()
        wait_for(ui_root, lambda: not app._selection_busy)
        assert (subset / "metadata.json").read_bytes() == metadata

    locate("")
    assert not errors and "继续" in app.status.get() and app.result["output"] == str(subset.resolve())
    locate(comparison)
    assert len(errors) == 1 and app.result["output"] == str(subset.resolve())
    candidate.write_bytes((comparison / rotation["file"]).read_bytes())
    locate(moved)
    assert len(errors) == 2 and app.result["output"] == str(subset.resolve())
    candidate.unlink()
    locate(moved)
    assert len(errors) == 3 and app.result["output"] == str(subset.resolve())
    assert app._checked_files == checked and app.note_text.get() == "核对仅转动"
    assert app._export_rows()[0]["pose_variant"] == "rotation"
    candidate.write_bytes(original)
    # Identical POSCAR and metadata bytes alone do not identify the selected record.
    manifest = moved / "manifest.csv"
    saved = manifest.read_bytes()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    records[0]["candidate_id"] = "999"
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    locate(moved)
    assert len(errors) == 4 and app.result["output"] == str(subset.resolve())
    manifest.write_bytes(saved)
    locate(moved)
    assert len(errors) == 4 and app.result["output"] == str(moved.resolve())
    assert load_browser_state(subset)["checked_files"] == list(checked)
    assert candidate.read_bytes() == original


def test_co_handoff_shows_and_can_clear_a_manifest_note_without_ui_state(ui_root, ui_settings, tmp_path, monkeypatch):
    from adsorption_support.result_selection import export_selected
    from adsorption_support.tests.test_pose_versions import real_co_comparison

    review, _ = real_co_comparison.__wrapped__(tmp_path)
    turn = load_run(review)[1][2]
    handoff = Path(export_selected(review, [{**turn, "user_note": "移交备注"}], tmp_path)["output"])
    (handoff / "browse_state.json").unlink()
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(handoff))
    app.open_existing()
    wait_for(ui_root, lambda: not app._selection_busy)
    assert app.note_text.get() == "移交备注" and not app._checked_files
    app.toggle_checked()
    app.note_text.set("")
    assert app._export_rows()[0]["user_note"] == ""
    app.open_existing()
    wait_for(ui_root, lambda: not app._selection_busy)
    assert app.note_text.get() == app._export_rows()[0]["user_note"] == ""


def test_co_coverage_warning_distinguishes_complete_votes_from_coordination_support():
    text = gui._pose_detail({"environment": {"support_count": 12},
                             "coordination_review": {"within_bounds": False, "references": 53, "mean": 6., "std": 0.}})
    assert "12/12" in text and "金属配位超出参考范围" in text
    assert "仍可手动比较" in text and "同类 C 接触参考 53 例" in text


def test_co_review_explains_stored_veto_without_implying_a_second_recommendation():
    pose = dict(suggestion="original", environment=dict(supported=True, support_count=12),
                coordination_review=dict(within_bounds=False, references=25,
                                         model_suggestion="translation", review_suggestion="original"),
                variants={action: dict(allowed=True, reason="通过建议条件") for action in ("translation", "joint")})
    saved = json.dumps(pose)
    text = gui._pose_detail(pose)
    assert "超出参考范围，建议保留原位" in text and "通过建议条件" not in text
    assert text.count("满足邻例条件，但未被最终推荐") == 2 and json.dumps(pose) == saved
    review = pose["coordination_review"]
    review["references"] = 0
    assert "无相同 C 接触数的参考" in gui._pose_advice(pose)
    review.update(references=25, within_bounds=True, review_suggestion="translation")
    assert "原任务" in gui._pose_advice(pose)
    pose["suggestion"] = "translation"
    assert "仅平移" in gui._pose_advice(pose) and gui._pose_detail(pose).count("最终建议") == 1


def test_co_review_distinguishes_reference_shortage_from_insufficient_votes():
    pose = dict(suggestion="original", environment=dict(supported=False, support_count=4),
                coordination_review=dict(within_bounds=True, references=6, model_suggestion="original"))
    assert "同类共 6 例，相近样本不足（4/12）" in gui._pose_advice(pose)
    pose["coordination_review"]["references"] = 53
    assert "同类共 53 例，相近样本不足（4/12）" in gui._pose_advice(pose)
    pose["environment"].update(supported=True, support_count=12)
    assert "预计几何收益或支持票数不足" in gui._pose_advice(pose)
    pose["variants"] = {"joint": dict(allowed=False)}
    assert "不重复的修正版" in gui._pose_detail(pose) and "仍可手动比较" not in gui._pose_detail(pose)


def test_comparison_camera_publishes_gestures_not_late_resize_frames(ui_root):
    from types import SimpleNamespace
    from adsorption_support.embedded_viewer import EmbeddedPreview

    changes = []
    view = EmbeddedPreview(ui_root, on_state=changes.append)
    view.set_comparing(True)
    view._camera_key = "slab"
    view._worker = SimpleNamespace(send=lambda message: None)

    def frame(request, position):
        view._accept_frame_camera({"camera_key": "slab", "camera": {"position": position}, "request_id": request})

    try:
        frame(view._send("load"), 1)
        resize = view._send("size")
        frame(resize, 1)
        assert len(changes) == 1
        silent = view.set_camera({"position": 2}, notify=False)
        frame(resize, 1)
        assert view.get_state()["cameras"]["slab"] == {"position": 2}
        frame(silent, 2)
        frame(view._send("quality"), 2)
        assert len(changes) == 1
        view.choose_view("top")
        frame(view._send("size"), 3)
        assert [state["cameras"]["slab"]["position"] for state in changes] == [1, 3]
        view.set_comparing(False)
        frame(view._send("size"), 3)
        assert len(changes) == 3
    finally:
        view._worker = None
        view.close()


def test_generation_uses_only_the_current_molecular_identity(ui_root, ui_settings, tmp_path):
    from adsorption_support.drawing_chemistry import drawing_from_source

    path = str(tmp_path / ("drawing-" + "b" * 24 + ".mol"))
    ui_settings.update(adsorbate=path, anchors="3")
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings, resolver_callback=lambda *args: None)
    revision, key = app._identity_revision, app._identity_key()
    identity = {"formula": "CO2", "canonical_smiles": "O=C=O", "molecular_charge": 0, "spin_multiplicity": None}
    app._accept_identity_preview(revision, key, identity, None)
    current = app.generation_inputs.get()
    assert "CO2" in current and "O=C=O" in current and "电荷 0" in current and "多重度 未知" in current
    assert "drawing-" not in current and app.values["adsorbate"].get() == path
    assert "允许原子 #3" in app.binding_summary.get()
    assert "允许锚点 3（原子编号）" in app.effective_settings_short.get()
    app.values["required_anchor_indices"].set("1，3")
    assert "必需原子 #1、#3" in app.binding_summary.get()
    app._molecule_editor.restore(drawing_from_source("smiles:[OH-]"))
    assert current in app.generation_inputs.get() and "本次不采用" in app.generation_inputs.get()
    app._update_identity({"formula": "H2", "molecular_charge": 1})
    assert "CO2" in app.input_identity.get() and "CO2" in app.generation_inputs.get()
    app.values["adsorbate"].set("name:NH3")
    app._accept_identity_preview(revision, key, identity, None)
    assert "CO2" not in app.generation_inputs.get() and "待确认" in app.generation_inputs.get()
    app._accept_identity_preview(app._identity_revision, app._identity_key(),
                                 {"formula": "H3N", "molecular_charge": 0}, None)
    assert "H3N" in app.generation_inputs.get()
    app.values["molecular_charge"].set("1")
    assert "H3N" not in app.generation_inputs.get() and "电荷 0" not in app.generation_inputs.get()


def _check_generation_layout(app, root, face):
    control = app._entries["binding_kinds"]
    width = control.master.winfo_width()
    glyph = face.measure("原")
    unit = glyph or max(1, face.metrics("linespace"))
    narrow, wide = 20 * unit + 54, 44 * unit + 76
    expected = 3 if width >= wide else 0 if width < narrow else 1
    details = dict(root=root.winfo_width(), common=width, glyph=glyph, unit=unit,
                   scaling=root.tk.call("tk", "scaling"), breaks=(narrow, wide),
                   binding=control.winfo_width(), requested=control.winfo_reqwidth())
    assert control.grid_info()["column"] == expected, details
    assert control.winfo_width() >= max(control.winfo_reqwidth(), face.measure(app.binding_summary.get()) + 16), details


def test_generation_form_uses_short_number_fields_and_preserves_anchor_text(ui_root, ui_settings):
    from tkinter import font

    ui_settings.update(anchors="3", max_candidates=64)
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    app.notebook.select(app.enumeration_tab)
    ui_root.geometry("1280x820+16+16")
    ui_root.deiconify()
    ui_root.update()
    budget = app._entries["max_candidates"]
    assert budget.winfo_width() <= budget.winfo_reqwidth()
    assert app._entries["max_denticity"].winfo_width() <= budget.winfo_width()
    face = font.nametofont("TkDefaultFont", root=ui_root)
    _check_generation_layout(app, ui_root, face)
    assert app.collect_config()["options"]["max_candidates"] == 64


def test_generation_form_keeps_anchor_visible_when_toggling_options_at_large_text(ui_root, ui_settings):
    from tkinter import font

    ui_settings.update(anchors="3", max_candidates=64)
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    app.notebook.select(app.enumeration_tab)
    ui_root.geometry("1280x820+16+16")
    ui_root.deiconify()
    ui_root.update()
    face = font.nametofont("TkDefaultFont", root=ui_root)
    face.configure(size=-22)
    ui_root.geometry("820x690+16+16")
    ui_root.update()
    assert "#3" in app.binding_summary.get()
    _check_generation_layout(app, ui_root, face)
    header, = app.workflow_controls.master.grid_slaves(row=0)
    assert str(gui.ttk.Style(ui_root).lookup(header.cget("style"), "anchor")) == "w"
    header.invoke()
    ui_root.update()
    assert app.workflow_controls.grid_info()
    _check_generation_layout(app, ui_root, face)
    header.invoke()
    ui_root.update()
    assert not app.workflow_controls.grid_info()
    _check_generation_layout(app, ui_root, face)
    assert app.collect_config()["options"]["max_candidates"] == 64


@pytest.mark.parametrize("scale", [1.33, 1.8])
def test_generation_form_reflows_on_each_side_of_inner_breakpoints(ui_root, ui_settings, scale):
    from tkinter import font

    ui_root.tk.call("tk", "scaling", scale)
    ui_settings.update(anchors="3")
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    app.notebook.select(app.enumeration_tab)
    ui_root.deiconify()
    ui_root.update()
    face = font.nametofont("TkDefaultFont", root=ui_root)
    unit = face.measure("原") or max(1, face.metrics("linespace"))
    common = app._entries["binding_kinds"].master
    # Isolate the inner frame from platform-dependent sashes and scrollbars.
    # Real Configure events drive both transitions, including the return trip.
    common.grid_remove()
    narrow, wide = 20 * unit + 54, 44 * unit + 76
    for width, column in ((wide, 3), (wide - 1, 1), (narrow - 1, 0), (narrow, 1), (wide, 3)):
        common.place(x=0, y=0, width=width)
        ui_root.update()
        assert common.winfo_width() == width
        assert app._entries["binding_kinds"].grid_info()["column"] == column, (scale, unit, width)


def test_hypothesis_supplement_preserves_hidden_check_and_undo(ui_root, ui_settings, tmp_path):
    app = gui.create_app(ui_root, lambda **kwargs: None, ui_settings)
    result = base_gui._result(tmp_path, count=4)
    rows = [dict(candidate_id=i, file=Path(file).name, anchor_indices="[1]", anchor_element="N",
                 axis_tilt_degrees=125., tilt=135., axis_elements='["N","O"]',
                 site_type="bridge" if i == 1 else "off_symmetry", structure_state="original")
            for i, file in enumerate(result["files"], 1)]
    app._task_kind = "open"
    app._finished(result, rows, False)
    app.toggle_checked()
    first = app._checked_files.copy()
    app.hypothesis_filter.set("偏心 N1")
    app._filter_changed()
    assert len(app._visible_rows()) == 3 and "隐藏 1" in app.selection_text.get()
    assert "125.00°" in app.result_selection_status.get()
    app.supplement_checked(3)
    wait_for(ui_root, lambda: not app._selection_busy)
    assert first < app._checked_files and len(app._export_rows()) == 3
    assert app.selection_text.get() == "勾选可见 2 · 隐藏 1 · 拟导出 3"
    app.undo_selection()
    assert app._checked_files == first
    snapshot = app._supplement_scope()
    app.clear_filters()
    app._finish_supplement(snapshot, 3, [rows[1]])
    assert app._checked_files == first


def test_supplement_keeps_hidden_training_check_out_of_unscored_search_round(ui_root, ui_settings, tmp_path, monkeypatch):
    from adsorption_support.tests.test_selection_provenance import add_scoring_round
    root, _ = make_run(tmp_path)
    add_round(root, "refinement_a")
    add_scoring_round(root, "refinement_b", "training_data")
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    result, rows, app._run_metadata = load_run(root)
    app._task_kind = "reopen"
    app._finished(result, rows, False)
    app.result_view.set("全部几何初态")
    app.refinement_filter.set("refinement_b")
    app.hypothesis_filter.set("#6")
    app._filter_changed()
    app.check_visible(True)
    original = app._checked_sources.copy()
    app.refinement_filter.set("refinement_a")
    app.hypothesis_filter.set("#59")
    app._filter_changed()
    assert app.selection_text.get() == "勾选可见 0 · 隐藏 1 · 拟导出 1"
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda title, text, **kwargs: errors.append(text))
    app.supplement_checked(2)
    wait_for(ui_root, lambda: not app._selection_busy)
    assert errors and "训练单点" in errors[0]
    assert app._checked_sources == original and len(app._export_rows()) == 1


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
    app.browse_backend_config()
    assert app.values["research_goal"].get() == "training_data"
    old = tmp_path / "old.json"
    atomic_json(old, {"schema_version": "adsorption-settings-3", "settings": {"backend_enabled": False}})
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kwargs: str(old))
    app.load_settings()
    assert app.values["research_goal"].get() == "structure_search"


def test_model_summary_follows_the_selected_workflow_without_losing_the_model(ui_root, ui_settings, tmp_path):
    weights = tmp_path / "surface.model"
    weights.touch()
    model = {"kind": "mace", "name": "Cu 界面", "path": str(weights), "profile": "mace-mh1-oc20-pbe",
             "head": "oc20_usemppbe"}
    app = gui.create_app(ui_root, lambda **kwargs: {}, {**ui_settings, **fields({"models": [model]}, enabled=True)})
    assert "SOAP 开 · ML 开" in app.effective_settings_short.get()
    app.values["screening_strategy"].set("纯几何")
    assert "SOAP 关 · ML 关" in app.effective_settings_short.get()
    assert app.model_mode_text.get() == "本次跳过模型"
    assert "surface.model" in app.generation_model.get()
    assert not app.collect_config()["backend"]["models"]
    app.values["soap_enabled"].set(False)
    assert not app.collect_config()["backend"]["postprocess"]
    app.values["soap_enabled"].set(True)
    app.values["screening_strategy"].set("全库 ML")
    app.values["research_goal"].set("training_data")
    app.values["training_output"].set("全部有效构型")
    assert "SOAP 关 · ML 关" in app.effective_settings_short.get()
    assert app.model_mode_text.get() == "本次跳过模型"
    assert not app.collect_config()["backend"]["models"]
    app.values["training_output"].set("代表性选样")
    assert "SOAP 开 · ML 开" in app.effective_settings_short.get()
    assert app.model_mode_text.get() == "训练用途 · 单点评价"
    assert app.collect_config()["backend"]["models"][0]["path"] == str(weights)
    app.values["research_goal"].set("structure_search")
    assert app.model_mode_text.get() == "单点评价 + 预优化"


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


def test_checked_round_survives_filter_undo_and_preview(ui_root, ui_settings, tmp_path, monkeypatch):
    from adsorption_support.tests.test_selection_provenance import add_scoring_round
    root, _ = make_run(tmp_path)
    add_scoring_round(root, "refinement_a", "structure_search")
    add_scoring_round(root, "refinement_b", "training_data")
    app = gui.create_app(ui_root, lambda **kwargs: {}, ui_settings)
    result, rows, app._run_metadata = load_run(root)
    rows[0].update(closest_self_image='{"distance": 1.317, "atom_pair": [1, 2], "image": [1, 0, 0]}',
                   flags='["periodic_image_close_contact"]')
    app._task_kind = "reopen"
    app._finished(result, rows, False)
    app.refinement_filter.set("refinement_a")
    app._filter_changed()
    app.check_visible(True)
    app.note_text.set("保留原始备注")
    app.refinement_filter.set("refinement_b")
    app._filter_changed()
    app.check_visible(False)
    app.undo_selection()
    app._show_result_inspector()
    assert "来自 refinement_a" in app.result_selection_status.get()
    app.preview_export()
    listing = next(w for w in app.analysis_frame.winfo_children() if isinstance(w, gui.ttk.Treeview))
    assert "1.3170 Å · 短接触" in listing.item(listing.get_children()[0], "values")
    target = tmp_path / "new"
    monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(target))
    app.export_checked()
    wait_for(ui_root, lambda: not app._selection_busy)
    item, = json.loads(next(target.glob("*/selection.json")).read_text(encoding="utf-8"))["candidates"]
    assert item["vasp_task"] == "geometry_optimization"
    assert item["user_note"] == "保留原始备注"
    assert item["selection_refinement_id"] == "refinement_a"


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


def test_generation_review_and_small_trial_run_from_the_workbench(ui_root, ui_settings, tmp_path):
    surface = Path(gui.__file__).parent / "examples" / "POSCAR_Cu111"
    ui_settings.update(poscar=str(surface), max_candidates=321, off_symmetry=0)
    result = base_gui._result(tmp_path)
    requests = []

    def generate(**options):
        requests.append(options)
        return result

    app = gui.create_app(ui_root, generate, ui_settings)
    ui_root.geometry("820x690+12+12")
    ui_root.deiconify()
    app.generation_model.set("模型与权重\n" + "模型参数与适用体系\n" * 20)
    app.generation_review_button.invoke()
    ui_root.update()
    assert app.generation_review_text.winfo_height() >= 60
    assert app.notebook.select() == str(app.enumeration_tab)
    assert app.generation_review.winfo_manager() == "pack"
    wait_for(ui_root, lambda: app._summary_worker is not None and not app._summary_worker.is_alive())
    wait_for(ui_root, lambda: "预检：全表面几何位点" in app.summary_text.get())
    assert "总起点预算上限 321" in app.generation_review_text.get("1.0", "end-1c")
    assert not app.summary_text.get().startswith("正在预检")
    assert "预检未完成" not in app.summary_text.get()

    app.values["max_candidates"].set("400")
    assert "请重新核对" in app.generation_review_text.get("1.0", "end-1c")
    app.trial_button.invoke()
    base_gui._drain_until_finished(ui_root, app)
    assert requests[0]["options"]["max_candidates"] == 100
    assert app.result["output"] == result["output"]
    app.restore_trial_button.invoke()
    assert app.collect_config()["options"]["max_candidates"] == 400
    assert app.result["output"] == result["output"]
    assert app.notebook.select() == str(app.enumeration_tab)


def test_result_column_editor_reuses_the_panel_and_preserves_choices(ui_root, ui_settings, tmp_path):
    app = gui.create_app(ui_root, lambda **_kwargs: {}, ui_settings)
    app.result = base_gui._result(tmp_path)
    initial_columns = tuple(app.tree.cget("displaycolumns"))
    action = "选择与排列结果列…"
    app.result_actions_menu.invoke(action)
    panel = app.analysis_frame
    listing = panel.column_listing
    assert app.notebook.select() == str(app.results_tab)
    assert set(listing.selection()) == set(initial_columns)
    assert listing.get_children()[:len(initial_columns)] == initial_columns
    listing.selection_set(("candidate",))
    app.result_actions_menu.invoke(action)
    assert app.analysis_frame is panel and listing.selection() == ("candidate",)
    tools = next(frame for frame in panel.winfo_children()
                 if isinstance(frame, gui.ttk.Frame) and len(frame.winfo_children()) == 4)
    buttons = {button.cget("text"): button for button in tools.winfo_children()}
    buttons["上移"].invoke()
    listing.selection_set(("checked", "candidate"))
    buttons["应用"].invoke()
    assert app.analysis_frame is None
    assert tuple(app.tree.cget("displaycolumns")) == ("candidate", "checked")
    for full in (True, False):
        app.full_columns.set(full)
        app._table_columns_changed()
    assert tuple(app.tree.cget("displaycolumns")) == ("candidate", "checked")
    app._save_browser_state()
    assert load_browser_state(app.result["output"])["custom_columns"] == ["candidate", "checked"]
