"""One shared viewport, no molecule prerequisite, real reusable site pool."""
import json
from pathlib import Path
import time
from unittest.mock import Mock

import pytest

from adsorption_support import gui
from adsorption_support.tests import test_gui as base_gui
from adsorption_support.workflow_controls import fields


@pytest.fixture
def ui_root(monkeypatch):
    yield from base_gui.tk_root.__wrapped__(monkeypatch)


def wait(root, predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        root.update()
        time.sleep(.01)
    assert predicate()


def test_site_column_reserves_room_for_checked_four_digit_labels(ui_root, tmp_path):
    from tkinter import font

    table_font = font.nametofont("TkDefaultFont", root=ui_root)
    table_font.configure(size=round(table_font.cget("size") * 1.3))
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS, output=str(tmp_path)))
    panel = app._site_panel
    try:
        panel.rows = [{"site_id": "marker", "site_type": "off_symmetry", "site_index": 2001,
                       "surface_atoms": [], "sources": ["native"]}]
        panel.show_page(0)
        width = panel.tree.column("type", "width")
        panel.change_selection({"marker"})
        label = panel.tree.set("marker", "type")
        assert label == "✓ 偏心探索 2001"
        assert width >= table_font.measure(label) + 8
        assert panel.tree.column("type", "width") == width
    finally:
        panel.close()


def test_independent_site_stage_shares_viewport_and_applies_real_selection(ui_root, tmp_path):
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), adsorbate="", output=str(tmp_path / "output"), off_symmetry=0))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, lambda: panel.result is not None or (not panel.busy))
        assert panel.result, panel.status.get()
        assert len(panel.rows) == 24
        assert not panel.selected_ids
        assert panel.preview is app.input_preview
        assert not any(w.winfo_class() == "Toplevel" for w in ui_root.winfo_children())
        panel.clear_selection()
        panel.filter.set("顶位")
        panel.select_filtered()
        assert len(panel.selected_ids) == 4
        site_id = next(iter(panel.selected_ids))
        panel.toggle_site(site_id)
        assert len(panel.selected_ids) == 3
        panel.add_sites([site_id, "unknown-site"])
        assert len(panel.selected_ids) == 4
        panel.select_representatives()
        assert len(panel.selected_ids) == 4
        panel.view_mode.set("严格代表")
        panel.sync_sites()
        assert len(panel.preview.site_display["visible_ids"]) == 1
        assert len(panel.selected_ids) == 4
        assert not panel.preview.site_display["highlighted_ids"]
        panel.view_mode.set("当前等价组")
        panel.sync_sites()
        assert site_id in panel.preview.site_display["highlighted_ids"]
        assert len(panel.selected_ids) == 4
        panel.clear_selection()
        panel.select_current_group()
        assert panel.selected_ids
        panel.select_representatives()
        panel.box_mode.set(True)
        panel.mount_preview()
        assert panel.preview.site_pick_mode == "box"
        panel.apply()
        ui_root.update()
        assert app.notebook.select() == str(app.basic_tab)
        assert panel.preview.site_pick_mode == "box"
        assert app.values["site_catalog"].get() == panel.result["path"]
        app.values["adsorbate"].set("name:NH3")
        assert len(app.collect_config()["options"]["selected_site_ids"]) == 4
        assert app.values["site_catalog"].get() == panel.result["path"]
        app.values["repeat"].set("2,1,1")
        panel.apply()
        assert "变化" in panel.status.get()
    finally:
        panel.close()


def test_manual_atom_selection_adds_a_preserved_user_candidate(ui_root, tmp_path):
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), output=str(tmp_path / "output"), off_symmetry=0))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, lambda: not panel.busy)
        assert panel.result, panel.status.get()
        panel.manual_mode.set(True)
        app._input_atom_picked({"poscar_index": 9, "image": [0, 0, 0]})
        assert "原子 #9 · 镜像 (0, 0, 0)" in panel.manual_text.get()
        panel.manual_offset.set("0.12,0,0.2")
        panel.add_manual()
        wait(ui_root, lambda: not panel.busy)
        assert len(panel.rows) == 25, panel.status.get()
        assert any(s["sources"] == ["manual"] for s in panel.rows)
    finally:
        panel.close()


def test_3d_pick_reveals_the_site_and_selection_history_keeps_its_row(ui_root, tmp_path, monkeypatch):
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), adsorbate="name:CO2", output=str(tmp_path / "output"), off_symmetry=0))
    panel = app._site_panel
    panel.page_size = 4
    app.analyze_substrate_sites()
    try:
        wait(ui_root, lambda: not panel.busy)
        chosen = panel.rows[5]
        site_id = chosen["site_id"]
        assert not panel.tree.exists(site_id)
        preview_update = Mock(wraps=panel.preview.select_site)
        monkeypatch.setattr(panel.preview, "select_site", preview_update)
        panel.preview.callbacks["on_site"](site_id)
        ui_root.update()
        assert panel.page == 1
        assert panel.tree.selection() == (site_id,)
        assert panel.tree.focus() == site_id
        assert str(chosen["site_index"]) in panel.tree.set(site_id, "type")
        assert "实际坐标" in panel.detail.get()
        assert f"来源 {'、'.join(chosen['sources'])}" in panel.detail.get()
        for atom in chosen["surface_atoms"]:
            assert f"#{atom['index'] + 1} {atom['element']} · 镜像 {tuple(atom['image'])}" in panel.detail.get()
        assert not panel.evidence.winfo_manager()
        panel.evidence.reveal(True)
        assert panel.evidence.winfo_manager() == "grid"
        assert chosen["environment"] in panel.evidence_text.get()
        panel.collect_atom({"poscar_index": 9, "image": [0, 1, 0]})
        assert f"来源 {'、'.join(chosen['sources'])}" in panel.detail.get()
        assert panel.selected_ids == {site_id}
        assert preview_update.call_count == 1
        panel.selection_history()
        assert panel.tree.selection() == (site_id,)
        assert not panel.tree.set(site_id, "type").startswith("✓")
        panel.selection_history(redo=True)
        assert panel.tree.selection() == (site_id,)
        assert panel.tree.set(site_id, "type").startswith("✓")
        ui_root.geometry("820x690+12+12")
        ui_root.deiconify()
        ui_root.update()
        panel.view_mode.set("当前列表页")
        panel.sync_sites()
        assert set(panel.preview.site_display["visible_ids"]) == set(panel.tree.get_children())
        next_page = next(button for button in panel.pages.winfo_children() if button.cget("text") == "›")
        assert next_page.winfo_viewable()
        next_page.invoke()
        assert panel.page == 2 and not panel.tree.exists(site_id)
        assert set(panel.preview.site_display["visible_ids"]) == set(panel.tree.get_children())
        assert panel.selected_ids == {site_id}
        panel.filter.set("顶位" if chosen["site_type"] != "ontop" else "桥位")
        panel.show_page(0)
        panel.sync_sites()
        assert not panel.tree.exists(site_id)
        assert site_id not in panel.preview.site_display["visible_ids"]
        assert app.collect_config()["options"]["selected_site_ids"] == (site_id,)
    finally:
        panel.close()


def test_clearing_selection_cannot_silently_apply_all_sites(ui_root, tmp_path):
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), output=str(tmp_path / "output"), off_symmetry=0))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, lambda: panel.result is not None or not panel.busy)
        assert panel.result, panel.status.get()
        panel.clear_selection()
        panel.apply()
        assert "至少选择" in panel.status.get()
        assert not app.values["site_catalog"].get()
    finally:
        panel.close()


def test_disjoint_display_filters_explain_hidden_scope_without_changing_it(ui_root, tmp_path):
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), output=str(tmp_path / "output"), off_symmetry=2))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, lambda: not panel.busy)
        ui_root.geometry("820x690+12+12")
        ui_root.deiconify()
        ui_root.update()
        ids = [s["site_id"] for s in panel.rows if s["site_type"] == "bridge"][:3]
        for site_id in ids:
            panel.toggle_site(site_id)
        panel.view_mode.set("当前等价组")
        panel.filter.set("顶位")
        panel.show_page(0)
        panel.sync_sites()
        ui_root.update()
        assert "顶位 ∩ 当前等价组 无匹配" in panel.limit_text.get()
        assert f"0/{len(panel.rows)}" in panel.limit_text.get() and "隐藏的 3 个勾选" in panel.limit_text.get()
        assert not panel.preview.site_display["visible_ids"]
        assert panel.clear_display_button.winfo_viewable() and app.next_substrate_button.winfo_viewable()
        assert panel.preview.winfo_height() >= 150
        assert panel.image_box.winfo_viewable()
        panel.clear_display_button.invoke()
        assert panel.preview.site_display["visible_ids"] is None
        assert not panel.display_limits.winfo_manager()
        assert panel.selected_ids == set(ids) and panel.active_site == ids[-1]
        config = gui.small_trial_config(app.collect_config())
        assert set(config["options"]["selected_site_ids"]) == set(ids)
        assert config["options"]["off_symmetry"] == 2
    finally:
        panel.close()


def test_invalid_combination_does_not_partly_apply_catalog(ui_root, tmp_path, monkeypatch):
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), output=str(tmp_path / "output"), off_symmetry=0))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, lambda: not panel.busy)
        panel.toggle_site(panel.rows[0]["site_id"])
        panel.selection_mode.set("指定所选多齿组合")
        app.next_substrate_button.invoke()
        assert "2–3" in panel.status.get()
        assert "2–3" in app.status.get()
        assert app.notebook.select() == str(app.site_tab)
        assert not app.values["site_catalog"].get()
        assert app.values["site_sampling_policy"].get() == "all"
        app.notebook.select(app.enumeration_tab)
        ui_root.update()
        assert app.search_scope.get().startswith("待确认")
        with pytest.raises(gui.InputError, match="2–3"):
            app.collect_config()
        settings_file = tmp_path / "scope.json"
        monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **kw: str(settings_file))
        clipboard = ["existing clipboard contents"]
        monkeypatch.setattr(ui_root, "clipboard_clear", clipboard.clear)
        monkeypatch.setattr(ui_root, "clipboard_append", clipboard.append)
        app.save_settings()
        assert not settings_file.exists()
        app.copy_cli()
        assert clipboard == ["existing clipboard contents"]
        assert "2–3" in app.status.get()
        panel.selection_mode.set("限定结合中心池")
        config = app.collect_config()
        assert config["options"]["selected_site_ids"] == (panel.rows[0]["site_id"],)
        assert app.notebook.select() == str(app.enumeration_tab)
        panel.clear_selection()
        with pytest.raises(gui.InputError, match="至少选择"):
            app.collect_config()
        assert panel.apply(full_pool=True, advance=False)
        assert app.collect_config()["options"]["selected_site_ids"] == ()
    finally:
        panel.close()


def test_saving_and_copying_uses_visible_site_draft_without_changing_it(ui_root, tmp_path, monkeypatch):
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), output=str(tmp_path / "output"), off_symmetry=0))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, lambda: not panel.busy)
        app._task_kind = "generate"
        app._submitted_settings = app._settings_snapshot()
        app._finished(base_gui._result(tmp_path), [], False)
        app.notebook.select(app.site_tab)
        ui_root.update()
        selected = sorted(site["site_id"] for site in panel.rows[:2])
        panel.add_sites(selected)
        panel.selection_mode.set("指定所选多齿组合")
        assert panel.image_box.winfo_manager() == "pack"
        assert "A–B" in panel.image_text.get() and "Cu#" in panel.image_text.get()
        panel.image_policy.set("相对 A 最近像")
        assert panel.desktop_draft()["site_draft_image_policy"] == "相对 A 最近像"
        app.notebook.select(app.results_tab)
        ui_root.update()
        assert app.result_settings_button.winfo_manager() == "grid"
        compared = []
        monkeypatch.setattr(gui.messagebox, "showinfo", lambda _title, text, **kw: compared.append(text))
        app.result_settings_button.invoke()
        assert ",".join(selected) in compared[0]
        app.notebook.select(app.site_tab)
        ui_root.update()
        settings_file = tmp_path / "scope.json"
        monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **kw: str(settings_file))
        clipboard = []
        monkeypatch.setattr(ui_root, "clipboard_clear", clipboard.clear)
        monkeypatch.setattr(ui_root, "clipboard_append", clipboard.append)
        app.save_settings()
        saved = json.loads(settings_file.read_text(encoding="utf-8"))["settings"]
        assert saved["site_catalog"] == panel.result["path"]
        assert saved["site_selection_mode"] == "combination"
        assert saved["site_image_policy"] == "nearest"
        assert json.loads(saved["site_combinations"]) == [selected]
        assert saved["selected_site_ids"].split(",") == selected
        app.copy_cli()
        assert "--site-selection-mode combination" in clipboard[0]
        assert "--site-image-policy nearest" in clipboard[0]
        assert f"--site-ids {' '.join(selected)}" in clipboard[0]
        assert panel.scope_pending and not app.values["site_catalog"].get()
        assert app.notebook.select() == str(app.site_tab)
        monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kw: str(settings_file))
        app.load_settings()
        assert app.collect_config()["options"]["site_combinations"] == [selected]
        assert panel.image_policy.get() == "相对 A 最近像"
        assert app.collect_config()["options"]["site_image_policy"] == "nearest"
        assert panel.apply(full_pool=True, advance=False)
        assert app.collect_config()["options"]["site_image_policy"] == "catalog"
    finally:
        panel.close()


def test_zero_pose_reason_returns_to_image_selection(ui_root, tmp_path):
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS, output=str(tmp_path)))
    app.result = {"coverage_assessment": {"site_constraints": {"guidance": "检查所选位点最近像"}}}
    app._show_recovery_actions({"status": "no_valid_candidates"})
    assert app.recovery_text.get() == "检查所选位点最近像"
    app.notebook.select(app.enumeration_tab)
    app.recovery_button.invoke()
    assert app.notebook.select() == str(app.site_tab)


def test_loading_settings_restores_scope_even_if_settings_match_applied_scope(ui_root, tmp_path, monkeypatch):
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), output=str(tmp_path / "output"), off_symmetry=0))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, lambda: not panel.busy)
        saved_id, draft_id = [site["site_id"] for site in panel.rows[:2]]
        panel.toggle_site(saved_id)
        assert panel.apply(advance=False)
        settings_file = tmp_path / "settings.json"
        monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **kw: str(settings_file))
        app.save_settings()

        panel.toggle_site(draft_id)
        assert panel.scope_pending
        monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kw: str(settings_file))
        app.load_settings()
        app.notebook.select(app.enumeration_tab)
        ui_root.update()
        assert panel.selected_ids == {saved_id}
        assert app.collect_config()["options"]["selected_site_ids"] == (saved_id,)
    finally:
        panel.close()


def test_model_picker_reports_local_files_and_preserves_a_pending_site_scope(ui_root, tmp_path, monkeypatch):
    from adsorption_support.task_store import atomic_json

    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    weights = tmp_path / "surface.model"
    weights.touch()
    first = {"kind": "mace", "name": "Cu 主模型", "path": str(weights),
             "head": "oc20_usemppbe", "profile": "mace-mh1-oc20-pbe"}
    missing = {**first, "name": "缺解释器模型", "python": str(tmp_path / "absent" / "python")}
    backend = {"models": [first, missing]}
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS, poscar=str(source),
        output=str(tmp_path / "output"), off_symmetry=0, **fields(backend)))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, lambda: not panel.busy)
        site_id = panel.rows[0]["site_id"]
        panel.toggle_site(site_id)
        picker = app._entries["model_enabled"]
        menu = picker.nametowidget(picker.cget("menu"))
        ui_root.tk.call(menu.cget("postcommand"))
        assert "surface.model" in menu.entrycget(1, "label")
        assert "吸附界面" in menu.entrycget(1, "label")
        assert "专用解释器缺失" in menu.entrycget(2, "label")
        assert menu.entrycget(2, "state") == "disabled"
        menu.invoke(1)
        assert panel.scope_pending and panel.selected_ids == {site_id}
        assert "oc20_usemppbe" in app.generation_model.get()
        profile = tmp_path / "backend.json"
        atomic_json(profile, backend)
        monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kwargs: str(profile))
        app.browse_backend_config()
        assert panel.scope_pending and panel.selected_ids == {site_id}
        assert app.collect_config()["options"]["selected_site_ids"] == (site_id,)
        atomic_json(profile, {**backend, "site_backends": ["native"]})
        app.browse_backend_config()
        assert not panel.result and not app.values["site_catalog"].get()
    finally:
        panel.close()


def test_reusing_the_substrate_keeps_a_site_draft_until_starting_a_new_task(ui_root, tmp_path):
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), output=str(tmp_path / "output"), off_symmetry=0))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, lambda: not panel.busy)
        site_id = panel.rows[0]["site_id"]
        panel.toggle_site(site_id)
        surface_revision = app._surface_preview_revision
        app.reuse_task("molecule")
        assert app._surface_preview_revision == surface_revision
        assert panel.scope_pending and panel.selected_ids == {site_id}

        app.new_task(recommended=False)
        assert panel.result is None
        assert not panel.scope_pending and not panel.selected_ids
        assert not app.values["site_catalog"].get()
    finally:
        panel.close()


def test_stale_background_site_result_cannot_replace_new_substrate(ui_root, tmp_path, monkeypatch):
    import threading
    from adsorption_support import site_panel
    source = Path(__file__).parents[1] / "examples/POSCAR_Cu111"
    entered, release = threading.Event(), threading.Event()
    analyze = site_panel.analyze_request
    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return analyze(*args, **kwargs)
    monkeypatch.setattr(site_panel, "analyze_request", paused)
    app = gui.create_app(ui_root, lambda **kwargs: None, dict(gui.DEFAULTS,
        poscar=str(source), output=str(tmp_path / "output"), off_symmetry=0))
    app.analyze_substrate_sites()
    panel = app._site_panel
    try:
        wait(ui_root, entered.is_set)
        app.values["repeat"].set("2,1,1")
        release.set()
        wait(ui_root, lambda: not panel.busy)
        assert panel.result is None
        assert "忽略旧结果" in panel.status.get()
    finally:
        release.set()
        panel.close()
