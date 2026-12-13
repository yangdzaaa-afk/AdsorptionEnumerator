"""One real, offline desktop workflow with VTK kept in its separate process.

Run this native integration module separately from in-process VTK tests.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import threading
import time

import numpy as np
from pymatgen.core import Structure
import pytest

from adsorption_support import gui
from adsorption_support.result_selection import load_run
from adsorption_support.tk_lifecycle import MainThreadGC


def wait_for(root, predicate, *, timeout=30):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        root.update()
        time.sleep(0.01)
    assert predicate(), "Desktop operation did not finish before timeout"
    root.update_idletasks()


def test_desktop_entry_maps_the_completed_window_and_closes(tmp_path, monkeypatch):
    original = gui.create_app
    mapped = []
    errors = []

    def create(root, callback, defaults=None, **kwargs):
        root.update_idletasks()
        assert not root.winfo_ismapped()
        root.report_callback_exception = lambda *args: errors.append(str(args[1]))
        app = original(root, callback, defaults, **kwargs)
        root.update_idletasks()
        assert not root.winfo_ismapped()

        def finish():
            try:
                mapped.append(bool(root.winfo_ismapped()))
            finally:
                app.close()

        root.after(100, finish)
        return app

    monkeypatch.setattr(gui, "create_app", create)
    try:
        gui.run_gui(lambda **_kwargs: None,
                    dict(gui.DEFAULTS, poscar="", adsorbate="", output=str(tmp_path)))
    except gui.tk.TclError as error:
        pytest.skip(f"Tk display unavailable: {error}")
    assert mapped == [True]
    assert not errors


def test_offline_generate_pick_five_export_move_and_reopen(tmp_path, monkeypatch):
    pytest.importorskip("vtkmodules")
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_real_desktop", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    surface = tmp_path / "中文 带空格" / "表面结构"
    surface.parent.mkdir()
    shutil.copy2(script.parent / "adsorption_support/examples/POSCAR_Cu111", surface)
    defaults = dict(gui.DEFAULTS, poscar=str(surface), adsorbate="name:CO2",
                    output=str(tmp_path / "结果"), offline=True, make_plot=False,
                    conformers=1, budget_per_stratum=2, off_symmetry=0,
                    max_candidates=100, max_denticity=1, distance_scales=(1.,))
    errors = []
    with MainThreadGC() as guard:
        try:
            root = gui.tk.Tk()
        except gui.tk.TclError as error:
            pytest.skip(f"Tk display unavailable: {error}")
        guard.attach(root)
        app = None
        try:
            root.geometry("1040x820+40+40")
            root.report_callback_exception = lambda *args: errors.append(str(args))
            app = gui.create_app(root, program.generate, defaults, resolver_callback=program.resolve)
            root.update()
            wait_for(root, lambda: str(app.start_button.cget("state")) == "normal")
            app.start()
            wait_for(root, lambda: not app.running)
            assert len(app._result_rows) >= 5
            wait_for(root, lambda: app.embedded_preview._image is not None)
            assert not errors
            assert app.embedded_preview.display["all_substrate"].get()
            assert app.embedded_preview.display["show_cell"].get()
            assert not app.embedded_preview.display["show_labels"].get()
            coverage_panel = app.show_search_coverage()
            report_text = next(widget for widget in coverage_panel.winfo_children() if isinstance(widget, gui.tk.Text))
            assert "原始起点" in report_text.get("1.0", "end")
            app.hide_result_analysis()
            for index in range(5):
                app._browser_key("space")
                if index < 4:
                    app._browser_key("Down")
            app.note_text.set("跨筛选保留的人工备注")
            last = app._result_rows[app._current_index]["file"]
            checked = set(app._checked_files)
            assert len(checked) == 5
            app.element_filter.set("Ag")
            app._filter_changed()
            assert not app._visible_rows()
            assert app._checked_files == checked
            app.clear_filters()
            app._show_page(0, preferred_index=next(i for i, row in enumerate(app._result_rows) if row["file"] == last))
            monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **_kwargs: str(tmp_path))
            app.export_layout.set("独立目录 / POSCAR")
            app.export_checked()
            wait_for(root, lambda: not app._selection_busy)
            selections = list(tmp_path.glob("*/selection.json"))
            assert len(selections) == 1
            manifest = json.loads(selections[0].read_text(encoding="utf-8"))
            exported = list(selections[0].parent.glob("*/POSCAR"))
            assert len(exported) == 5
            original_hashes = {hashlib.sha256((Path(app.result["output"]) / Path(name).name).read_bytes()).hexdigest()
                               for name in checked}
            assert {item["source_sha256"] for item in manifest["candidates"]} == original_hashes
            for item in manifest["candidates"]:
                saved = selections[0].parent / item["file"]
                assert hashlib.sha256(saved.read_bytes()).hexdigest() == item["sha256"]
                source = Structure.from_file(Path(app.result["output"]) / item["source_file"])
                delivered = Structure.from_file(saved)
                np.testing.assert_allclose(delivered.distance_matrix, source.distance_matrix, atol=1e-10)
            assert manifest["count"] == 5
            app._save_browser_state()
            original = Path(app.result["output"])
            app.close()
            wait_for(root, lambda: app._destroyed)
            app = None
            root = None

            moved = tmp_path / "移动后的结果"
            shutil.move(original, moved)
            root = gui.tk.Tk()
            root.withdraw()
            guard.attach(root)
            root.report_callback_exception = lambda *args: errors.append(str(args))
            app = gui.create_app(root, program.generate, dict(gui.DEFAULTS, poscar=str(surface)))
            app._run_selection_task("open", lambda: load_run(moved))
            wait_for(root, lambda: not app._selection_busy)
            assert app._checked_files == checked
            assert app._result_rows[app._current_index]["file"] == last
            assert app._notes[last] == "跨筛选保留的人工备注"
            assert app.values["adsorbate"].get() == "name:CO2"
            assert not errors
        finally:
            if app is not None and not app._destroyed:
                app.close()
                wait_for(root, lambda: app._destroyed)
            app = None
            root = None


def test_real_co_review_preserves_low_coordination_warning_after_manual_export(tmp_path, monkeypatch):
    pytest.importorskip("vtkmodules")
    from ase.build import fcc111
    from adsorption_support.tests.test_pose_domain import REVERSE_CO, generate_top

    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_co_desktop", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    # A low-coordination top site, and deliberately O before C in the input.
    surface = tmp_path / "POSCAR"
    slab = fcc111("Cu", (3, 3, 3), a=3.61, vacuum=8)
    del slab[[19, 21, 23]]
    result = generate_top(program, tmp_path, slab, 21)
    defaults = dict(gui.DEFAULTS, poscar=str(surface), adsorbate=REVERSE_CO, output=str(tmp_path), offline=True)
    errors = []
    with MainThreadGC() as guard:
        try:
            root = gui.tk.Tk()
        except gui.tk.TclError as error:
            pytest.skip(f"Tk display unavailable: {error}")
        guard.attach(root)
        root.geometry("820x690+0+0")
        root.report_callback_exception = lambda *args: errors.append(str(args))
        monkeypatch.setattr(gui.messagebox, "showerror", lambda *args, **kwargs: errors.append(str(args)))
        app = gui.create_app(root, program.generate, defaults, resolver_callback=program.resolve)

        def task(path, callback):
            monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(path))
            callback()
            wait_for(root, lambda: not app._selection_busy)
            assert not errors

        try:
            root.update()
            task(result["output"], app.open_existing)
            assert "1→2" in app.tree.heading("axis", "text")
            index = next(i for i, row in enumerate(app._result_rows) if json.loads(row["approach_direction"])[2] > .99)
            app._show_page(0, preferred_index=index)
            original = Path(result["output"]) / app._result_rows[index]["file"]
            before = original.read_bytes()
            assert [site.species_string for site in Structure.from_file(original)[-2:]] == ["O", "C"]
            task(tmp_path, app.pose_button.invoke)
            pose = app._run_metadata["pose_comparison"]
            assert pose["environment"]["support_count"] == 12 and pose["coordination_review"]["mean"] == 6
            assert pose["suggestion"] == "original" and "超出参考范围" in app.progress_text.get()
            assert {row["pose_variant"] for row in app._result_rows} == {"original", "translation", "rotation", "joint"}
            assert not app._checked_files
            turn = next(i for i, row in enumerate(app._result_rows) if row["pose_variant"] == "rotation")
            app._show_page(0, preferred_index=turn)
            left, right = app._reference_previews

            def idle():
                return all(not p._request_pending and p._resize_job is None and p._quality_job is None
                           for p in (left, right))

            wait_for(root, lambda: right._candidate.get("pose_variant") == "rotation" and idle()
                     and left._image is not None and right._image is not None)
            assert left._cameras[left._camera_key] == right._cameras[right._camera_key]
            assert "15.000000" in app.pose_differences.get() and "C–Cu #21" in app.pose_differences.get()
            assert "C→O" in app.tree.heading("axis", "text")
            raw = float(app._result_rows[turn]["axis_tilt_degrees"])
            assert raw > 160.
            tilt = f"{180. - raw:.6f}"
            assert app.tree.set(str(turn), "axis") == tilt and tilt + "°" in app.pose_differences.get()
            for pane, view in ((right, "top"), (left, "side"), (right, "isometric")):
                path, key, candidate = pane._path, pane._camera_key, pane._candidate
                pane.set_selection([{"kind": "surface_region", "indices": [21]}])
                wait_for(root, idle)
                assert pane._last_frame_info["selection_count"] == 1
                old = pane.get_state()["cameras"][key]
                pane.choose_view(view)
                wait_for(root, idle)
                camera = pane.get_state()["cameras"][key]
                assert old != camera == left._cameras[left._camera_key] == right._cameras[right._camera_key]
                pane.clear()
                wait_for(root, idle)
                assert not pane._selection and pane._image is None
                pane.load(path, Path(path).parent / "metadata.json", key, candidate)
                wait_for(root, lambda: idle() and pane._image is not None)
                assert pane._last_frame_info["selection_count"] == 0
                assert camera == left._cameras[left._camera_key] == right._cameras[right._camera_key]
            app.sort_results("axis")
            angles = [float(app.tree.set(i, "axis")) for i in app.tree.get_children()]
            assert angles == sorted(angles) and angles[0] < angles[-1]
            app._browser_key("space")
            app.note_text.set("人工选择仅转动")
            task(tmp_path, app.export_selected_button.invoke)
            manifest, = tmp_path.glob("*/selection.json")
            item, = json.loads(manifest.read_text(encoding="utf-8"))["candidates"]
            assert item["pose_variant"] == "rotation" and item["pose_suggested"] is False
            task(manifest.parent, app.open_existing)
            assert not app._checked_files and app.note_text.get() == "人工选择仅转动"
            assert "C2→O1" in app.result_selection_status.get() and tilt + "°" in app.result_selection_status.get()
            assert float(app._result_rows[0]["axis_tilt_degrees"]) == raw
            assert "超出参考范围" in app.progress_text.get() and "已导出 1 份" in app.progress_text.get()
            assert original.read_bytes() == before
        finally:
            app.close()
            wait_for(root, lambda: app._destroyed)


def test_close_stops_real_queue_and_restores_completed_and_waiting_items(tmp_path):
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_queue_restore", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    surface = script.parent / "adsorption_support/examples/POSCAR_Cu111"
    defaults = dict(gui.DEFAULTS, poscar=str(surface), adsorbate="name:CO2", output=str(tmp_path / "runs"),
                    conformers=1, budget_per_stratum=3, off_symmetry=0, max_candidates=25,
                    max_denticity=1, distance_scales=(1.,), make_plot=False)
    second_has_candidate = threading.Event()
    errors, seen = [], []

    def generate(**request):
        seen.append(request["adsorbate"])
        if request["adsorbate"] == "name:O2":
            def progress(done, total, stats):
                if total is not None and 0 < done < total and stats.get("accepted") and not second_has_candidate.is_set():
                    second_has_candidate.set()
                    assert request["cancel_event"].wait(10), "Close did not stop the running queue item"

            request["progress"] = progress
        return program.generate(**request)

    with MainThreadGC() as guard:
        try:
            root = gui.tk.Tk()
        except gui.tk.TclError as error:
            pytest.skip(f"Tk display unavailable: {error}")
        root.withdraw()
        guard.attach(root)
        root.report_callback_exception = lambda _kind, error, _tb: errors.append(str(error))
        app = gui.create_app(root, generate, defaults)
        try:
            panel = app.open_queue()
            panel.molecules.insert("end", "\nname:O2\nname:N2")
            assert panel.prepare()
            panel.start()
            wait_for(root, lambda: second_has_candidate.is_set() and panel.items.get("1", {}).get("status") == "completed")
            panel.tree.selection_set("1")
            app.close()
            wait_for(root, lambda: app._destroyed)
            assert panel.result["status"] == "cancelled"
            record_path = panel.result["queue_record"]
            assert app.task_store.load()["desktop"]["queue_record"] == record_path
            assert seen == ["name:CO2", "name:O2"]
        finally:
            if not app._destroyed:
                app.close()
                wait_for(root, lambda: app._destroyed)
        app = None

        root = gui.tk.Tk()
        root.withdraw()
        guard.attach(root)
        root.report_callback_exception = lambda _kind, error, _tb: errors.append(str(error))
        app = gui.create_app(root, generate)
        try:
            wait_for(root, lambda: getattr(app, "_queue_panel", None) is not None)
            restored = app.open_queue()
            assert [restored.items[str(i)]["status"] for i in range(1, 4)] == ["completed", "cancelled", "not_started"]
            assert restored.tree.selection() == ("1",)
            assert restored.result["queue_record"] == record_path
            restored.open_selected()
            wait_for(root, lambda: not app._selection_busy)
            assert app.result["output"] == restored.items["1"]["output"]
            assert app.result["files"] and not app.result["missing_files"]
            assert app.open_queue() is restored
            restored.tree.selection_set("2")
            restored.open_selected()
            wait_for(root, lambda: not app._selection_busy)
            assert app.result["output"] == restored.items["2"]["output"] and app.result["stats"]["status"] == "cancelled"
            assert app.result["files"] and not app.result["missing_files"]
            assert seen == ["name:CO2", "name:O2"] and not errors, errors
        finally:
            if not app._destroyed:
                app.close()
                wait_for(root, lambda: app._destroyed)
            app = None
            root = None


def test_closing_a_single_task_restores_its_partial_run_in_the_queue(tmp_path):
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_single_task_restore", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    defaults = dict(gui.DEFAULTS, poscar=str(script.parent / "adsorption_support/examples/POSCAR_Cu111"),
                    adsorbate="smiles:[OH]", molecular_multiplicity=2, output=str(tmp_path / "runs"),
                    conformers=1, budget_per_stratum=6, off_symmetry=0, max_candidates=48,
                    max_denticity=1, distance_scales=(1.,), make_plot=False)
    first_candidate = threading.Event()
    errors = []

    def generate(**request):
        report_progress = request["progress"]

        def progress(done, total, stats):
            report_progress(done, total, stats)
            if total and 0 < done < total and stats.get("accepted") and not first_candidate.is_set():
                first_candidate.set()
                assert request["cancel_event"].wait(10), "Closing must stop the active generation task"

        return program.generate(**{**request, "progress": progress})

    def launch(guard, settings=None):
        try:
            root = gui.tk.Tk()
        except gui.tk.TclError as error:
            pytest.skip(f"Tk display unavailable: {error}")
        root.withdraw()
        guard.attach(root)
        root.report_callback_exception = lambda _kind, error, _tb: errors.append(str(error))
        return root, gui.create_app(root, generate, settings)

    with MainThreadGC() as guard:
        root, app = launch(guard, defaults)
        try:
            wait_for(root, lambda: str(app.start_button.cget("state")) == "normal")
            app.start()
            wait_for(root, first_candidate.is_set)
            panel = app.open_queue()
            assert panel.items["single"]["status"] == "running"
            panel.tree.selection_set("single")
        finally:
            app.close()
            wait_for(root, lambda: app._destroyed)
        output = app.result["output"]
        assert app.result["files"] and app.result["stats"]["status"] == "cancelled"
        assert app._preview_after_id is None
        record = app.task_store.load()["desktop"]["single_task"]
        assert record["output"] == output and record["status"] == "cancelled"
        root = app = None

        root, app = launch(guard)
        try:
            wait_for(root, lambda: app.result and not app._selection_busy)
            panel = app.open_queue()
            assert panel.items["single"] == record and panel.tree.selection() == ("single",)
            assert panel.tree.cget("displaycolumns")[:2] == ("number", "status")
            assert panel.tree.set("single", "number") == "单项"
            assert "disabled" not in panel.open_button.state()
            panel.open_button.invoke()
            wait_for(root, lambda: not app._selection_busy)
            assert app.result["output"] == output and app.result["files"]
            assert app._run_metadata["identity"]["spin_multiplicity"] == 2
            assert not errors, errors
        finally:
            app.close()
            wait_for(root, lambda: app._destroyed)


def test_real_site_workspace_reuses_viewport_and_generates_exact_clicked_site(tmp_path):
    pytest.importorskip("vtkmodules")
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_site_desktop", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    defaults = dict(gui.DEFAULTS, poscar=str(script.parent / "adsorption_support/examples/POSCAR_Cu111"),
        adsorbate="name:CO2", output=str(tmp_path / "output"), conformers=1,
        max_candidates=20, budget_per_stratum=2, max_denticity=1, off_symmetry=0,
        make_plot=False, binding_kinds=("single",), distance_scales=(1.,))
    errors = []
    with MainThreadGC() as guard:
        try:
            root = gui.tk.Tk()
        except gui.tk.TclError as error:
            pytest.skip(f"Tk display unavailable: {error}")
        guard.attach(root)
        app = None
        try:
            root.geometry("1140x850+40+40")
            root.report_callback_exception = lambda *args: errors.append(str(args[1]))
            app = gui.create_app(root, program.generate, defaults, resolver_callback=program.resolve)
            wait_for(root, lambda: getattr(app, "_site_panel", None) is not None)
            panel = app._site_panel
            wait_for(root, lambda: panel.result is not None and not panel.busy)
            app.notebook.select(panel.window)
            panel.mount_preview()
            wait_for(root, lambda: app.input_preview._image is not None and
                app.input_preview._last_frame_info.get("site_selected_count") == 0)
            assert not panel.selected_ids
            assert "完整位点池" in app.next_substrate_button.cget("text")
            app.next_substrate_button.invoke()
            assert app.notebook.select() == str(app.basic_tab)
            assert app.values["site_catalog"].get() == panel.result["path"]
            assert app.values["selected_site_ids"].get() == ""
            app.notebook.select(panel.window)
            view = app.input_preview
            view._image.write(str(tmp_path / "site-preview.png"), format="png")
            top = next(s for s in panel.rows if s["site_type"] == "ontop")
            atom_index = top["surface_atoms"][0]["index"]
            view.choose_view("top")
            wait_for(root, lambda: not view._request_pending)
            def project_top():
                view._projected_sites = None
                view._send("site_projection")
                wait_for(root, lambda: view._projected_sites is not None)
                _, nx, ny = next(point for point in view._projected_sites if point[0] == top["site_id"])
                left, origin_y = view._image_position
                return round(left + nx * view._image.width()), round(origin_y + ny * view._image.height())

            def click_top(x, y):
                view.canvas.event_generate("<ButtonPress-1>", x=x, y=y, when="now")
                view.canvas.event_generate("<ButtonRelease-1>", x=x, y=y, when="now")

            app.region_toggle.invoke()
            x, y = project_top()
            click_top(x, y)
            wait_for(root, lambda: not view._request_pending)
            assert app.values["surface_region_indices"].get() == str(atom_index + 1)
            assert not panel.selected_ids
            # The queued region click must not become a manual endpoint.
            click_top(x, y)
            panel.manual_mode.set(True)
            wait_for(root, lambda: not view._request_pending)
            assert not panel.manual_atoms
            assert not app.region_options_open.get()
            assert app.values["surface_region_indices"].get() == str(atom_index + 1)
            assert not app.region_options.winfo_manager()
            click_top(*project_top())
            wait_for(root, lambda: not view._request_pending)
            endpoint = [{"index": atom_index, "image": [0, 0, 0]}]
            assert panel.manual_atoms == endpoint
            assert not panel.selected_ids

            panel.box_mode.set(True)
            assert not panel.manual_mode.get()
            assert "框选位点" in view.info_text.get()
            x, y = project_top()
            view.canvas.event_generate("<ButtonPress-1>", x=x - 5, y=y - 5)
            view.canvas.event_generate("<B1-Motion>", x=x + 5, y=y + 5)
            assert view.canvas.find_withtag("site_box")
            view.canvas.event_generate("<ButtonRelease-1>", x=x + 5, y=y + 5)
            wait_for(root, lambda: not view._request_pending)
            assert panel.selected_ids == {top["site_id"]}
            assert not view.canvas.find_withtag("site_box")
            before = view._cameras[view._camera_key]
            view.canvas.event_generate("<ButtonPress-3>", x=x, y=y)
            view.canvas.event_generate("<B3-Motion>", x=x + 20, y=y + 20)
            view.canvas.event_generate("<ButtonRelease-3>", x=x + 20, y=y + 20)
            wait_for(root, lambda: not view._request_pending)
            assert view._cameras[view._camera_key]["focal_point"] != before["focal_point"]
            assert panel.selected_ids == {top["site_id"]}
            assert panel.manual_atoms == endpoint
            assert app.values["surface_region_indices"].get() == str(atom_index + 1)

            panel.box_mode.set(False)
            panel.clear_selection()
            app.clear_input_pick("surface")
            click_top(*project_top())
            wait_for(root, lambda: bool(panel.selected_ids))
            assert panel.selected_ids == {top["site_id"]}
            assert "选中的 1 个位点" in app.next_substrate_button.cget("text")
            app.next_substrate_button.invoke()
            assert app.notebook.select() == str(app.basic_tab)
            assert app.collect_config()["options"]["selected_site_ids"] == (top["site_id"],)
            wait_for(root, lambda: str(app.start_button.cget("state")) == "normal")
            app.start()
            wait_for(root, lambda: not app.running)
            assert app.result, app.status.get()
            meta = json.loads(Path(app.result["metadata"]).read_text(encoding="utf-8"))
            assert meta["site_backends"]["catalog_reused"]
            assert len(meta["sites"]) == 1 and meta["sites"][0]["site_id"] == top["site_id"]
            assert not errors
        finally:
            if app is not None and not app._destroyed:
                app.close()
                wait_for(root, lambda: app._destroyed)
            app = root = None


def test_relaunch_restores_manual_site_draft_equivalence_group_and_camera(tmp_path, monkeypatch):
    pytest.importorskip("vtkmodules")
    from pymatgen.io.vasp.inputs import Poscar
    from adsorption_support import task_store

    monkeypatch.setattr(task_store, "default_store_path", lambda: tmp_path / "task-history.json")
    surface = tmp_path / "POSCAR"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "examples/POSCAR_Cu111", surface)
    defaults = dict(gui.DEFAULTS, poscar=str(surface), adsorbate="", off_symmetry=0)
    errors = []

    def create(guard, settings=None):
        try:
            root = gui.tk.Tk()
        except gui.tk.TclError as error:
            pytest.skip(f"Tk display unavailable: {error}")
        guard.attach(root)
        root.report_callback_exception = lambda _kind, error, _tb: errors.append(str(error))
        return root, gui.create_app(root, lambda **_kwargs: None, settings, resolver_callback=lambda **_kwargs: None)

    def camera(view):
        state = view.get_state()
        return state["cameras"].get(state["camera_key"])

    with MainThreadGC() as guard:
        root, app = create(guard, defaults)
        try:
            panel, view = app._site_panel, app.input_preview
            wait_for(root, lambda: panel.result and view._last_frame_info.get("site_count"))
            panel.collect_atom({"poscar_index": 9, "image": [0, 0, 0]})
            panel.manual_offset.set("0.12,0,0.2")
            panel.add_manual()
            wait_for(root, lambda: not panel.busy and any(site["sources"] == ["manual"] for site in panel.rows))
            manual = next(site["site_id"] for site in panel.rows if site["sources"] == ["manual"])
            catalog = panel.result["path"]
            panel.toggle_site(manual)
            panel.view_mode.set("当前等价组")
            panel.sync_sites()
            wait_for(root, lambda: view._last_frame_info.get("site_visible_count") == 1
                     and view._last_frame_info.get("site_selected_count") == 1 and camera(view) and not view._request_pending)
            initial = camera(view)
            view.choose_view("side")
            wait_for(root, lambda: camera(view) != initial and not view._request_pending)
            saved_camera = camera(view)
            assert panel.scope_pending
            panel.manual_mode.set(True)
            panel.collect_atom({"poscar_index": 10, "image": [1, 0, 0]})
            panel.manual_offset.set("0,0,0.16")
            panel.manual_normal.set("0,0,1")
        finally:
            app.close()
            wait_for(root, lambda: app._destroyed)
        root = app = None

        root, app = create(guard)
        try:
            root.update_idletasks()
            assert app._site_panel.result is None
        finally:
            app.close()
            wait_for(root, lambda: app._destroyed)
        root = app = None

        root, app = create(guard)
        try:
            panel, view = app._site_panel, app.input_preview
            wait_for(root, lambda: panel.result and view._last_frame_info.get("site_count")
                     and view._path == str(Path(panel.result["preview"][0]).resolve()) and not view._request_pending)
            recovered = {"catalog": panel.result["path"] == catalog,
                         "draft": panel.scope_pending and panel.selected_ids == {manual},
                         "active": panel.active_site == manual and panel.tree.selection() == (manual,),
                         "group": panel.view_mode.get() == "当前等价组" and view._last_frame_info["site_visible_count"] == 1,
                         "camera": camera(view) == saved_camera}
            assert all(recovered.values()), (recovered, saved_camera, camera(view))
            assert panel.manual_atoms == [{"index": 8, "image": [0, 0, 0]}, {"index": 9, "image": [1, 0, 0]}]
            assert panel.manual_offset.get() == "0,0,0.16"
            assert panel.manual_normal.get() == "0,0,1"
            assert panel.manual_mode.get()
            assert "原子 #10 · 镜像 (1, 0, 0)" in panel.manual_text.get()
            view._image.write(str(tmp_path / "restored-manual-site.png"), format="png")
            app.notebook.select(app.enumeration_tab)
            wait_for(root, lambda: not panel.scope_pending)
            assert app.values["site_catalog"].get() == catalog
            assert app.values["selected_site_ids"].get() == manual
            assert not errors, errors
        finally:
            app.close()
            wait_for(root, lambda: app._destroyed)
        root = app = None

        slab = Poscar.from_file(surface).structure
        slab.translate_sites([9], [0.02, 0, 0], frac_coords=True, to_unit_cell=True)
        Poscar(slab).write_file(surface)
        root, app = create(guard)
        try:
            panel = app._site_panel
            wait_for(root, lambda: panel.result and not panel.busy)
            assert panel.result["path"] != catalog
            assert not panel.manual_atoms and not panel.manual_mode.get()
            assert not panel.selected_ids and not app.values["site_catalog"].get()
            assert "原位点库无法恢复" in app.status.get()
            assert not errors, errors
        finally:
            app.close()
            wait_for(root, lambda: app._destroyed)



def test_preflight_gate_and_persistent_input_selection_with_real_worker(tmp_path):
    pytest.importorskip("vtkmodules")
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.vasp.inputs import Poscar

    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_real_input_ui", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    example = script.parent / "adsorption_support/examples/POSCAR_Cu111"
    bulk = tmp_path / "无真空 体相"
    Poscar(Structure(Lattice.cubic(3.6), ["Cu"] * 4,
                    [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])).write_file(bulk)
    calls, errors = [], []
    defaults = dict(gui.DEFAULTS, poscar=str(example), adsorbate="name:CO2", offline=True,
                    repeat=(2, 2, 1), output=str(tmp_path / "unused-output"))
    with MainThreadGC() as guard:
        try:
            root = gui.tk.Tk()
        except gui.tk.TclError as error:
            pytest.skip(f"Tk display unavailable: {error}")
        guard.attach(root)
        app = None
        try:
            root.geometry("1040x820+40+40")
            root.report_callback_exception = lambda *args: errors.append(str(args))
            app = gui.create_app(root, lambda **kwargs: calls.append(kwargs), defaults,
                                 resolver_callback=program.resolve)
            wait_for(root, lambda: str(app.start_button.cget("state")) == "normal")
            app.preview_surface_input()
            wait_for(root, lambda: app._input_preview_kind == "surface" and app.input_preview._image is not None)
            app.region_options_open.set(True)
            app.input_preview.display["all_substrate"].set(True)
            app.input_preview._display_changed()
            app.values["surface_region_indices"].set("1,3")
            wait_for(root, lambda: app.input_preview._last_frame_info.get("selection_visible_count") == 8)
            assert app.input_preview._last_frame_info["selection_actor_count"] == 1
            app._input_atom_picked({"poscar_index": 1})
            wait_for(root, lambda: app.input_preview._last_frame_info.get("selection_count") == 4)
            app.undo_input_pick()
            wait_for(root, lambda: app.input_preview._last_frame_info.get("selection_count") == 8)
            app.values["surface_side"].set(gui.SURFACE_SIDES["bottom"])
            wait_for(root, lambda: app._input_preview_kind == "surface"
                     and app.input_preview._last_frame_info.get("selection_count") == 8)
            assert app.values["surface_region_indices"].get() == "1,3"

            app.notebook.select(app.basic_tab)
            app.preview_molecule_input()
            wait_for(root, lambda: app._input_preview_kind == "molecule" and app.molecule_preview._image is not None)
            app.values["anchors"].set("1,3")
            app.values["required_anchor_indices"].set("1,3")
            app.anchor_pick_mode.set("必须同时结合")
            wait_for(root, lambda: app.molecule_preview._last_frame_info.get("selection_count") == 2)
            assert app.molecule_preview._selection == [{"kind": "required_anchor", "indices": [1, 3]}]
            app.molecule_preview.on_atom({"poscar_index": 2})
            assert app.values["required_anchor_indices"].get() == "1,3"
            assert "2 个锚点" in app.molecule_status.get()

            app.values["poscar"].set(str(bulk))
            app.preview_molecule_input()
            wait_for(root, lambda: app._surface_generation_state()[0] == "error")
            assert app.molecule_preview._image is not None
            assert str(app.start_button.cget("state")) == "disabled"
            assert "真空" in app.surface_check_text.get()
            app.start()
            assert not calls
            assert app.molecule_preview._image is not None
            app.values["geometry_mode"].set(gui.GEOMETRY_MODES["manual"])
            wait_for(root, lambda: str(app.start_button.cget("state")) == "normal")
            assert app._surface_validation["diagnostic"]["user_override"]
            assert not errors
        finally:
            if app is not None and not app._destroyed:
                app.close()
                wait_for(root, lambda: app._destroyed)
            app = None
            root = None
