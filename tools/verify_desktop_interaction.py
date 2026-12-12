"""Run a fixed, offline desktop task and record its native window and timings."""

from __future__ import annotations

import argparse
import ctypes as ct
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
import plistlib
import shutil
import sys
import tempfile
import threading
from time import perf_counter, sleep
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def native_window_capture(root):
    """Return a capture callback for the task-owned window only."""
    from PIL import ImageGrab

    if sys.platform == "win32":
        parent = ct.windll.user32.GetAncestor
        parent.argtypes, parent.restype = (ct.c_void_p, ct.c_uint), ct.c_void_p
        window_id = parent(root.winfo_id(), 2)
        return lambda: ImageGrab.grab(window=window_id)
    if sys.platform == "darwin":
        import os

        frameworks = Path("/System/Library/Frameworks")
        cg = ct.CDLL(str(frameworks / "CoreGraphics.framework/CoreGraphics"))
        cf = ct.CDLL(str(frameworks / "CoreFoundation.framework/CoreFoundation"))
        cg.CGWindowListCopyWindowInfo.argtypes = (ct.c_uint32, ct.c_uint32)
        cg.CGWindowListCopyWindowInfo.restype = ct.c_void_p
        cf.CFPropertyListCreateData.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_long, ct.c_ulong, ct.c_void_p)
        cf.CFPropertyListCreateData.restype = ct.c_void_p
        cf.CFDataGetLength.argtypes, cf.CFDataGetLength.restype = (ct.c_void_p,), ct.c_long
        cf.CFDataGetBytePtr.argtypes, cf.CFDataGetBytePtr.restype = (ct.c_void_p,), ct.c_void_p
        cf.CFRelease.argtypes, cf.CFRelease.restype = (ct.c_void_p,), None
        windows = cg.CGWindowListCopyWindowInfo(16, 0)
        encoded = cf.CFPropertyListCreateData(None, windows, 200, 0, None)
        try:
            info = plistlib.loads(ct.string_at(cf.CFDataGetBytePtr(encoded), cf.CFDataGetLength(encoded)))
        finally:
            cf.CFRelease(encoded)
            cf.CFRelease(windows)
        owned = [window for window in info if window.get("kCGWindowOwnerPID") == os.getpid()
                 and window.get("kCGWindowLayer") == 0 and window.get("kCGWindowBounds", {}).get("Width", 0) > 500]
        if not owned:
            raise RuntimeError("The task-owned macOS window is not on screen")
        window = max(owned, key=lambda item: (bool(item.get("kCGWindowIsOnscreen")), item.get("kCGWindowAlpha", 0),
                     item["kCGWindowBounds"]["Width"] * item["kCGWindowBounds"]["Height"]))
        window_id = window["kCGWindowNumber"]
        return lambda: ImageGrab.grab(window=window_id)
    raise RuntimeError("Native capture in this command requires macOS or Windows")


def wait_for(root, condition, timeout=25):
    deadline = perf_counter() + timeout
    while perf_counter() < deadline:
        root.update()
        if condition():
            root.update_idletasks()
            return
        sleep(0.01)
    raise RuntimeError("Timed out waiting for the desktop task")


def pickable_sites(view):
    from math import hypot

    width, height = view._image.width(), view._image.height()
    left, top = view._image_position
    projected = [(key, x * width, y * height) for key, x, y in view._projected_sites]
    return [(key, round(x + left), round(y + top)) for key, x, y in projected
            if 12 < x < width - 12 and 12 < y < height - 12 and all(
                hypot(x - px, y - py) > 12 for other, px, py in projected if key != other)]


class WindowRecording:
    def __init__(self, capture):
        self.capture = capture
        self.stop_event = threading.Event()
        self.frames = []
        self.worker = threading.Thread(target=self.record, daemon=True)

    def record(self):
        while not self.stop_event.is_set():
            try:
                image = self.capture().convert("RGB")
            except (RuntimeError, OSError):
                break
            if any(high - low > 30 for low, high in image.getextrema()):
                image.thumbnail((880, 700))
                self.frames.append((perf_counter(), image))
            self.stop_event.wait(.16)

    def save(self, path):
        self.stop_event.set()
        self.worker.join(timeout=3)
        if len(self.frames) < 4:
            raise RuntimeError("Native window recording did not produce enough frames")
        times, images = zip(*self.frames)
        durations = [max(50, round((end - start) * 1000)) for start, end in zip(times, times[1:])] + [750]
        images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0)


def run(evidence, work, *, record=False, large_text=False):
    from tkinter import font

    from adsorption_support import gui, task_store
    from adsorption_support.drawing_chemistry import drawing_from_source, inspect_drawing
    from adsorption_support.tk_lifecycle import MainThreadGC

    spec = importlib.util.spec_from_file_location("adsorption_desktop_acceptance", ROOT / "adsorption-C.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    task_store.default_store_path = lambda: work / "desktop-task-history.json"
    surface = ROOT / "adsorption_support/examples/POSCAR_Cu111"
    evidence.mkdir(parents=True, exist_ok=True)
    timing = {}
    viewport_sizes = {}
    frames = []
    errors = []
    choices = dict(gui.DEFAULTS, poscar="", adsorbate="", output=str(work / "outputs"),
                   conformers=1, budget_per_stratum=4, off_symmetry=0, max_candidates=60,
                   max_denticity=1, free_orientations=1, distance_scales=(1.,), make_plot=False)
    with MainThreadGC() as guard:
        root = gui.tk.Tk()
        guard.attach(root)
        default_font = font.nametofont("TkDefaultFont", root)
        baseline_font_linespace = default_font.metrics("linespace")
        if large_text:
            for name in font.names(root):
                named_font = font.nametofont(name, root)
                named_font.configure(size=round(named_font.cget("size") * 1.3))
        display = {"tk_scaling": float(root.tk.call("tk", "scaling")),
                   "baseline_font_linespace_px": baseline_font_linespace,
                   "font_linespace_px": default_font.metrics("linespace")}
        root.report_callback_exception = lambda _kind, error, _tb: errors.append(str(error))
        app = gui.create_app(root, program.generate, choices, resolver_callback=program.resolve)
        root.geometry("+12+12" if sys.platform == "win32" else "+35+45")
        root.lift()
        root.update()
        window_sizes = {"initial": [root.winfo_width(), root.winfo_height()]}
        width, height = window_sizes["initial"]
        compact_size = f"{min(820, width)}x{min(690, height)}"
        capture_lock = threading.Lock()
        capture_native = native_window_capture(root)

        def grab():
            with capture_lock:
                return capture_native().convert("RGB")

        def canvas_size(view):
            wait_for(root, lambda: view._image is not None and not view._message_visible
                     and view._resize_job is None and not view._request_pending
                     and view._image.width() <= view.canvas.winfo_width()
                     and view._image.height() <= view.canvas.winfo_height())
            return [view.canvas.winfo_width(), view.canvas.winfo_height()]

        movie = WindowRecording(grab) if record else None

        def capture(name):
            # A Tk layout can be complete while the window server is still presenting its previous frame.
            deadline = perf_counter() + 0.15
            wait_for(root, lambda: perf_counter() >= deadline)
            for _ in range(12):
                root.update()
                shot = grab()
                if shot.getbbox() is not None and any(high - low > 30 for low, high in shot.getextrema()):
                    break
                root.lift()
                sleep(0.08)
            else:
                raise RuntimeError("The native capture contains no visible workbench pixels")
            shot.save(evidence / f"{name}.png")
            shot.thumbnail((960, 700))
            frames.append(shot)

        def measure(name, action, complete):
            start = perf_counter()
            action()
            try:
                wait_for(root, complete)
            except RuntimeError as error:
                raise RuntimeError(f"{name}: {error}") from error
            timing[name] = round((perf_counter() - start) * 1000, 2)

        if movie is not None:
            movie.worker.start()
        try:
            capture("01-start")
            assert app.next_substrate_button.cget("text") == "选择基底文件…"
            panel, view = app._site_panel, app.input_preview
            drop_data = root.tk.call("string", "range", (str(surface),), 0, "end")

            def import_surface():
                assert app._drop_files(SimpleNamespace(data=drop_data), field="poscar") == "copy", app.status.get()

            measure("import_to_site_view", import_surface,
                    lambda: panel.result and view._image is not None and view._last_frame_info.get("site_count", 0) > 0)
            assert not panel.selected_ids
            camera_before = view.get_state()["cameras"].get(view.get_state()["camera_key"])
            view.choose_view("top")
            wait_for(root, lambda: view.get_state()["cameras"].get(view.get_state()["camera_key"]) != camera_before)
            canvas_size(view)
            view._projected_sites = None
            view._send("site_projection")
            wait_for(root, lambda: view._projected_sites is not None)
            projected = pickable_sites(view)
            assert len(projected) >= 3
            for index, (site_id, x, y) in enumerate(projected[:3], 1):
                def click():
                    view.canvas.event_generate("<ButtonPress-1>", x=x, y=y, when="now")
                    view.canvas.event_generate("<ButtonRelease-1>", x=x, y=y, when="now")
                measure(f"pick_site_{index}", click, lambda: site_id in panel.selected_ids
                        and view._last_frame_info.get("site_selected_count") == index)
                assert panel.tree.selection() == (site_id,) and panel.active_site == site_id
                assert "实际坐标" in panel.detail.get()
            assert len(panel.selected_ids) == 3
            ids = sorted(panel.selected_ids)
            capture("02-substrate")
            root.geometry(compact_size)
            viewport_sizes["compact_substrate"] = canvas_size(view)
            for button in (*app.toolbar_buttons.values(), app.preparation_task_menu.master):
                assert button.winfo_viewable() and button.winfo_width() >= button.winfo_reqwidth(), button.cget("text")
            assert view.focus_button.cget("text") == "聚焦位点" and view.focus_button.winfo_viewable()
            view.focus_button.invoke()
            canvas_size(view)
            view._projected_sites = None
            view._send("site_projection")
            wait_for(root, lambda: view._projected_sites is not None)
            assert len(view._projected_sites) == len(panel.rows)
            assert all(0 <= x <= 1 and 0 <= y <= 1 for _, x, y in view._projected_sites)
            active = next(site for site in panel.rows if site["site_id"] == panel.active_site)
            assert f"来源 {'、'.join(active['sources'])}" in panel.detail.get()
            for atom in active["surface_atoms"]:
                assert f"#{atom['index'] + 1} {atom['element']} · 镜像 {tuple(atom['image'])}" in panel.detail.get()
            capture("02a-substrate-compact")
            panes = app.workspaces[str(app.site_tab)]
            left_width = panes.sashpos(0)
            panes.sashpos(0, min(left_width, 200))
            wait_for(root, lambda: panel.tree.xview()[1] < 1)
            panel.tree.see(active["site_id"])
            panel.tree.xview_moveto(1)
            wait_for(root, lambda: panel.tree.xview()[1] == 1)
            x, _, source_width, _ = panel.tree.bbox(active["site_id"], "source")
            assert 0 <= x and x + source_width <= panel.tree.winfo_width()
            assert sorted(panel.selected_ids) == ids
            panes.sashpos(0, left_width)
            root.geometry(f"{width}x{height}")
            assert "选中的 3 个位点" in app.next_substrate_button.cget("text")
            measure("apply_sites_from_generation_tab", lambda: app.notebook.select(app.enumeration_tab),
                    lambda: not panel.scope_pending and app.values["selected_site_ids"].get().split(",") == ids)
            app.notebook.select(app.site_tab)
            measure("apply_sites_and_open_adsorbate", app.next_substrate_button.invoke,
                    lambda: app.notebook.select() == str(app.basic_tab))
            assert ids == app.values["selected_site_ids"].get().split(",")
            app.draw_molecule()
            editor = app._molecule_editor
            editor.restore(drawing_from_source("smiles:CO"))
            editor.fit_view()
            editor.select({0})
            editor.canvas.focus_force()
            root.update()
            measure("keyboard_C_to_N", lambda: editor.canvas.event_generate("<KeyPress-n>"),
                    lambda: editor.drawing["atoms"][0]["symbol"] == "N")
            assert inspect_drawing(editor.drawing)["formula"] == "H3NO"
            editor.clear()

            def click_canvas(x, y):
                editor.canvas.event_generate("<ButtonPress-1>", x=x, y=y)
                editor.canvas.event_generate("<ButtonRelease-1>", x=x, y=y)

            editor.ring_buttons["苯"].invoke()
            wait_for(root, lambda: editor.tool.get() == "环模板")
            x, y = editor.canvas.winfo_width() // 2, editor.canvas.winfo_height() // 2
            editor.canvas.event_generate("<Motion>", x=x, y=y)
            assert editor.canvas.find_withtag("hover")
            measure("place_benzene_on_canvas", lambda: click_canvas(x, y), lambda: len(editor.drawing["atoms"]) == 6)
            edge = editor.drawing["bonds"][0]
            a, b = [editor.drawing["atoms"][edge[key]] for key in ("i", "j")]
            mid_x, mid_y = editor.screen_point((a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2)
            x = round(mid_x - editor.canvas.canvasx(0))
            y = round(mid_y - editor.canvas.canvasy(0))
            measure("fuse_ring_on_existing_bond", lambda: click_canvas(x, y),
                    lambda: len(editor.drawing["atoms"]) == 10)
            assert inspect_drawing(editor.drawing)["formula"] == "C10H8"
            editor.choose_tool("选择/移动")
            editor.fit_view()
            sketch = json.dumps(editor.drawing, sort_keys=True)
            zoom = editor.zoom
            x, y = editor.canvas.winfo_width() // 2, editor.canvas.winfo_height() // 2
            measure("zoom_drawing", lambda: editor.canvas.event_generate("<MouseWheel>", x=x, y=y, delta=120),
                    lambda: editor.zoom > zoom)
            assert json.dumps(editor.drawing, sort_keys=True) == sketch
            editor.fit_view()
            capture("03a-ring-fusion")
            root.geometry(compact_size)
            wait_for(root, lambda: root.winfo_width() == min(820, width) and root.winfo_height() == min(690, height))
            editor.fit_view()
            capture("03b-drawing-compact")
            viewport_sizes["compact_drawing"] = [editor.canvas.winfo_width(), editor.canvas.winfo_height()]
            for button in (*editor.tool_buttons.values(), *editor.bond_buttons.values(), *editor.ring_buttons.values()):
                assert button.winfo_viewable() and button.winfo_width() >= button.winfo_reqwidth(), button.cget("text")
            root.geometry(f"{width}x{height}")
            wait_for(root, lambda: (root.winfo_width(), root.winfo_height()) == (width, height))
            editor.clear()
            editor.choose_bond("单键")
            x, y = editor.canvas.winfo_width() // 2, editor.canvas.winfo_height() // 2

            def draw_hydroxide():
                editor.element_buttons["O"].invoke()
                click_canvas(x, y)
                assert editor.atom_status.get().startswith("O  #1")
                editor.charge.set("-1")
                editor.property_fields[0].event_generate("<<ComboboxSelected>>")
                editor.hydrogens.set("1")
                editor.property_fields[2].event_generate("<<ComboboxSelected>>")
                editor.multiplicity_entry.insert(0, "1")
                editor.tool_buttons["吸附锚点"].invoke()
                click_canvas(x, y)
                assert app.next_molecule_button.cget("text") == "核对化学身份"
                app.next_molecule_button.invoke()

            measure("draw_and_verify_hydroxide", draw_hydroxide, lambda: editor.checked_revision == editor.revision)
            for detail in ("电荷 -1", "H 数 1", "多重度 1", "锚点 [1]"):
                assert detail in editor.status.get()
            assert app.next_molecule_button.cget("text") == "生成三维并使用"
            capture("03-charged-drawing")
            root.geometry(compact_size)
            wait_for(root, lambda: (root.winfo_width(), root.winfo_height()) == (min(820, width), min(690, height)))
            editor.fit_view()
            capture("03c-identity-compact")
            assert editor.status_text.winfo_viewable() and editor.status_text.yview() == (0.0, 1.0)
            assert editor.status.get() == editor.status_text.get("1.0", "end-1c")
            assert editor.canvas.winfo_height() >= 100
            root.geometry(f"{width}x{height}")
            wait_for(root, lambda: (root.winfo_width(), root.winfo_height()) == (width, height))
            measure("charged_drawing_to_3d", app.next_molecule_button.invoke,
                    lambda: app.molecule_preview._image is not None and "锚点 #1" in app.molecule_preview.info_text.get())
            assert app.values["molecular_charge"].get() == "-1"
            assert app._parsed_molecule[1]["identity"]["spin_multiplicity"] == 1
            assert app.collect_config()["options"]["molecular_multiplicity"] == 1
            assert app.values["anchors"].get() == "1"
            assert app.next_molecule_button.cget("text") == "生成设置 →"
            capture("04-anchors")
            root.geometry(compact_size)
            viewport_sizes["compact_anchors"] = canvas_size(app.molecule_preview)
            assert app.molecule_preview.info.winfo_viewable()
            capture("04a-anchors-compact")
            root.geometry(f"{width}x{height}")
            wait_for(root, lambda: (root.winfo_width(), root.winfo_height()) == (width, height))
            catalog = app.values["site_catalog"].get()
            site_result, surface_revision = panel.result, app._surface_preview_revision

            def change_molecule():
                app.preparation_task_menu.invoke("沿用基底换分子")
                entry = app._entries["adsorbate"]
                assert not entry.get() and "锚点 #1" not in app.molecule_preview.info_text.get()
                assert not app.values["molecular_charge"].get() and not app.values["molecular_multiplicity"].get()
                entry.insert(0, "CO₂")

            measure("change_molecule_without_reenumeration", change_molecule,
                    lambda: str(app.start_button.cget("state")) == "normal" and app.molecule_preview._image is not None)
            assert app._parsed_molecule[1]["identity"]["canonical_smiles"] == "O=C=O"
            assert app._surface_preview_revision == surface_revision and panel.result is site_result
            assert app.values["site_catalog"].get() == catalog and not panel.busy
            assert tuple(ids) == app.collect_config()["options"]["selected_site_ids"]
            capture("04b-reused-co2")
            measure("open_generation_settings", app.next_molecule_button.invoke,
                    lambda: app.notebook.select() == str(app.enumeration_tab))
            root.update_idletasks()
            budget = app._entries["max_candidates"]
            assert budget.winfo_viewable()

            def change_budget():
                budget.delete(0, "end")
                budget.insert(0, "64")

            measure("edit_common_budget", change_budget, lambda: "总起点预算 64" in app.effective_settings_short.get())
            assert app.collect_config()["options"]["max_candidates"] == 64
            capture("05-generation")
            root.geometry(compact_size)
            capture("05a-generation-compact")
            measure("review_site_and_candidate_budgets", app.generation_review_button.invoke,
                    lambda: app.summary_text.get().startswith("预检：全表面几何位点"))
            assert "预检未完成" not in app.summary_text.get()
            assert "3 个指定结合中心" in app.summary_text.get()
            assert app.generation_review_text.winfo_height() >= 60
            capture("05b-generation-review")
            app.generation_review.pack_forget()
            root.geometry(f"{width}x{height}")
            wait_for(root, lambda: (root.winfo_width(), root.winfo_height()) == (width, height))
            measure("generate_and_show_first_structure", app.start_button.invoke,
                    lambda: not app.running and app.result and app.embedded_preview._image is not None)
            assert len(app._result_rows) >= 2
            x, y, cell_width, cell_height = app.tree.bbox(app.tree.selection()[0], "checked")
            app.tree.event_generate("<Button-1>", x=x + cell_width // 2, y=y + cell_height // 2)
            assert len(app._checked_files) == 1
            app.toggle_favorite()
            app.compare_button.invoke()
            assert app._reference_index == app._current_index
            app._browser_key("Down")
            assert app._reference_index != app._current_index
            comparison_files = [app._result_rows[index]["file"] for index in (app._reference_index, app._current_index)]

            def comparison_ready():
                return len(app._reference_previews) == 2 and all(
                    view._path and Path(view._path).name == filename and view._image is not None
                    and not view._message_visible and not view._request_pending
                    for view, filename in zip(app._reference_previews, comparison_files)
                )

            def camera_view(view):
                state = view.get_state()
                camera = state["cameras"][state["camera_key"]]
                return camera["position"], camera["focal_point"], camera["parallel_scale"]

            measure("compare_two_candidates", app.compare_button.invoke, comparison_ready)
            reference_view, current_view = app._reference_previews
            for view in (reference_view, current_view):
                canvas = view.canvas
                x = canvas.winfo_rootx() + canvas.winfo_width() // 2
                y = canvas.winfo_rooty() + canvas.winfo_height() // 2
                assert root.winfo_containing(x, y) is canvas, "A comparison viewport is covered"

            start_view = camera_view(current_view)
            assert camera_view(reference_view) == start_view
            capture("06-comparison")
            measure("share_comparison_zoom", lambda: current_view.canvas.event_generate("<MouseWheel>", delta=120),
                    lambda: comparison_ready() and camera_view(current_view) != start_view
                    and camera_view(reference_view) == camera_view(current_view))
            root.geometry(compact_size)
            wait_for(root, lambda: (root.winfo_width(), root.winfo_height()) == (min(820, width), min(690, height)))
            viewport_sizes["compact_comparison"] = [canvas_size(view) for view in app._reference_previews]
            assert min(size[0] for size in viewport_sizes["compact_comparison"]) >= 220
            assert app.tree.winfo_viewable() and app.export_selected_button.winfo_viewable()
            assert str(app.browser_split.right) not in app.browser_split.panes()
            assert app._desktop_snapshot()["panels"][3]["right"]
            assert app.compare_button.winfo_viewable() and app.compare_button.cget("text") == "关闭对照"
            capture("06a-comparison-compact")
            app.expand_button.invoke()
            wait_for(root, lambda: app._expanded_preview and not app.tree.winfo_viewable())
            app._browser_key("Escape")
            wait_for(root, lambda: not app._expanded_preview and app.tree.winfo_viewable() and comparison_ready())
            assert app._desktop_snapshot()["panels"][3]["right"]
            assert camera_view(reference_view) == camera_view(current_view)
            assert len(app._checked_files) == 1
            app._browser_key("Down")
            comparison_files[1] = app._result_rows[app._current_index]["file"]
            wait_for(root, comparison_ready)
            assert len(app._checked_files) == 1
            app.theme.set("dark")
            app._refresh_theme()
            app.compare_button.invoke()
            assert str(app.browser_split.right) in app.browser_split.panes()
            root.geometry(compact_size)
            viewport = app.embedded_preview
            wait_for(root, lambda: viewport.canvas.winfo_width() >= 280 and viewport._image is not None
                     and viewport._image.width() <= viewport.canvas.winfo_width()
                     and viewport._image.height() <= viewport.canvas.winfo_height())
            window_sizes["compact"] = [root.winfo_width(), root.winfo_height()]
            viewport_sizes["compact_result"] = canvas_size(viewport)
            capture("07-dark-compact")
            assert app.embedded_preview.canvas.winfo_width() >= 280
            app.result_actions_menu.invoke("选择与排列结果列…")
            column_editor = app.analysis_frame
            app.result_actions_menu.invoke("选择与排列结果列…")
            assert app.analysis_frame is column_editor
            assert set(column_editor.column_listing.selection()) == set(app.tree.cget("displaycolumns"))
            capture("07a-result-columns")
            app.hide_result_analysis()
            result = app.result["output"]

            app.values["max_candidates"].set("65")
            assert app.result_settings_button.winfo_manager() == "grid"
            app.preview_export()
            catalog = Path(tempfile.mkdtemp(prefix="desktop-export-", dir=work))
            askdirectory = gui.filedialog.askdirectory
            try:
                gui.filedialog.askdirectory = lambda **_kwargs: str(catalog)
                measure("export_selected", app.export_selected_button.invoke,
                        lambda: app.status.get().startswith("已导出 1 个 POSCAR"))
            finally:
                gui.filedialog.askdirectory = askdirectory
            selection_path, = catalog.glob("*/selection.json")
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            exported, = selection["candidates"]
            assert sha256((selection_path.parent / exported["file"]).read_bytes()).hexdigest() == exported["sha256"]
            assert sha256((Path(result) / exported["source_file"]).read_bytes()).hexdigest() == exported["source_sha256"]
            composition = program.Structure.from_file(selection_path.parent / exported["file"]).composition
            assert composition["C"] == 1 and composition["O"] == 2 and composition["H"] == 0
            capture("08-export")
            assert app.result_settings_button.winfo_manager() == "grid"
            app.values["max_candidates"].set("64")
            assert app.result_settings_button.winfo_manager() == ""
            app.hide_result_analysis()

            output = app.values["output"]
            previous_output = output.get()
            previous_counts = {key: variable.get() for key, variable in app.stats_text.items()}
            with tempfile.TemporaryDirectory(prefix="blocked-output-", dir=work) as blocked:
                barrier = Path(blocked) / "file"
                barrier.write_text("This file occupies the destination's parent directory.", encoding="utf-8")
                output.set(str(barrier / "results"))
                measure("output_error_and_recovery", app.start_button.invoke,
                        lambda: not app.running and app.status.get().startswith("生成失败"))
                assert app.result["output"] == result and len(app._checked_files) == 1
                assert {key: variable.get() for key, variable in app.stats_text.items()} == previous_counts
                assert "已有结果" in app.progress_text.get()
                assert app.recovery_button.cget("text") == "更改输出目录", app.recovery_text.get()
                assert "文件夹" in app.recovery_text.get(), app.recovery_text.get()
                assert blocked not in app.status.get()
                viewport_sizes["compact_output_recovery"] = canvas_size(app.embedded_preview)
                capture("09-recovery")
                app.recovery_button.invoke()
                assert app.notebook.select() == str(app.enumeration_tab)
                output.set(previous_output)

            app._save_browser_state()
            failed_run = Path(tempfile.mkdtemp(prefix="backend-startup-failure-", dir=work))
            shutil.copytree(result, failed_run, dirs_exist_ok=True)
            metadata_path = failed_run / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["backend_refinement"] = {"status": "failed", "error": "模拟后处理初始化失败"}
            task_store.atomic_json(metadata_path, metadata)
            root.geometry(compact_size)
            wait_for(root, lambda: (root.winfo_width(), root.winfo_height()) == tuple(window_sizes["compact"]))
            try:
                gui.filedialog.askdirectory = lambda **_kwargs: str(failed_run)
                measure("reopen_after_backend_startup_failure", app.toolbar_buttons["open"].invoke,
                        lambda: not app._selection_busy and app.result["output"] == str(failed_run))
            finally:
                gui.filedialog.askdirectory = askdirectory
            assert len(app._checked_files) == 1 and app.tree.get_children()
            assert "模拟后处理初始化失败" in app.recovery_text.get()
            assert app.recovery_button.cget("text") == "重试后处理" and app.recovery_button.winfo_viewable()
            assert not app.catalog_bar.winfo_manager()
            viewport_sizes["compact_backend_recovery"] = canvas_size(app.embedded_preview)
            capture("10-backend-recovery")
            assert not errors, errors
        except (AssertionError, RuntimeError):
            diagnostics = [f"Workbench: {app.status.get()}", f"Surface: {app.input_status.get()}",
                           f"Site analysis: {app._site_panel.status.get()}", app.log_text.get("1.0", "end-1c"), *errors]
            for preview in (app.input_preview, app.molecule_preview, app.embedded_preview, *app._reference_previews):
                diagnostics.append(f"Viewport: {preview._status_text}; request={preview._request_id}; "
                                   f"pending={preview._request_pending}; image={preview._image is not None}")
                worker = getattr(preview, "_worker", None)
                if worker is not None:
                    path = worker.directory / "worker.stderr.log"
                    diagnostics.append(f"Worker: exit={worker.process.poll()}; queued={len(worker.outgoing)}; "
                                       f"received={worker.events.qsize()}; frames={len(list(worker.directory.glob('frame-*.png')))}")
                    try:
                        diagnostics.append(path.read_text(encoding="utf-8", errors="replace"))
                    except OSError:
                        pass
            (evidence / "desktop-error.log").write_text("\n".join(diagnostics), encoding="utf-8")
            raise
        finally:
            if movie is not None:
                movie.stop_event.set()
            app.close()
    # The animation preserves captures from the running native window.
    frames[0].save(evidence / "desktop-session.gif", save_all=True, append_images=frames[1:], duration=1100, loop=0)
    if movie is not None:
        movie.save(evidence / "desktop-recording.gif")
    record = {"platform": platform.platform(), "tk": gui.tk.TkVersion, "display": display,
              "actions": {"site_clicks": 3, "element_keypresses": 1},
              "window_sizes_px": window_sizes, "viewport_sizes_px": viewport_sizes,
              "timing_ms": timing, "callback_errors": errors, "result": result}
    (evidence / "desktop.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--work", type=Path, help="Keep the generated task in a dedicated output directory")
    parser.add_argument("--record", action="store_true", help="Also record the native window during the workflow")
    parser.add_argument("--large-text", action="store_true", help="Simulate larger text by increasing Tk named font sizes by 30%%")
    args = parser.parse_args(argv)
    options = {"record": args.record, "large_text": args.large_text}
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
        run(args.evidence.resolve(), args.work.resolve(), **options)
    else:
        with tempfile.TemporaryDirectory(prefix="adsorb-desktop-evidence-") as directory:
            run(args.evidence.resolve(), Path(directory).resolve(), **options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
