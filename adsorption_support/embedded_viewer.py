"""Responsive Tk viewport backed by one task-owned, persistent VTK worker.

Only Tk and the standard library are imported by the GUI process. Scientific
imports, scene parsing, glyph construction and image rendering stay in the
worker; Tk receives PNG frames and preserves ordinary native keyboard focus.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk

from .desktop_workbench import button_row_layout
from .preview_worker import normalize_selection, remote_preview


_THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "VTK_SMP_MAX_THREADS": "2"}
_NAVIGATION_HINT = "左键旋转 · 右键/Shift+拖动平移 · 滚轮缩放"


class _WorkerClient:
    """Nonblocking JSON transport; this class never calls Tk."""

    def __init__(self):
        self.directory = Path(tempfile.mkdtemp(prefix="adsorption-preview-"))
        self.events = queue.Queue(maxsize=32)
        self.outgoing = deque()
        self.condition = threading.Condition()
        self.stopped = False
        from .native_launcher import viewer_runtime
        python, environment = viewer_runtime()
        environment.update(_THREAD_ENV)
        stderr_path = self.directory / "worker.stderr.log"
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        with stderr_path.open("w", encoding="utf-8") as stderr:
            self.process = subprocess.Popen(
                [python, "-m", "adsorption_support.preview_worker", str(self.directory)],
                cwd=str(Path(__file__).resolve().parent.parent),
                env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=stderr, text=True, encoding="utf-8", bufsize=1, **options,
            )
        threading.Thread(target=self._write, name="preview-json-writer", daemon=True).start()
        threading.Thread(target=self._read, name="preview-json-reader", daemon=True).start()

    def send(self, request):
        with self.condition:
            if self.stopped:
                return
            operation = request.get("op")
            if operation in {"load", "clear"}:
                self.outgoing.clear()
            elif operation in {"size", "quality", "set_selection"}:
                self.outgoing = deque(item for item in self.outgoing
                                      if not (item.get("op") == operation
                                              and item.get("revision") == request.get("revision")))
            elif (operation in {"rotate", "pan", "zoom"} and self.outgoing
                  and self.outgoing[-1].get("op") == operation
                  and self.outgoing[-1].get("revision") == request.get("revision")):
                previous = self.outgoing.pop()
                for component in ("dx", "dy"):
                    request[component] = previous.get(component, 0) + request.get(component, 0)
                request["factor"] = previous.get("factor", 1) * request.get("factor", 1)
            self.outgoing.append(request)
            # Bound memory if a worker stops consuming its input pipe.
            while len(self.outgoing) > 32:
                self.outgoing.popleft()
            self.condition.notify_all()

    def _write(self):
        try:
            while True:
                with self.condition:
                    while not self.stopped and not self.outgoing:
                        self.condition.wait()
                    if self.stopped:
                        return
                    request = self.outgoing.popleft()
                self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
        except (OSError, ValueError):
            pass

    def _discard_frame(self, event):
        if event.get("event") == "frame":
            path = Path(event.get("path", ""))
            if path.parent == self.directory:
                path.unlink(missing_ok=True)

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(event, dict):
                    continue
                if self.stopped:
                    self._discard_frame(event)
                    continue
                try:
                    self.events.put_nowait(event)
                except queue.Full:
                    try:
                        self._discard_frame(self.events.get_nowait())
                    except queue.Empty:
                        pass
                    self.events.put_nowait(event)
        except (OSError, ValueError):
            pass

    def close(self):
        with self.condition:
            if self.stopped:
                return
            self.stopped = True
            self.outgoing.clear()
            self.condition.notify_all()
        # The process was created only for this viewport. Termination and
        # cleanup happen outside Tk's event loop, including a stuck VTK call.
        def reap():
            try:
                if self.process.poll() is None:
                    self.process.terminate()
                try:
                    self.process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2.0)
            finally:
                for pipe in (self.process.stdin, self.process.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
                shutil.rmtree(self.directory, ignore_errors=True)

        threading.Thread(target=reap, name="preview-worker-cleanup", daemon=True).start()


class EmbeddedPreview(ttk.Frame):
    """Tk component API: load, clear, set_expanded and close.

    ``on_key`` receives Up/Down/space/Escape; ``on_expand`` has no arguments;
    ``on_error`` receives one readable error string. ``camera_key`` is owned
    by the caller and should identify both the run/substrate and its side.
    """

    def __init__(self, parent, *, on_expand=None, on_key=None, on_error=None,
                 on_state=None, on_atom=None, on_site=None, on_sites=None, adaptive_controls=False,
                 show_compact_info=False):
        super().__init__(parent)
        self.on_expand, self.on_key, self.on_error = on_expand, on_key, on_error
        self.on_state, self.on_atom = on_state, on_atom
        self.on_site = on_site
        self.on_sites = on_sites
        self.site_pick_mode = "site"
        self._ignore_picks_through = 0
        self._camera_key = None
        self._cameras = {}
        self._restore_next = {}
        self._camera_restore_request = None
        self._silent_camera_through = 0
        self._camera_input = None
        self._candidate = {}
        self._selection = []
        self._last_frame_info = {}
        self._view = "isometric"
        self._focus = "whole"
        self._worker = None
        self._closed = False
        self._revision = 0
        self._request_id = 0
        self._request_pending = False
        self._last_activity = time.monotonic()
        self._expanded = False
        self._comparing = False
        self._compact_toolbar = False
        self._remote_preview = remote_preview()
        self._image = None
        self._image_position = None
        self._last_preview_info = None
        self._last_sent_size = None
        self._message_visible = True
        self._info_wraplength = None
        self._last_position = None
        self._start_position = None
        self._drag_delta = [0.0, 0.0]
        self._drag_op = "rotate"
        self._motion_job = self._resize_job = self._quality_job = self._poll_job = None
        self._path = None
        self._status_text = "选择一个构型，单击列表或用 ↑↓ 浏览。"
        self.canvas = tk.Canvas(self, background="#F7F9FC", highlightthickness=1,
                                highlightbackground="#DCE3EB", takefocus=True,
                                width=640, height=460)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self._canvas_image = self.canvas.create_image(0, 0, anchor="nw")
        self._canvas_message = self.canvas.create_text(
            20, 20, anchor="nw", fill="#334155", text=self._status_text,
            width=450, font="TkDefaultFont")
        self.info_text = tk.StringVar(value=_NAVIGATION_HINT)
        self.info = ttk.Label(self, textvariable=self.info_text, wraplength=640)
        self.info.grid(row=1, column=0, sticky="ew", pady=(5, 0))
        controls = ttk.Frame(self)
        controls.grid(row=2, column=0, sticky="ew", pady=(5, 0))
        compact = None
        if adaptive_controls:
            compact = ttk.Frame(controls)
            menus = []
            for label in ("视角", "显示"):
                button = ttk.Menubutton(compact, text=label, width=4)
                menu = tk.Menu(button, tearoff=False)
                button.configure(menu=menu)
                button.pack(side="left", padx=(0, 4))
                menus.append(menu)
            view_menu, display_menu = menus
            self._show_structure_info = tk.BooleanVar(self, value=show_compact_info)
        views = ttk.Frame(controls)
        views.pack(anchor="w")
        view_buttons = []
        for label, view in (("俯视", "top"), ("侧视", "side"), ("等轴", "isometric")):
            view_buttons.append(ttk.Button(views, text=label, width=4,
                                           command=lambda value=view: self.choose_view(value)))
            if compact is not None:
                view_menu.add_command(label=label, command=lambda value=view: self.choose_view(value))
        focus_label, focus_target = ("聚焦位点", "sites") if on_site is not None else ("吸附物", "adsorbate")
        self.focus_button = ttk.Button(views, text=focus_label, width=0,
                                       command=lambda: self.choose_focus(focus_target))
        view_buttons.append(self.focus_button)
        more = ttk.Menubutton(views, text="更多")
        menu = tk.Menu(more, tearoff=False)
        if compact is not None:
            view_menu.add_command(label=focus_label, command=self.focus_button.invoke)
        for label, command in (("聚焦全结构", lambda: self.choose_focus("whole")), ("导出截图…", self._choose_export)):
            menu.add_command(label=label, command=command)
            if compact is not None:
                view_menu.add_command(label=label, command=command)
        more.configure(menu=menu)
        view_buttons.append(more)
        options = ttk.Frame(controls)
        options.pack(anchor="w", pady=(4, 0))
        self.display = {}
        option_buttons = []
        for field, label, default in (("show_labels", "编号", False),
                                      ("all_substrate", "全部层", True),
                                      ("show_contacts", "接触线", False),
                                      ("show_cell", "晶胞", True)):
            self.display[field] = tk.BooleanVar(self, value=default)
            option_buttons.append(ttk.Checkbutton(options, text=label, variable=self.display[field], command=self._display_changed))
            if compact is not None:
                display_menu.add_checkbutton(label=label, variable=self.display[field], command=self._display_changed)
        if compact is not None:
            display_menu.add_separator()
            display_menu.add_checkbutton(label="结构与操作说明", variable=self._show_structure_info,
                                         command=self._update_info_visibility)

        arrange_views = button_row_layout(views, view_buttons)
        arrange_options = button_row_layout(options, option_buttons)

        def arrange(event):
            if compact is not None:
                required_width = sum(button.winfo_reqwidth() + 3 for button in view_buttons)
                use_compact = event.width < required_width or event.height < 330
                if use_compact != self._compact_toolbar:
                    self._compact_toolbar = use_compact
                    if use_compact:
                        views.pack_forget()
                        options.pack_forget()
                        compact.pack(anchor="w")
                    else:
                        compact.pack_forget()
                        views.pack(anchor="w")
                        options.pack(anchor="w", pady=(4, 0))
                    self._update_info_visibility()
                if use_compact:
                    return
            arrange_views(event.width)
            arrange_options(event.width)

        self.bind("<Configure>", arrange, add="+")
        self.canvas.bind("<Configure>", self._resize)
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<ButtonPress-2>", self._press)
        self.canvas.bind("<ButtonPress-3>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<B2-Motion>", self._drag)
        self.canvas.bind("<B3-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<ButtonRelease-2>", self._release)
        self.canvas.bind("<ButtonRelease-3>", self._release)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda event: self._wheel(event, 1))
        self.canvas.bind("<Button-5>", lambda event: self._wheel(event, -1))
        if self.on_expand is not None:
            self.canvas.bind("<Double-Button-1>", self._expand)
        for key in ("Up", "Down", "space", "Escape"):
            self.canvas.bind(f"<{key}>", self._key)
        self.bind("<Destroy>", self._destroyed, add="+")
        self._schedule_poll()

    def _send(self, operation, **values):
        if self._closed or self._worker is None:
            return
        self._request_id += 1
        if operation in {"view", "rotate", "pan", "zoom"}:
            self._camera_input = self._request_id
        elif operation in {"load", "clear"}:
            self._camera_input = None
        values.update(op=operation, revision=self._revision, request_id=self._request_id)
        self._worker.send(values)
        if not self._request_pending:
            self._last_activity = time.monotonic()
        self._request_pending = True
        return self._request_id

    def get_state(self):
        return {"schema_version": "adsorption-preview-state-1",
                "display": {key: variable.get() for key, variable in self.display.items()},
                "view": self._view, "focus": self._focus,
                "camera_key": self._camera_key, "cameras": deepcopy(self._cameras)}

    def restore_state(self, state):
        if not isinstance(state, dict):
            return
        for key, value in state.get("display", {}).items():
            if key in self.display:
                self.display[key].set(bool(value))
        if state.get("view") in ("isometric", "top", "side"):
            self._view = state["view"]
        if state.get("focus") in ("whole", "adsorbate", "sites"):
            self._focus = state["focus"]
        cameras = state.get("cameras", {})
        if isinstance(cameras, dict):
            self._cameras.update(deepcopy(cameras))
            self._restore_next.update(deepcopy(cameras))
        self._send("display", display=self.get_state()["display"])
        if self._camera_key in self._restore_next:
            request_id = self.set_camera(self._restore_next[self._camera_key], notify=False)
            if request_id is not None:
                self._camera_restore_request = (self._camera_key, request_id)

    def set_camera(self, camera, notify=False):
        """Apply one camera to this viewport; silent updates avoid sync loops."""
        if not isinstance(camera, dict):
            return
        if self._camera_key is not None:
            self._cameras[self._camera_key] = deepcopy(camera)
        request_id = self._send("restore_camera", camera=camera)
        if request_id is not None:
            self._camera_input = request_id if notify else None
            if not notify:
                self._silent_camera_through = request_id
        return request_id

    def _accept_frame_camera(self, frame):
        """A late resize from the other pane must not undo a user's camera move."""
        key, camera, request = frame.get("camera_key"), frame.get("camera"), frame["request_id"]
        if request < self._silent_camera_through:
            return
        first = key not in self._cameras
        if key is not None and isinstance(camera, dict):
            self._cameras[key] = camera
            if len(self._cameras) > 64:
                del self._cameras[next(iter(self._cameras))]
        restore = self._camera_restore_request
        if restore and restore[0] == key and request >= restore[1]:
            self._restore_next.pop(key, None)
            self._camera_restore_request = None
        # Several commands can resolve in one frame. Publish a local gesture
        # even when a size/quality request coalesced the original response.
        moved = self._camera_input is not None and request >= self._camera_input
        if moved:
            self._camera_input = None
        if request > self._silent_camera_through and (not self._comparing or first or moved):
            self._notify_state()

    def _notify_state(self):
        if self.on_state is not None:
            self.on_state(self.get_state())

    def _display_changed(self):
        self._send("display", display=self.get_state()["display"])
        self._notify_state()

    def choose_view(self, view):
        self._view = view
        side = (self._candidate or {}).get("surface_side", "top")
        self._send("view", view=view, target=self._focus, surface_side=side)

    def choose_focus(self, target):
        self._focus = target
        self.choose_view(self._view)

    def highlight_contact(self, contact):
        self._send("highlight_contact", contact=contact)

    def select_site(self, site_id, selected_ids=None, *, visible_ids=None, highlighted_ids=()):
        return self._send("select_site", site_id=site_id, selected_ids=selected_ids,
                          visible_ids=visible_ids, highlighted_ids=list(highlighted_ids))

    def set_site_pick_mode(self, mode):
        self.site_pick_mode = mode
        # Surface regions and manual endpoints both pick atoms but use different callbacks.
        self._ignore_picks_through = self._request_id
        self._start_position = self._last_position = None
        self.canvas.delete("site_box")
        self.canvas.configure(cursor="crosshair" if mode != "site" else "")
        if self._last_frame_info.get("site_count"):
            self._update_preview_info(self._last_frame_info)

    def highlight_atom(self, poscar_index, image=(0, 0, 0)):
        """Highlight one 1-based POSCAR atom and its periodic image, or clear."""
        atom = None if poscar_index is None else {
            "poscar_index": int(poscar_index), "image": list(image),
        }
        self._send("highlight_atom", atom=atom)

    def set_selection(self, groups):
        """Persist explicitly selected atom sets separately from camera state.

        ``indices`` are 1-based POSCAR indices. Repeated updates replace the
        complete set; ``clear()`` removes it, and ``load()`` applies the latest
        set to its scene. Selection is intentionally absent from get_state().
        """
        selection = normalize_selection(groups)
        if selection == self._selection:
            return None
        self._selection = selection
        return self._send("set_selection", groups=deepcopy(self._selection))

    def export_png(self, path):
        """Queue a provenance-tagged screenshot; errors use on_error."""
        return self._send("export", path=str(Path(path).expanduser().resolve()))

    def _choose_export(self):
        if self._path is None:
            return
        path = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), title="导出当前三维视图",
                                          defaultextension=".png", filetypes=(("PNG 图像", "*.png"),))
        if path:
            self.export_png(path)

    def _size(self):
        width, height = max(64, self.canvas.winfo_width()), max(64, self.canvas.winfo_height())
        maximum = (720, 540) if self._remote_preview else ((1600, 1200) if self._expanded else (1100, 825))
        scale = min(1.0, maximum[0] / width, maximum[1] / height)
        return [max(64, int(width * scale)), max(64, int(height * scale))]

    def load(self, path, metadata_path=None, camera_key=None, candidate=None):
        """Select a POSCAR without waiting for parsing or GPU work."""
        if self._closed:
            return
        self._revision += 1
        self._path = str(Path(path).expanduser().resolve())
        self._camera_key = str(camera_key) if camera_key is not None else None
        self._candidate = dict(candidate or {})
        camera = self._restore_next.get(self._camera_key)
        if self._comparing and camera is None:
            # A new load may supersede a queued mirror command in the worker.
            camera = self._cameras.get(self._camera_key)
        if self._worker is None or self._worker.process.poll() is not None:
            if camera is None:
                camera = self._cameras.get(self._camera_key)
            if self._worker is not None:
                self._worker.close()
            try:
                self._worker = _WorkerClient()
            except (OSError, ValueError) as error:
                self._worker = None
                self._error(f"无法启动三维预览：{error}")
                return
        self._message(f"正在载入 {Path(path).name}…")
        self._last_sent_size = self._size()
        request_id = self._send("load", path=self._path,
                                metadata_path=str(Path(metadata_path).expanduser().resolve()) if metadata_path else None,
                                camera_key=self._camera_key, candidate=candidate, camera=camera,
                                selection=deepcopy(self._selection),
                                display=self.get_state()["display"], size=self._last_sent_size,
                                remote_preview=self._remote_preview)
        if self._camera_key in self._restore_next and request_id is not None:
            self._camera_restore_request = (self._camera_key, request_id)

    def clear(self, message="没有可预览的构型。"):
        if self._closed:
            return
        self._revision += 1
        self._path = None
        self._selection = []
        self._last_frame_info = {}
        self._last_preview_info = None
        self.info_text.set(_NAVIGATION_HINT)
        if self._image is not None:
            self.canvas.itemconfigure(self._canvas_image, image="")
        self._image = None
        self._image_position = None
        self._message(message)
        self._send("clear")

    def set_expanded(self, expanded):
        self._expanded = bool(expanded)
        self._resize()

    def set_comparing(self, comparing):
        self._comparing = bool(comparing)
        self._update_info_visibility()

    def _update_info_visibility(self):
        visible = self._show_structure_info.get() if self._compact_toolbar else not self._comparing
        if visible and not self.info.winfo_manager():
            self.info.grid()
        elif not visible and self.info.winfo_manager():
            self.info.grid_remove()

    def _message(self, text):
        if self._message_visible and self._status_text == str(text):
            return
        self._status_text = str(text)
        self._message_visible = True
        self.canvas.itemconfigure(self._canvas_message, text=text, state="normal")
        self.canvas.tag_raise(self._canvas_message)

    def _schedule_poll(self):
        interval = 200 if self._worker is None else (80 if self._remote_preview else 35)
        self._poll_job = self.after(interval, self._poll)

    def _position_image(self):
        if self._image is None:
            return
        position = (max(0, (self.canvas.winfo_width() - self._image.width()) / 2),
                    max(0, (self.canvas.winfo_height() - self._image.height()) / 2))
        if position != self._image_position:
            self.canvas.coords(self._canvas_image, *position)
            self._image_position = position

    def _poll(self):
        self._poll_job = None
        if self._closed:
            return
        client = self._worker
        latest_frame = None
        if client is not None:
            for _ in range(32):
                try:
                    event = client.events.get_nowait()
                except queue.Empty:
                    break
                self._last_activity = time.monotonic()
                if event.get("request_id", 0) >= self._request_id:
                    self._request_pending = False
                if event.get("revision") != self._revision:
                    client._discard_frame(event)
                    continue
                if (event.get("event") in {"atom", "site", "sites"}
                        and event.get("request_id", 0) <= self._ignore_picks_through):
                    continue
                if event.get("event") == "frame":
                    if latest_frame is not None:
                        client._discard_frame(latest_frame)
                    latest_frame = event
                elif event.get("event") == "error":
                    self._error(event.get("message", "三维预览失败。"))
                elif event.get("event") == "atom" and self.on_atom is not None:
                    self.on_atom(event.get("atom"))
                elif event.get("event") == "site" and self.on_site is not None:
                    self.on_site(event.get("site_id"))
                elif event.get("event") == "sites" and self.on_sites is not None:
                    self.on_sites(event.get("site_ids", []))
                elif event.get("event") == "site_projection":
                    self._projected_sites = event.get("points", [])
                elif event.get("event") == "exported":
                    self.info_text.set(f"图像已保存：{event['path']}")
                    self._last_preview_info = None
                    if self._compact_toolbar:
                        self._show_structure_info.set(True)
                        self._update_info_visibility()
            if latest_frame is not None:
                try:
                    if self._image is None:
                        image = tk.PhotoImage(master=self.canvas, file=latest_frame["path"])
                    else:
                        self._image.configure(file=latest_frame["path"])
                        image = self._image
                except (tk.TclError, OSError):
                    image = None  # a newer frame may already have replaced it
                finally:
                    client._discard_frame(latest_frame)
                if image is not None:
                    first_image = self._image is None
                    self._image = image
                    if first_image:
                        self.canvas.itemconfigure(self._canvas_image, image=image)
                    if self._message_visible:
                        self.canvas.itemconfigure(self._canvas_message, state="hidden")
                        self._message_visible = False
                    self._position_image()
                    info = latest_frame.get("info", {})
                    self._last_frame_info = deepcopy(info)
                    self._update_preview_info(info)
                    self._accept_frame_camera(latest_frame)
            if self._worker is client:
                if client.process.poll() is not None:
                    self._worker = None
                    client.close()
                    if self._path is not None and latest_frame is None:
                        self._error("三维渲染进程已退出；重新选择构型可重试。")
                elif self._request_pending and time.monotonic() - self._last_activity > 45:
                    self._worker = None
                    client.close()
                    self._error("三维渲染长时间没有响应，已停止本预览进程；重新选择构型可重试。")
        self._schedule_poll()

    def _update_preview_info(self, info):
        if info.get("site_count"):
            action = {
                "site": "点击位点切换选择 · 左键拖动旋转",
                "atom": "点击基底原子选择 · 左键拖动旋转",
                "box": "左键拖动框选位点",
            }[self.site_pick_mode]
            text = (f"三维显示 {info.get('site_visible_count', 0)} / {info['site_count']} 个位点\n"
                    f"{action} · 右键/Shift+拖动平移 · 滚轮缩放")
        else:
            selected_anchors = sorted({index for group in info.get("selection", [])
                                       if group["kind"] in {"allowed_anchor", "required_anchor"}
                                       for index in group["indices"]})
            anchors = ", ".join(f"#{index}" for index in (info.get("anchors") or selected_anchors)) or "未指定"
            text = (f"{info.get('bond_source', '分子键来源未知')} · 锚点 {anchors}"
                    f" · 周期镜像球 {info.get('periodic_images', 0)}")
            if info.get("selection_count"):
                text += f"\n已选 {info['selection_count']} 个，当前可见 {info.get('selection_visible_count', 0)} 个"
            text += "\n" + _NAVIGATION_HINT
            if self.on_expand is not None:
                text += " · 双击放大"
        if text != self._last_preview_info:
            self.info_text.set(text)
            self._last_preview_info = text

    def _error(self, message):
        self._request_pending = False
        self._message(message)
        if self.on_error is not None:
            self.on_error(str(message))

    def _resize(self, _event=None):
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        wraplength = max(80, self.winfo_width() - 8)
        if wraplength != self._info_wraplength:
            self.info.configure(wraplength=wraplength)
            self._info_wraplength = wraplength
        self.canvas.itemconfigure(self._canvas_message, width=max(1, self.canvas.winfo_width() - 40))
        self._resize_job = self.after(100, self._resized)

    def _resized(self):
        self._resize_job = None
        self._position_image()
        size = self._size()
        if size != self._last_sent_size:
            self._send("size", size=size)
            self._last_sent_size = size

    def _press(self, event):
        self.canvas.focus_set()
        self._last_position = (event.x, event.y)
        self._start_position = (event.x, event.y)
        self._drag_op = "pan" if event.num in (2, 3) or event.state & 0x0001 else "rotate"
        if self._drag_op == "rotate" and self.site_pick_mode == "box":
            self._drag_op = "box_sites"
        if self._quality_job is not None:
            self.after_cancel(self._quality_job)
            self._quality_job = None

    def _drag(self, event):
        if self._drag_op == "box_sites" and self._start_position is not None:
            self.canvas.delete("site_box")
            self.canvas.create_rectangle(*self._start_position, event.x, event.y,
                outline="#2563EB", width=2, dash=(4, 3), tags="site_box")
            return
        if self._last_position is None:
            return
        x, y = self._last_position
        self._last_position = (event.x, event.y)
        width, height = self._size()
        displayed_width = self._image.width() if self._image is not None else self.canvas.winfo_width()
        displayed_height = self._image.height() if self._image is not None else self.canvas.winfo_height()
        self._drag_delta[0] += (event.x - x) * width / max(1, displayed_width)
        self._drag_delta[1] += (event.y - y) * height / max(1, displayed_height)
        if self._motion_job is None:
            self._motion_job = self.after(35, self._flush_motion)

    def _flush_motion(self):
        self._motion_job = None
        dx, dy = self._drag_delta
        self._drag_delta = [0.0, 0.0]
        if dx or dy:
            self._send(self._drag_op, dx=dx, dy=dy, interacting=True)

    def _release(self, event):
        box_drag = self._drag_op == "box_sites"
        if box_drag:
            self.canvas.delete("site_box")
        if (self._start_position is not None and self._drag_op != "pan" and event.num == 1
                and self._image is not None and not self._message_visible):
            start_x, start_y = self._start_position
            dragged = abs(event.x - start_x) + abs(event.y - start_y) >= 4
            width, height = self._image.width(), self._image.height()
            left, top = self._image_position
            x, y = (event.x - left) / width, (event.y - top) / height
            if dragged and box_drag:
                self._send("box_sites", frame_size=(width, height),
                           x0=(start_x - left) / width, y0=(start_y - top) / height, x1=x, y1=y)
            elif not dragged and not box_drag:
                self._send("pick", frame_size=(width, height), x=x, y=y,
                           target="atom" if self.site_pick_mode == "atom" else "site")
        self._start_position = None
        self._last_position = None
        if self._motion_job is not None:
            self.after_cancel(self._motion_job)
        self._flush_motion()
        if not box_drag:
            self._send("quality", interacting=False)

    def _wheel(self, event, direction=None):
        self.canvas.focus_set()
        amount = direction if direction is not None else event.delta / 120
        if sys.platform == "darwin" and direction is None and abs(event.delta) < 120:
            amount = event.delta
        self._send("zoom", factor=1.12 ** max(-8, min(8, amount)), interacting=True)
        if self._quality_job is not None:
            self.after_cancel(self._quality_job)
        self._quality_job = self.after(160, self._finish_wheel)
        return "break"

    def _finish_wheel(self):
        self._quality_job = None
        self._send("quality", interacting=False)

    def _key(self, event):
        if self.on_key is not None:
            self.on_key(event.keysym)
            return "break"

    def _expand(self, _event):
        if self.on_expand is not None:
            self.on_expand()
        return "break"

    def _destroyed(self, event):
        if event.widget is self:
            self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for name in ("_poll_job", "_motion_job", "_resize_job", "_quality_job"):
            job = getattr(self, name)
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
                setattr(self, name, None)
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        # A parent may already have cancelled callbacks during application
        # shutdown. Tk removes the Tcl command but leaves this widget's local
        # command list; prune those stale names before Misc.destroy runs.
        if self._tclCommands:
            self._tclCommands = [command for command in self._tclCommands
                                 if self.tk.call("info", "commands", command)]


def create_embedded_preview(parent, on_expand=None, on_key=None, on_error=None,
                            on_state=None, on_atom=None, on_site=None, on_sites=None, *, adaptive_controls=False,
                            show_compact_info=False):
    return EmbeddedPreview(parent, on_expand=on_expand, on_key=on_key, on_error=on_error,
                           on_state=on_state, on_atom=on_atom, on_site=on_site, on_sites=on_sites,
                           adaptive_controls=adaptive_controls, show_compact_info=show_compact_info)
