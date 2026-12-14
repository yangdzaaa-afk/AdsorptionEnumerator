"""Native workbench state for the single embedded molecular drawing editor.

Chemical identity validation and 3D embedding run in a worker. The native
frame only hosts the local WebView; there is no second drawing canvas.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, font, ttk


def _chemistry(name, *args, **kwargs):
    from . import drawing_chemistry
    return getattr(drawing_chemistry, name)(*args, **kwargs)


class MoleculeEditor:
    def __init__(self, parent, directory, on_accept, source="", seed=61453, *, host=None, sidebar=None,
                 on_state=None):
        self.hosted = host is not None
        self.window = host if self.hosted else tk.Toplevel(parent)
        if not self.hosted:
            self.window.title("绘制吸附分子或中间体")
            self.window.geometry("1100x760")
            self.window.minsize(760, 610)
        self.directory, self.on_accept, self.seed = directory, on_accept, seed
        self.source_text = lambda: source
        self.on_state = on_state
        self.on_dirty = None
        self._automatic = False
        self.drawing = {"atoms": [], "bonds": [], "anchors": []}
        self.history, self.future = [], []
        self.selected = None
        self.revision = self._applied_revision = self._input_epoch = 0
        self.checked_revision = None
        self.checked_valences = []
        self.busy = self.closed = False
        self.pending_operation = None
        self.events = queue.Queue()
        self.timer_host = parent
        self.poll_id = None
        self.multiplicity = tk.StringVar(self.window)
        self.status = tk.StringVar(self.window, value="正在准备分子绘图…")
        if sidebar is not None:
            right = sidebar
        else:
            right = ttk.Frame(self.window, padding=8)
            right.pack(side="right", fill="y")
        self._drawing_right = right
        box = ttk.Frame(self.window, padding=(0, 4, 0, 0))
        box.pack(fill="both", expand=True)
        self.canvas = ttk.Frame(box, takefocus=True)
        self._build_status(box)
        self.canvas.pack(fill="both", expand=True)
        self.loading_label = ttk.Label(self.canvas, textvariable=self.status, wraplength=420,
                                       justify="center", anchor="center")
        self.loading_label.place(relx=.5, rely=.5, anchor="center", relwidth=.85)
        spin = self._drawing_spin = ttk.Frame(right, padding=(8, 0))
        spin.pack(fill="x", pady=(8, 8))
        ttk.Label(spin, text="绘图自旋多重度").pack(side="left", padx=(0, 6))
        self.multiplicity_entry = ttk.Entry(spin, textvariable=self.multiplicity, width=5)
        self.multiplicity_entry.pack(side="left")
        from .desktop_workbench import hint
        hint(self.multiplicity_entry, "正整数。未知时留空，生成前核对。")
        self.multiplicity.trace_add("write", self._edit_multiplicity)
        from .ketcher_panel import KetcherPanel
        self._ketcher = KetcherPanel(self)
        self.canvas.bind("<Map>", lambda _event: self._ketcher.workspace(self._ketcher.visible), add=True)
        if not self.hosted:
            ttk.Button(right, text="核对化学身份", command=self.check).pack(fill="x", pady=4)
            ttk.Button(right, text="生成三维并使用", command=self.accept).pack(fill="x")
            self.window.protocol("WM_DELETE_WINDOW", self.close)
        if source:
            self.load_source(source)

    def _build_status(self, box):
        """Keep long SMILES and validation details readable beside a usable canvas."""
        status = ttk.Frame(box)
        status.pack(side="bottom", fill="x", pady=(6, 0))
        text = self.status_text = tk.Text(status, width=1, height=1, font="TkDefaultFont", wrap="char",
                                          relief="flat", highlightthickness=0, state="disabled")
        scroll = ttk.Scrollbar(status, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side="left", fill="x", expand=True)
        status_font = font.nametofont("TkDefaultFont", root=box)

        def resize(_event=None):
            lines = (text.count("1.0", "end-1c", "displaylines") or (0,))[0] + 1
            # Reserve room to draw after the toolbars have wrapped.
            available = box.winfo_height() - 120 - 10
            capacity = max(1, min(4, available // status_font.metrics("linespace")))
            height = min(capacity, lines)
            if int(text.cget("height")) != height:
                text.configure(height=height)
            if lines > capacity:
                scroll.pack(side="right", fill="y")
            else:
                scroll.pack_forget()

        def refresh(*_args):
            text.configure(state="normal")
            text.delete("1.0", "end")
            text.insert("1.0", self.status.get())
            text.configure(state="disabled")
            text.yview_moveto(0)
            resize()

        self.status.trace_add("write", refresh)
        box.bind("<Configure>", resize)
        text.bind("<Configure>", resize)
        refresh()


    def load_source(self, source):
        if not source:
            return
        sidecar = Path(source).with_suffix(".drawing.json")
        try:
            self.restore(json.loads(sidecar.read_text(encoding="utf-8"))["drawing"], applied=True)
        except (OSError, ValueError, KeyError):
            if source.startswith("smiles:") or Path(source).suffix.lower() in {".mol", ".sdf"}:
                self.work("load", lambda: _chemistry("drawing_from_source", source))

    def restore(self, drawing, *, applied=False):
        self.drawing = deepcopy(drawing)
        self.selected = None
        value = drawing.get("spin_multiplicity")
        self.multiplicity.set("" if value is None else str(value))
        self.changed(applied=applied)

    def checkpoint(self):
        self.history.append(deepcopy(self.drawing))
        self.history = self.history[-100:]
        self.future.clear()

    def _edit_multiplicity(self, *_args):
        value = self.multiplicity.get()
        previous = self.drawing.get("spin_multiplicity")
        if value == ("" if previous is None else str(previous)):
            return
        self.checkpoint()
        if value:
            self.drawing["spin_multiplicity"] = value
        else:
            self.drawing.pop("spin_multiplicity", None)
        self.changed()
        self._ketcher.spin(value)

    def changed(self, *, applied=False):
        self.revision += 1
        if applied:
            self._applied_revision = self.revision
        self.checked_revision = None
        self.checked_valences = []
        self.status.set("已载入当前吸附物的绘图。" if applied else "绘图已修改，请核对化学身份。")
        self._update_actions()

    def undo(self):
        if self._ketcher.enabled:
            self._ketcher.history()
        elif self.history and not self.busy:
            self.future.append(deepcopy(self.drawing))
            self.restore(self.history.pop())

    def redo(self):
        if self._ketcher.enabled:
            self._ketcher.history(redo=True)
        elif self.future and not self.busy:
            self.history.append(deepcopy(self.drawing))
            self.restore(self.future.pop())

    def clear(self, *, reset=False):
        if reset:
            self.supersede_save()
            self.pending_operation = None
        elif self.busy:
            return
        self.checkpoint()
        self.restore({"atoms": [], "bonds": [], "anchors": []})
        if reset:
            # The WebView saves its previous KET before loading the new blank task.
            self._ketcher.use_current_source(self.drawing)

    def recolor(self, palette):
        self.status_text.configure(background=palette["background"], foreground=palette["ink"])

    @property
    def has_draft(self):
        return self._ketcher.dirty or (bool(self.drawing["atoms"]) and self.revision != self._applied_revision)

    @property
    def saving(self):
        return self.pending_operation == "save"

    def _update_actions(self, *, saving_changed=False, save_error=None):
        if hasattr(self, "_ketcher"):
            self._ketcher.workspace(self._ketcher.visible)
        if self.on_state is not None:
            self.on_state(saving_changed=saving_changed, save_error=save_error)

    def supersede_save(self):
        self._input_epoch += 1
        if self.saving:
            self.pending_operation = None
            self.status.set("已切换当前吸附物。绘图草稿仍保留。")
            self._update_actions(saving_changed=True)

    def open_ketcher(self):
        self._ketcher.launch()

    def set_workspace_visible(self, visible):
        self._ketcher.workspace(visible)

    def restore_ketcher_draft(self):
        if not self._ketcher.view:
            self.status.set("请先载入分子绘图，再恢复 KET 草稿。")
            return
        path = filedialog.askopenfilename(parent=self.window, initialdir=self.directory,
                                          filetypes=(("分子绘图草稿", "*.ket"),))
        if path:
            try:
                self._ketcher.load_draft(Path(path).read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                self.status.set(f"草稿未能读取：{error}")

    def work(self, operation, callback):
        if self.busy:
            return
        self.busy = True
        self.pending_operation = operation
        self.multiplicity_entry.state(("disabled",))
        self.status.set("正在校验分子图…" if operation != "save" else "正在生成三维坐标…")

        def run():
            try:
                self.events.put((operation, callback(), None))
            except Exception as error:
                self.events.put((operation, getattr(error, "atom_index", None), str(error)))
        threading.Thread(target=run, name="molecule-drawing", daemon=True).start()
        self._schedule_poll()
        self._update_actions(saving_changed=self.saving)

    def _schedule_poll(self):
        self.poll_id = self.timer_host.after(50, self.poll)

    def check(self):
        if self._ketcher.enabled:
            self._ketcher.review()
        elif not self.busy and self.drawing["atoms"]:
            # Validate a restored task graph without a second editing surface.
            self._applied_revision = None
            drawing = deepcopy(self.drawing)
            self.work("check", lambda: _chemistry("inspect_drawing", drawing))

    def accept(self, *, automatic=False):
        if self._ketcher.enabled and self._ketcher.dirty:
            self._ketcher.review()
            return
        if self.checked_revision != self.revision:
            return
        try:
            seed = int(self.seed() if callable(self.seed) else self.seed)
            if not 0 <= seed <= 2147483647:
                raise ValueError
        except ValueError:
            self.status.set("随机种子须为 0–2147483647 的整数。")
            return
        drawing = deepcopy(self.drawing)
        self._automatic = automatic
        self.work("save", lambda: _chemistry("save_drawing", drawing, self.directory, seed=seed))

    def poll(self):
        self.poll_id = None
        if self.closed:
            return
        try:
            operation, value, error = self.events.get_nowait()
        except queue.Empty:
            pass
        else:
            pending = self.pending_operation
            self.pending_operation = None
            self.busy = False
            self.multiplicity_entry.state(("!disabled",))
            if pending is None:
                self._update_actions()
                return
            if operation == "save" and self._ketcher.unreviewed:
                self.status.set("绘图已在生成三维期间变动，已保留新草稿。请重新核对。")
                self._update_actions(saving_changed=True)
                return
            if error:
                if isinstance(value, int):
                    self.selected = value
                self.status.set("未完成：" + error)
                if operation == "save" and self._ketcher.enabled:
                    self._ketcher.dirty = True
                    if self.on_dirty:
                        self.on_dirty(error)
            elif operation == "load":
                self.checkpoint()
                self.restore(value, applied=True)
            elif operation == "check":
                self.checked_revision = self.revision
                self.checked_valences = value["valences"]
                spin = value["spin_multiplicity"] or "未指定"
                self.status.set(f"请确认：{value['formula']}；电荷 {value['charge']}；H 数 {value['hydrogens']}；"
                    f"自由基电子 {value['radicals']}；多重度 {spin}；锚点 {value['anchors'] or '尚未指定'}。\n"
                    f"{value['smiles']}  ·  {value['stereochemistry']}")
            else:
                self._applied_revision = self.revision
                self.on_accept({**value, "automatic": self._automatic and not self._ketcher.want_3d})
                self._ketcher.want_3d = False
                if self._ketcher.enabled:
                    self._ketcher.epoch = self._input_epoch
                if not self.hosted:
                    self.close()
                    return
                self.status.set(f"已生成 {value['formula']} 的三维结构。")
            self._update_actions(saving_changed=operation == "save", save_error=error if operation == "save" else None)
        if self.busy:
            self._schedule_poll()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._ketcher.close()
        if self.poll_id is not None:
            self.timer_host.after_cancel(self.poll_id)
        if not self.hosted:
            self.window.destroy()
