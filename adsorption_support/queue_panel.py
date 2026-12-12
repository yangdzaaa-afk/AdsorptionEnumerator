"""Tk batch editor and status view; the generator always runs off the UI thread."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from .task_store import TaskStore, default_task_name, file_label, reuse_settings
from .tasks import load_queue_record, run_queue


STATUS_LABELS = {"pending": "待运行", "running": "运行中", "completed": "已完成",
                 "cancelled": "已停止并保留", "not_started": "未开始", "failed": "失败",
                 "no_valid_candidates": "零有效构型", "completed_with_errors": "完成，部分失败",
                 "fit_budget_exhausted": "拟合预算用尽", "backend_incomplete": "几何可用 · 后处理未完成"}


def make_pairs(molecules, surfaces, settings):
    """Build the visible Cartesian product without resolving or generating inputs."""
    molecules = [line.strip() for line in str(molecules).splitlines() if line.strip()]
    surfaces = [line.strip() for line in str(surfaces).splitlines() if line.strip()]
    if not molecules:
        raise ValueError("请每行填写一个分子输入。")
    surfaces = surfaces or [str(settings.get("poscar") or "").strip()]
    if not all(surfaces):
        raise ValueError("请选择至少一个基底 POSCAR。")
    missing = [name for name in surfaces if not Path(name).expanduser().is_file()]
    if missing:
        raise ValueError(f"找不到基底文件：{missing[0]}")
    pairs = []
    for surface in surfaces:
        for molecule in molecules:
            current = deepcopy(settings)
            current.update(poscar=surface, adsorbate=molecule)
            pairs.append({"adsorbate": molecule, "poscar": surface, "name": default_task_name(current)})
    return pairs


def retry_pair(item, corrected_input=None):
    """An edited failed input invalidates its molecular atom selections."""
    config = deepcopy(item["settings"])
    molecule = str(corrected_input or item["input"]).strip()
    if molecule != item["input"]:
        config = reuse_settings(config, change="molecule", value=molecule)
    return {"adsorbate": molecule, "poscar": item["poscar"], "settings": config}


def molecule_label(value):
    path = Path(value)
    return path.name if path.is_absolute() else value


class QueuePanel(ttk.Frame):
    def __init__(self, parent, settings, generate_callback, *, on_open_result=None, store=None,
                 embedded=False, can_start=None, on_running=None, settings_provider=None):
        super().__init__(parent, padding=12)
        self.settings = deepcopy(settings)
        self.generate_callback = generate_callback
        self.on_open_result = on_open_result
        self.store = store or TaskStore()
        self.embedded = embedded
        self.can_start = can_start
        self.on_running = on_running
        self.settings_provider = settings_provider
        self.single_item = None
        self.events = queue.SimpleQueue()
        self.cancel_event = threading.Event()
        self.worker = None
        self._running = False
        self.result = None
        self.items = {}
        self.pairs = []
        self._prepared_source = None
        self._closed = False
        self._closing = False
        self._after = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)
        ttk.Label(self, text="表面与分子配对", font=("TkDefaultFont", 12, "bold")).grid(row=0, column=0, sticky="w")
        inputs = ttk.Frame(self)
        inputs.grid(row=1, column=0, sticky="ew", pady=8)
        inputs.columnconfigure((0, 1), weight=1)
        ttk.Label(inputs, text="分子（每行一个）").grid(row=0, column=0, sticky="w")
        ttk.Label(inputs, text="基底（留空则沿用）").grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.molecules = tk.Text(inputs, height=4, width=12, wrap="none")
        self.molecules.grid(row=1, column=0, sticky="ew")
        self.molecules.insert("1.0", str(settings.get("adsorbate") or ""))
        self.surfaces = tk.Text(inputs, height=4, width=12, wrap="none")
        self.surfaces.grid(row=1, column=1, sticky="ew", padx=(10, 0))
        tools = ttk.Frame(self)
        tools.grid(row=2, column=0, sticky="ew")
        self.add_button = ttk.Button(tools, text="添加基底…", command=self._add_surfaces)
        self.add_button.pack(side="left")
        self.prepare_button = ttk.Button(tools, text="更新配对清单", command=self.prepare)
        self.prepare_button.pack(side="left", padx=6)
        self.status = tk.StringVar(self, value="请核对配对清单后运行。")
        from .guided_setup import _wrap
        _wrap(ttk.Label(self, textvariable=self.status, wraplength=320), minimum=120).grid(row=3, column=0, sticky="ew", pady=6)
        area = ttk.Frame(self)
        area.grid(row=4, column=0, sticky="nsew")
        area.columnconfigure(0, weight=1)
        area.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(area, columns=("number", "surface", "molecule", "status", "output"), show="headings", height=5)
        if embedded:
            self.tree.configure(displaycolumns=("number", "status", "surface", "molecule"))
        for name, label, width in (("number", "编号", 45), ("surface", "基底", 130), ("molecule", "分子输入", 140),
                                   ("status", "状态", 100), ("output", "输出位置", 270)):
            self.tree.heading(name, text=label)
            self.tree.column(name, width=width, minwidth=40, stretch=name == "output")
        if embedded:
            self.tree.heading("number", text="任务")
            self.tree.column("number", width=52)
            self.tree.column("status", width=110)
            self.tree.column("surface", width=92, minwidth=60, stretch=True)
            self.tree.column("molecule", width=108, minwidth=60, stretch=True)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(area, orient="vertical", command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(area, orient="horizontal", command=self.tree.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.tree.configure(yscrollcommand=scrollbar.set, xscrollcommand=horizontal.set)
        self.tree.bind("<<TreeviewSelect>>", self._selected)
        destination = ttk.Frame(self)
        destination.grid(row=5, column=0, sticky="ew", pady=4)
        destination.columnconfigure(1, weight=1)
        ttk.Label(destination, text="输出位置").grid(row=0, column=0, padx=(0, 6))
        self.destination = tk.StringVar(self)
        self.destination_entry = ttk.Entry(destination, textvariable=self.destination, state="readonly", width=18)
        self.destination_entry.grid(row=0, column=1, sticky="ew")
        self.error_text = tk.Text(self, height=2, width=1, wrap="word", state="disabled", font="TkDefaultFont")
        self.error_text.grid(row=6, column=0, sticky="ew", pady=(0, 4))
        self.error_text.grid_remove()
        self.correction = ttk.Frame(self)
        self.correction.grid(row=7, column=0, sticky="ew")
        self.correction.columnconfigure(1, weight=1)
        ttk.Label(self.correction, text="修正分子输入").grid(row=0, column=0, padx=(0, 6))
        self.corrected = tk.StringVar(self)
        self.correction_entry = ttk.Entry(self.correction, textvariable=self.corrected, width=18)
        self.correction_entry.grid(row=0, column=1, sticky="ew")
        actions = ttk.Frame(self)
        actions.grid(row=8, column=0, sticky="ew", pady=(8, 0))
        self.start_button = ttk.Button(actions, text="运行队列", command=self.start, style="Primary.TButton")
        self.start_button.grid(row=0, column=0, sticky="ew")
        self.stop_button = ttk.Button(actions, text="停止队列", command=self.stop, state="disabled")
        self.stop_button.grid(row=0, column=1, sticky="ew", padx=4)
        self.retry_button = ttk.Button(actions, text="重跑选中项", command=self.retry, state="disabled")
        self.retry_button.grid(row=1, column=0, sticky="ew", pady=4)
        self.open_button = ttk.Button(actions, text="打开选中结果", command=self.open_selected, state="disabled")
        self.open_button.grid(row=1, column=1, columnspan=2, sticky="w")
        self.prepare()
        self._after = self.after(60, self._poll)

    def _source(self):
        return self.molecules.get("1.0", "end-1c"), self.surfaces.get("1.0", "end-1c")

    def _add_surfaces(self):
        paths = filedialog.askopenfilenames(parent=self.winfo_toplevel(), title="选择多个基底 POSCAR / CONTCAR", filetypes=[("所有文件", "*")])
        if paths:
            current = self.surfaces.get("1.0", "end-1c").strip()
            self.surfaces.delete("1.0", "end")
            self.surfaces.insert("1.0", "\n".join(filter(None, (current, *paths))))
            self.prepare()

    def prepare(self):
        if self._running:
            return False
        if self.settings_provider is not None:
            self.settings = self.settings_provider()
        try:
            self.pairs = make_pairs(*self._source(), self.settings)
        except (ValueError, OSError) as error:
            self.pairs = []
            self._prepared_source = None
            self.status.set(str(error))
            return False
        self._prepared_source = self._source()
        self.result = None
        self.items = {}
        self.tree.delete(*self.tree.get_children())
        root = Path(self.settings.get("output") or "adsorption_output").expanduser()
        for index, item in enumerate(self.pairs, start=1):
            target = root / "<新队列>" / f"{index:03d}_{file_label(item['name'])}"
            self.tree.insert("", "end", iid=str(index), values=(index, Path(item["poscar"]).name,
                             molecule_label(item["adsorbate"]), "待运行", str(target)))
        self.show_single(self.single_item)
        self.status.set(f"共 {len(self.pairs)} 个表面－分子配对。核对清单后运行。")
        self._selected()
        return True

    def restore_record(self, path):
        try:
            self.result = load_queue_record(path)
        except (OSError, ValueError) as error:
            self.status.set(f"队列记录未能恢复。{error}")
            return
        self._update(self.result)
        self.status.set(f"已恢复队列 · {STATUS_LABELS[self.result['status']]}")

    def restore_selection(self, selection):
        if isinstance(selection, str) and self.tree.exists(selection):
            self.tree.selection_set(selection)
            self.tree.see(selection)
        self._selected()

    def start(self):
        if self._running:
            return
        if (self._prepared_source != self._source()
                or self.settings_provider is not None and self.settings_provider() != self.settings):
            self.prepare()
            return
        if self.pairs:
            self._run(self.pairs)

    def _run(self, pairs):
        if self.can_start is not None and not self.can_start():
            self.status.set("请等待当前任务完成或停止后再运行队列。")
            return
        self.cancel_event = threading.Event()
        self.result = None
        self._set_running(True)
        self.status.set("正在运行队列；每项结果独立保存。")
        settings = deepcopy(self.settings)

        def work():
            try:
                result = run_queue(pairs, settings, self.generate_callback,
                                   cancel_event=self.cancel_event,
                                   on_update=lambda value: self.events.put(("update", value)))
                self.events.put(("done", result))
            except Exception as error:
                self.events.put(("error", f"{type(error).__name__}: {error}"))

        self.worker = threading.Thread(target=work, daemon=True, name="adsorption-task-queue")
        self.worker.start()

    def _set_running(self, running):
        self._running = running
        if self.on_running is not None:
            self.on_running(running)
        for widget in (self.start_button, self.prepare_button, self.add_button):
            widget.configure(state="disabled" if running else "normal")
        for widget in (self.molecules, self.surfaces, self.correction_entry):
            widget.configure(state="disabled" if running else "normal")
        self.stop_button.configure(state="normal" if running else "disabled")
        self.retry_button.configure(state="disabled")

    def _update(self, value):
        selected = self.tree.selection()
        entries = value.get("items", [value])
        if "items" in value:
            self.tree.delete(*self.tree.get_children())
            self.items = {}
        for item in entries:
            index = str(item["index"])
            self.items[index] = item
            target = item.get("output") or item.get("settings", {}).get("output", "")
            values = (index, Path(item.get("poscar", "")).name, molecule_label(item.get("input", "")),
                      STATUS_LABELS.get(item["status"], item["status"]), str(target))
            if self.tree.exists(index):
                self.tree.item(index, values=values)
            else:
                self.tree.insert("", "end", iid=index, values=values)
        if "items" in value and entries:
            current = selected[0] if selected and self.tree.exists(selected[0]) else str(entries[0]["index"])
            self.tree.selection_set(current)
        self.show_single(self.single_item)

    def show_single(self, item):
        changed = self.single_item != item
        self.single_item = item
        if item is None:
            return
        index = str(item["index"])
        self.items[index] = item
        row = ("单项", Path(item["poscar"]).name, molecule_label(item["input"]),
               STATUS_LABELS.get(item["status"], item["status"]), item.get("output") or "")
        if self.tree.exists(index):
            self.tree.item(index, values=row)
        else:
            self.tree.insert("", 0, iid=index, values=row)
        if changed and self.tree.selection() == (index,):
            self._selected()

    def _poll(self):
        if self._closed:
            return
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "update":
                    self._update(value)
                else:
                    self._set_running(False)
                    if kind == "done":
                        self.result = value
                        for item in value["items"]:
                            if item.get("output"):
                                try:
                                    self.store.remember_run(item["output"], name=item["name"], settings=item["settings"])
                                except OSError:
                                    pass  # The queue.json remains the authoritative portable record.
                        self.status.set(STATUS_LABELS.get(value["status"], value["status"]))
                    else:
                        self.status.set(f"队列运行失败：{value}。已生成的目录仍保留。")
                    self._selected()
                    if self._closing:
                        self.close()
                        return
        except queue.Empty:
            pass
        self._after = self.after(60, self._poll)

    def _selected_item(self):
        selected = self.tree.selection()
        return self.items.get(selected[0]) if selected else None

    def _selected(self, _event=None):
        item = self._selected_item()
        busy = self._running
        retry = item is not None and item["status"] in {"failed", "no_valid_candidates", "cancelled", "not_started"}
        self.retry_button.configure(state="normal" if retry and not busy else "disabled")
        self.open_button.configure(state="normal" if item and item.get("output") and self.on_open_result else "disabled")
        item = item or {}
        target = item.get("output") or item.get("settings", self.settings).get("output") or "adsorption_output"
        self.destination.set(str(target))
        self.destination_entry.xview_moveto(1.0)
        if retry:
            self.corrected.set(item["input"])
            self.correction.grid()
        else:
            self.correction.grid_remove()
        if error := item.get("error"):
            self.error_text.configure(state="normal")
            self.error_text.delete("1.0", "end")
            self.error_text.insert("1.0", error)
            self.error_text.configure(state="disabled")
            self.error_text.grid()
        else:
            self.error_text.grid_remove()

    def retry(self):
        item = self._selected_item()
        if not self._running and item and item["status"] in {"failed", "no_valid_candidates", "cancelled", "not_started"}:
            self._run([retry_pair(item, self.corrected.get())])

    def open_selected(self):
        item = self._selected_item()
        if item and item.get("output") and self.on_open_result:
            self.on_open_result(item["output"])

    def stop(self):
        self.cancel_event.set()
        self.stop_button.configure(state="disabled")
        self.status.set("正在停止；已完成项和当前有效的部分结果都会保留。")

    def close(self):
        if self._closed:
            return
        if self._running:
            self._closing = True
            self.stop()
            return
        self._closed = True
        if self._after is not None:
            self.after_cancel(self._after)
            self._after = None
        if getattr(self, "embedded", False):
            self.destroy()
        else:
            self.winfo_toplevel().destroy()

    def destroy(self):
        """Cancel polling before Tk tears down the frame.

        ``Toplevel.destroy()`` also destroys child frames directly, so this
        path can bypass :meth:`close`.  Cancelling the scheduled poll keeps a
        late worker event from touching Tcl variables after the widget has
        already been removed (notably on macOS Tk).
        """
        if not getattr(self, "_closed", False):
            after_id = getattr(self, "_after", None)
            if after_id is not None:
                try:
                    self.after_cancel(after_id)
                except tk.TclError:
                    pass
                self._after = None
            self._closed = True
        super().destroy()


def open_queue(parent, settings, generate_callback, on_open_result=None):
    """Return the panel so the owner can keep a reference and coordinate closing."""
    window = tk.Toplevel(parent)
    window.title("中间体任务队列 · AdsorptionEnumerator")
    window.geometry("1000x640")
    window.minsize(760, 520)
    panel = QueuePanel(window, settings, generate_callback, on_open_result=on_open_result)
    panel.pack(fill="both", expand=True)
    window.protocol("WM_DELETE_WINDOW", panel.close)
    return panel
