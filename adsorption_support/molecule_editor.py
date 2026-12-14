"""Workstation 2D drawing with inline Ketcher and a lightweight basic canvas.

Chemistry validation, imports and 3D embedding run in a worker; the canvas
only edits a plain graph. The optional Ketcher component runs on local WebKit.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, font, ttk

from .sketch_geometry import BOND_LENGTH, fusion_target, ring_centers, template_offsets


TOOLS = (("画键", "绘制原子和键"), ("选择/移动", "框选或移动"), ("删除", "删除原子或键"), ("吸附锚点", "标记吸附锚点"))
BONDS = (("单键", "1"), ("双键", "2"), ("三键", "3"), ("芳香键", ""), ("实楔键", ""), ("虚楔键", ""))
RINGS = (("苯", "c1ccccc1"), ("吡啶", "n1ccccc1"), ("呋喃", "o1cccc1"),
         ("咪唑", "c1ncc[nH]1"), ("萘", "c1ccc2ccccc2c1"))
TOOL_PATHS = {
    "画键": (((3, 15), (15, 3), (18, 6), (6, 18), (3, 18), (3, 15)),),
    "选择/移动": (((4, 3), (4, 17), (8, 13), (11, 18), (14, 16), (11, 11), (17, 10), (4, 3)),),
    "删除": (((3, 12), (11, 4), (17, 10), (10, 17), (7, 17), (3, 12)), ((7, 8), (13, 14))),
    "吸附锚点": (((5, 10), (10, 5), (15, 10), (10, 15), (5, 10)),
             ((10, 2), (10, 5)), ((10, 15), (10, 18)), ((2, 10), (5, 10)), ((15, 10), (18, 10))),
    "单键": (((3, 10), (17, 10)),),
    "双键": (((3, 7), (17, 7)), ((3, 13), (17, 13))),
    "三键": (((3, 5), (17, 5)), ((3, 10), (17, 10)), ((3, 15), (17, 15))),
    "芳香键": (((3, 6), (17, 6)), ((3, 13), (6, 13)), ((9, 13), (11, 13)), ((14, 13), (17, 13))),
    "实楔键": (((3, 10), (17, 5), (17, 15), (3, 10)), ((6, 10), (17, 8)), ((6, 10), (17, 12))),
    "虚楔键": (((5, 9), (5, 11)), ((9, 8), (9, 12)), ((13, 6), (13, 14)), ((17, 4), (17, 16))),
    "缩小": (((4, 10), (16, 10)),),
    "放大": (((4, 10), (16, 10)), ((10, 4), (10, 16))),
    "适合画布": (((3, 8), (3, 3), (8, 3)), ((12, 3), (17, 3), (17, 8)),
                 ((17, 12), (17, 17), (12, 17)), ((8, 17), (3, 17), (3, 12))),
}


def ring_icon(size, radius=8):
    return tuple((10 + radius * math.sin(2 * math.pi * index / size),
                  10 - radius * math.cos(2 * math.pi * index / size)) for index in range(size + 1))


TOOL_PATHS.update({f"{size} 元环": (ring_icon(size),) for size in range(3, 9)})
TOOL_PATHS["苯"] = (ring_icon(6), ring_icon(16, radius=4))


def _chemistry(name, *args, **kwargs):
    from . import drawing_chemistry
    return getattr(drawing_chemistry, name)(*args, **kwargs)


class MoleculeEditor:
    def __init__(self, parent, directory, on_accept, source="", seed=61453, *, host=None, sidebars=None,
                 on_state=None):
        self.hosted = host is not None
        self.window = host if self.hosted else tk.Toplevel(parent)
        if not self.hosted:
            self.window.title("绘制吸附分子或中间体")
            self.window.geometry("940x710")
            self.window.minsize(760, 610)
        self.directory, self.on_accept, self.seed = directory, on_accept, seed
        self.source_text = lambda: source
        self.on_state = on_state
        self.drawing = {"atoms": [], "bonds": [], "anchors": []}
        self.history, self.future = [], []
        self.selected = self.drag_origin = None
        self.selected_atoms = set()
        self.revision = 0
        self._applied_revision = 0
        self.checked_revision = None
        self.checked_valences = []
        self.events = queue.Queue()
        self._input_epoch = 0
        # A superseded worker still finishes before the editor starts new work.
        self.busy = self.closed = False
        self.pending_operation = None
        self.zoom = 1.0
        self.template = self.template_name = None
        self.sketch_text = tk.StringVar(self.window, value="空白画布")
        self._display_orders, self._ring_centers = [], {}
        self._summary_timer = self._summary_worker = self._summary_revision = None
        self._summary_events = queue.Queue()
        self.ring_error = ""
        self.pointer = None
        self.tool = tk.StringVar(self.window, value="画键")
        self.element = tk.StringVar(self.window, value="C")
        self.order = tk.StringVar(self.window, value="单键")
        self.charge = tk.StringVar(self.window, value="0")
        self.radicals = tk.StringVar(self.window, value="0")
        self.hydrogens = tk.StringVar(self.window, value="自动")
        self.multiplicity = tk.StringVar(self.window)
        self.import_text = tk.StringVar(self.window)
        self.status = tk.StringVar(self.window, value="点击添加原子，拖动画键。")
        if not sidebars:
            left = ttk.Frame(self.window, padding=(8, 8, 0, 8))
            right = ttk.Frame(self.window, padding=(0, 8, 8, 8))
            left.pack(side="left", fill="y")
            right.pack(side="right", fill="y")
        else:
            left, right = sidebars
        box = ttk.Frame(self.window, padding=8)
        box.pack(fill="both", expand=True)
        self.build_tools(box)
        palette = ttk.LabelFrame(left, text="绘图元素", padding=6)
        palette.pack(fill="x", pady=(4, 6))
        for col in range(3):
            palette.columnconfigure(col, weight=1, uniform="element")
        for index, symbol in enumerate(("C", "N", "O", "S", "H", "P")):
            button = ttk.Button(palette, text=symbol, width=3, style="Tool.TButton",
                                command=lambda value=symbol: self.choose_element(value))
            button.grid(row=1 + index // 3, column=index % 3, sticky="ew", padx=2, pady=2)
            self.element_buttons[symbol] = button
        elements = ttk.Combobox(palette, textvariable=self.element, values=("F", "Cl", "Br", "I", "B", "Si"), width=6)
        elements.grid(row=3, column=0, columnspan=3, sticky="ew", padx=2, pady=(4, 0))
        elements.bind("<<ComboboxSelected>>", lambda _: self.choose_element(self.element.get()))
        elements.bind("<Return>", lambda _: self.choose_element(self.element.get()))
        sketch = ttk.LabelFrame(right, text="二维画布", padding=8)
        sketch.pack(fill="x", pady=(0, 6))
        self.sketch_label = ttk.Label(sketch, textvariable=self.sketch_text, justify="left", wraplength=175)
        self.sketch_label.pack(fill="x")
        sketch.bind("<Configure>", lambda e: self.sketch_label.configure(wraplength=max(100, e.width - 20)))
        props = ttk.LabelFrame(right, text="选中原子", padding=8)
        props.pack(fill="x", pady=(4, 8))
        self.atom_status = tk.StringVar(self.window, value="从画布选择原子")
        ttk.Label(props, textvariable=self.atom_status).grid(row=0, column=0, columnspan=2, sticky="w")
        self.property_atom = None
        self.property_fields = []
        for row, (title, variable, values) in enumerate((
            ("电荷", self.charge, ("-2", "-1", "0", "1", "2")),
            ("自由基电子", self.radicals, ("0", "1", "2")),
            ("显式氢", self.hydrogens, ("自动", "0", "1", "2", "3", "4"))), 1):
            ttk.Label(props, text=title).grid(row=row, column=0, sticky="w", padx=(0, 6), pady=2)
            field = ttk.Combobox(props, textvariable=variable, values=values, width=5, state="disabled")
            field.grid(row=row, column=1, sticky="w")
            for event in ("<<ComboboxSelected>>", "<Return>", "<FocusOut>"):
                field.bind(event, self.apply_atom)
            self.property_fields.append(field)
        spin = ttk.Frame(right, padding=(8, 0))
        self._drawing_left, self._drawing_right, self._drawing_spin = left, right, spin
        spin.pack(fill="x", pady=(0, 8))
        ttk.Label(spin, text="绘图自旋多重度").pack(side="left", padx=(0, 6))
        self.multiplicity_entry = ttk.Entry(spin, textvariable=self.multiplicity, width=5)
        self.multiplicity_entry.pack(side="left")
        from .desktop_workbench import hint
        hint(self.multiplicity_entry, "正整数。留空时沿用分子来源信息。")
        drawing_area = ttk.Frame(box)
        self.canvas = tk.Canvas(drawing_area, background="white", highlightthickness=1,
                                highlightbackground="#CBD5E1", takefocus=True,
                                scrollregion=(-12000, -12000, 12000, 12000), confine=False)
        self.canvas.xview_moveto(0.5)
        self.canvas.yview_moveto(0.5)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<KeyPress>", self.key)
        self.canvas.bind("<KeyRelease-space>", lambda _: setattr(self, "pan_mode", False))
        self.canvas.bind("<FocusOut>", lambda _: setattr(self, "pan_mode", False))
        self.canvas.bind("<Motion>", self.pointer_moved)
        self.canvas.bind("<Leave>", self.pointer_left)
        self.canvas.bind("<MouseWheel>", self.wheel_zoom)
        self.canvas.bind("<Button-4>", lambda event: self.wheel_zoom(event, 1))
        self.canvas.bind("<Button-5>", lambda event: self.wheel_zoom(event, -1))
        for event in ("<Button-3>", "<Control-Button-1>"):
            self.canvas.bind(event, self.context_menu)
        self.pan_mode = False
        self.hover_atom = None
        self.gesture = None
        imports = ttk.LabelFrame(left, text="导入到画布", padding=6)
        imports.pack(fill="x", pady=(4, 6))
        ttk.Label(imports, text="SMILES 或 MOL / SDF").pack(anchor="w")
        entry = ttk.Entry(imports, textvariable=self.import_text, width=16)
        entry.pack(fill="x", pady=4)
        entry.bind("<Return>", lambda _: self.import_graph(self.import_text.get()))
        imported = ttk.Frame(imports)
        imported.pack(fill="x")
        ttk.Button(imported, text="导入", command=lambda: self.import_graph(self.import_text.get())).pack(side="left")
        ttk.Button(imported, text="选文件…", command=self.browse).pack(side="left", padx=(4, 0))
        self._build_status(drawing_area)
        if not self.hosted:
            self.check_button = ttk.Button(right, text="核对化学身份", command=self.check, state="disabled")
            self.check_button.pack(anchor="w", pady=(4, 4))
            self.accept_button = ttk.Button(right, style="Primary.TButton", text="生成三维并使用", command=self.accept, state="disabled")
            self.accept_button.pack(anchor="w")
            self.window.protocol("WM_DELETE_WINDOW", self.close)
        drawing_area.pack(fill="both", expand=True)
        self.canvas.pack(fill="both", expand=True)
        self.timer_host = parent
        self.poll_id = None
        for variable in (self.tool, self.order, self.element):
            variable.trace_add("write", self.refresh_tools)
        self.multiplicity.trace_add("write", self._edit_multiplicity)
        self._drawing_side_widgets = tuple(w for p in (left, right) for w in p.winfo_children() if w is not spin)
        from .ketcher_panel import KetcherPanel
        self._ketcher = KetcherPanel(self)
        self.canvas.bind("<Map>", lambda _event: self._ketcher.workspace(self._ketcher.visible), add=True)
        from .desktop_workbench import PALETTES
        background, panel, ink, muted, border, accent, selected = PALETTES["light"]
        self.recolor(dict(background=background, panel=panel, ink=ink, muted=muted,
                          border=border, accent=accent, selected=selected))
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

    def build_tools(self, box):
        from .desktop_workbench import button_row_layout, hint

        self.tool_buttons, self.bond_buttons, self.element_buttons, self.ring_buttons = {}, {}, {}, {}
        self.icon_buttons = {}
        row = ttk.Frame(box)
        row.pack(fill="x")

        def arrange_groups(container, first, second):
            first.grid(row=0, column=0, sticky="w")
            second.grid(row=1, column=0, sticky="w")
            stacked = True

            def arrange(event):
                nonlocal stacked
                gap = 8
                narrow = event.width < first.winfo_reqwidth() + second.winfo_reqwidth() + gap
                if narrow != stacked:
                    stacked = narrow
                    second.grid_configure(row=1 if stacked else 0, column=0 if stacked else 1,
                                          padx=(0, 0) if stacked else (gap, 0))

            container.bind("<Configure>", arrange)

        def icon(parent, name, help_text, command):
            button = ttk.Button(parent, text=name, style="Tool.TButton", command=command)
            button.pack(side="left", padx=(0, 2))
            hint(button, help_text)
            self.icon_buttons[name] = button
            return button

        drawing_tools, bond_tools = ttk.Frame(row), ttk.Frame(row)
        for name, help_text in TOOLS:
            self.tool_buttons[name] = icon(drawing_tools, name, help_text, lambda value=name: self.choose_tool(value))
        for name, key in BONDS:
            help_text = f"{name} ({key})" if key else name
            self.bond_buttons[name] = icon(bond_tools, name, help_text, lambda value=name: self.choose_bond(value))
        arrange_groups(row, drawing_tools, bond_tools)

        rings = ttk.Frame(box)
        self._basic_tool_rows = (row, rings)
        rings.pack(fill="x", pady=(2, 5))
        for size in range(3, 9):
            label = f"{size} 元环"
            smiles = "C1" + "C" * (size - 1) + "1"
            button = ttk.Button(rings, text=str(size), style="Tool.TButton",
                                command=lambda graph=smiles, title=label: self.insert_template(graph, title))
            hint(button, label)
            self.ring_buttons[label] = button
            self.icon_buttons[label] = button
        label, smiles = RINGS[0]
        benzene = ttk.Button(rings, text="苯环", style="Tool.TButton", command=lambda: self.insert_template(smiles, label))
        hint(benzene, "先点空白处画苯环，再点高亮的外侧边并环。Esc 退出。")
        self.ring_buttons[label] = benzene
        self.icon_buttons[label] = benzene
        templates = ttk.Menubutton(rings, text="杂环与稠环", width=0)
        menu = tk.Menu(templates, tearoff=False)
        for title, graph in RINGS[1:]:
            menu.add_command(label=title, command=lambda value=graph, name=title: self.insert_template(value, name))
        templates.configure(menu=menu)
        arrange_rings = button_row_layout(rings, (benzene, *list(self.ring_buttons.values())[:-1], templates), gap=2)
        rings.bind("<Configure>", lambda event: arrange_rings(event.width))

        view = ttk.Frame(box)
        view.pack(side="bottom", fill="x", pady=(3, 0))
        icon(view, "适合画布", "适合画布", self.fit_view)
        icon(view, "缩小", "缩小画布", lambda: self.zoom_canvas(1 / 1.2))
        icon(view, "放大", "放大画布", lambda: self.zoom_canvas(1.2))
        self.zoom_text = tk.StringVar(self.window, value="100%")
        ttk.Label(view, textvariable=self.zoom_text).pack(side="left", padx=3)
        self.ketcher_button = ttk.Button(view, text="Ketcher 绘图", command=self.open_ketcher)
        self.ketcher_button.pack(side="left", padx=(10, 0))
        hint(self.ketcher_button, "模板库、并环、立体键、整理与旋转。首次下载约 13 MB，之后离线使用。")
        ttk.Button(view, text="自动排版", command=self.layout).pack(side="right")
        self._basic_view_buttons = tuple(w for w in view.winfo_children() if w is not self.ketcher_button)
        ttk.Button(view, text="基础画布", command=self.show_basic_drawing).pack(side="left", padx=4)
        ttk.Button(view, text="恢复绘图…", command=self.restore_ketcher_draft).pack(side="left")

    def choose_element(self, symbol):
        if not self.busy:
            self.element.set(symbol)
            self.choose_tool("画键")

    def choose_tool(self, name):
        if not self.busy:
            if self.gesture is not None:
                self.cancel_gesture()
            if self.tool.get() == "环模板" and name != "环模板":
                self.status.set("已退出并环，当前工具为" + name + "。")
            self.tool.set(name)
            self.canvas.focus_set()

    def choose_bond(self, name):
        if not self.busy:
            self.order.set(name)
            self.choose_tool("画键")

    def refresh_tools(self, *_args):
        for buttons, selected in (
            (self.tool_buttons, self.tool.get()),
            (self.bond_buttons, self.order.get() if self.tool.get() == "画键" else None),
            (self.element_buttons, self.element.get() if self.tool.get() == "画键" else None),
            (self.ring_buttons, self.template_name if self.tool.get() == "环模板" else None),
        ):
            for name, button in buttons.items():
                button.state(("selected",) if name == selected else ("!selected",))
        self.draw_hover()

    def load_source(self, source):
        if not source:
            return
        sidecar = Path(source).with_suffix(".drawing.json")
        try:
            self.restore(json.loads(sidecar.read_text(encoding="utf-8"))["drawing"], applied=True)
        except (OSError, ValueError, KeyError):
            if source.startswith("smiles:") or Path(source).suffix.lower() in {".mol", ".sdf"}:
                self.work("load", lambda: _chemistry("drawing_from_source", source))

    def restore(self, drawing, *, applied=False, summary=None):
        self.drawing = deepcopy(drawing)
        value = drawing.get("spin_multiplicity")
        self.multiplicity.set("" if value is None else str(value))
        self.selected = None
        self.selected_atoms.clear()
        self.hover_atom = None
        self._refresh_atom_properties()
        self.changed(applied=applied, summary=summary)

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
        if hasattr(self, "_ketcher"):
            self._ketcher.spin(value)

    def checkpoint(self):
        self.history.append(deepcopy(self.drawing))
        self.history = self.history[-100:]
        self.future.clear()

    def changed(self, *, applied=False, summary=None):
        self.revision += 1
        if applied:
            self._applied_revision = self.revision
        self.checked_revision = None
        self.checked_valences = []
        self._queue_summary(summary)
        if not self.drawing["atoms"]:
            self.status.set("点击添加原子，拖动画键。")
        elif applied:
            self.status.set("已载入当前吸附物的绘图。")
        else:
            self.status.set("绘图已修改，请核对化学身份。")
        self.redraw()
        self._update_actions()

    def _queue_summary(self, summary=None):
        """Debounce chemical feedback separately from explicit validation and acceptance."""
        self._display_orders, self._ring_centers = [], {}
        size = len(self.drawing["atoms"])
        if self._summary_worker is None and self._summary_timer is not None:
            self.timer_host.after_cancel(self._summary_timer)
            self._summary_timer = None
        if summary is not None:
            self._show_summary(summary)
            return
        self.sketch_text.set(f"核对中 · {size} 个原子" if size else "空白画布")
        if self._summary_worker is not None or self.closed:
            return
        self._summary_timer = self.timer_host.after(75, self._start_summary) if size else None

    def _start_summary(self):
        self._summary_timer = None
        if self.closed or not self.drawing["atoms"]:
            return
        if self.gesture:
            self._summary_timer = self.timer_host.after(75, self._start_summary)
            return
        snapshot, revision, events = deepcopy(self.drawing), self.revision, self._summary_events

        def calculate():
            try:
                result = _chemistry("sketch_summary", snapshot)
            except Exception:
                # An unfinished ring may not be chemically valid yet. Leave
                # detailed diagnostics to the user's explicit check action.
                result = None
            events.put((revision, result))

        self._summary_worker = threading.Thread(target=calculate, name="sketch-summary", daemon=True)
        self._summary_worker.start()
        self._summary_timer = self.timer_host.after(25, self._finish_summary)

    def _finish_summary(self):
        if self.closed:
            return
        if self.gesture or self._summary_events.empty():
            self._summary_timer = self.timer_host.after(25, self._finish_summary)
            return
        self._summary_timer = self._summary_worker = None
        revision, result = self._summary_events.get_nowait()
        if revision != self.revision:
            if self._summary_revision != self.revision:
                self._queue_summary()
            return
        self._show_summary(result)
        self.redraw()

    def _show_summary(self, result):
        self._summary_revision = self.revision
        if result:
            self._display_orders = result["display_orders"]
            self._ring_centers = ring_centers(self.drawing, result["ring_atoms"])
            detail = f"{result['formula']}  ·  电荷 {result['charge']}"
            if result["fragments"] > 1:
                detail += f"\n{result['fragments']} 个分离片段，请连接"
        else:
            detail = f"{len(self.drawing['atoms'])} 个原子 · 待核对连接与价态"
        self.sketch_text.set(detail + ("\n草稿未应用" if self.has_draft else "\n已载入的绘图"))

    def atom_at(self, x, y):
        hits = [(math.hypot(a["x"] - x, a["y"] - y), i) for i, a in enumerate(self.drawing["atoms"])]
        return min(hits)[1] if hits and min(hits)[0] * self.zoom < 16 else None

    def bond_at(self, x, y):
        hits = []
        for index, bond in enumerate(self.drawing["bonds"]):
            a, b = (self.drawing["atoms"][bond[key]] for key in ("i", "j"))
            dx, dy = b["x"] - a["x"], b["y"] - a["y"]
            t = max(0, min(1, ((x - a["x"]) * dx + (y - a["y"]) * dy) / max(1, dx * dx + dy * dy)))
            if .12 <= t <= .88:
                distance = math.hypot(a["x"] + t * dx - x, a["y"] + t * dy - y)
                hits.append((distance, index))
        return min(hits)[1] if hits and min(hits)[0] * self.zoom < 9 else None

    def new_atom(self, x, y):
        self.drawing["atoms"].append({"symbol": self.element.get().strip(), "x": x, "y": y,
            "charge": 0, "radicals": 0, "hydrogens": -1})
        return len(self.drawing["atoms"]) - 1

    def bond_values(self):
        return {"order": {"双键": 2, "三键": 3, "芳香键": 1.5}.get(self.order.get(), 1),
                "bond_stereo": "STEREONONE", "stereo_atoms": [],
                "stereo": {"实楔键": "wedge", "虚楔键": "dash"}.get(self.order.get())}

    def pointer_moved(self, event):
        self.pointer = self.graph_point(event.x, event.y)
        self.hover_atom = self.atom_at(*self.pointer)
        self.draw_hover()

    def pointer_left(self, _event):
        self.pointer = self.hover_atom = None
        self.canvas.delete("hover")

    def draw_hover(self):
        self.canvas.delete("hover")
        if self.pointer is None or self.busy or self.gesture not in (None, "ring") or self.pan_mode:
            return
        if self.tool.get() == "环模板" and self.template is not None:
            proposal = self.ring_placement(*self.pointer)
            if proposal is None:
                x, y = self.screen_point(*self.pointer)
                for d in (-7, 7):
                    self.canvas.create_line(x - 7, y - d, x + 7, y + d, fill=self.invalid_ink,
                                            width=2, tags=("hover", "ring_blocked"))
                self._ring_hint(self.ring_error, self.invalid_ink)
            else:
                self._draw_ring_preview(*proposal)
        elif self.hover_atom is not None and self.hover_atom < len(self.drawing["atoms"]):
            atom = self.drawing["atoms"][self.hover_atom]
            x, y = self.screen_point(atom["x"], atom["y"])
            self.canvas.create_oval(x - 16, y - 16, x + 16, y + 16, outline=self.accent, dash=(3, 2), tags="hover")
        elif (bond_index := self.bond_at(*self.pointer)) is not None:
            bond = self.drawing["bonds"][bond_index]
            a, b = (self.drawing["atoms"][bond[key]] for key in ("i", "j"))
            start, end = self.screen_point(a["x"], a["y"]), self.screen_point(b["x"], b["y"])
            self.canvas.create_line(*start, *end, dash=(3, 3), fill=self.accent, width=3, tags="hover")

    def _ring_hint(self, message, color):
        """Keep feedback inside the viewport without resizing the canvas under the pointer."""
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        left, top = self.canvas.canvasx(0), self.canvas.canvasy(0)
        lower = self.pointer[1] * self.zoom < top + min(height / 2, 70)
        text = self.canvas.create_text(left + 11, top + (height - 11 if lower else 11),
            anchor="sw" if lower else "nw", text=message, width=max(80, width - 22),
            fill=color, font="TkDefaultFont", tags=("hover", "ring_hint"))
        x0, y0, x1, y1 = self.canvas.bbox(text)
        mask = self.canvas.create_rectangle(x0-4, y0-3, x1+4, y1+3, fill=self.canvas.cget("background"),
                                            outline="", tags="hover")
        self.canvas.tag_lower(mask, text)

    def _draw_ring_preview(self, points, shared):
        screen = [self.screen_point(*p) for p in points]
        color = self.accent if shared or not self.drawing["atoms"] else self.muted
        if shared and len(points) == len(self.template["bonds"]):
            patch = self.canvas.create_polygon(*screen, fill=self.tint, outline="", tags="hover")
            self.canvas.tag_lower(patch)
        if self.template_name == "苯":
            cx, cy = (sum(axis) / len(screen) for axis in zip(*screen))
            radius = math.dist((cx, cy), screen[0]) * .52
            self.canvas.create_oval(cx-radius, cy-radius, cx+radius, cy+radius, outline=color,
                                    dash=(4, 3), width=2, tags=("hover", "ring_aromatic"))
        for bond in self.template["bonds"]:
            i, j = bond["i"], bond["j"]
            if i in shared and j in shared:
                self.canvas.create_line(*screen[i], *screen[j], fill=color, width=5, capstyle="round",
                                        tags=("hover", "fusion_edge"))
            else:
                self.canvas.create_line(*screen[i], *screen[j], dash=(5, 3), fill=color, width=2,
                                        tags=("hover", "ring_preview"))
        for index, atom in enumerate(self.template["atoms"]):
            x, y = screen[index]
            if atom["symbol"] != "C":
                self.canvas.create_text(x, y, text=atom["symbol"], fill=color, tags="hover")
        if shared:
            a, b = sorted(i + 1 for i in shared.values())
            self._ring_hint(f"并环  ·  共用 #{a}–#{b}  ·  新增 {len(points) - 2} 个原子", color)
        elif self.drawing["atoms"]:
            self._ring_hint("单独放置，未连接。移近已有边可并环。", color)

    def active_atoms(self):
        return self.selected_atoms or ({self.selected} if self.selected is not None else set())

    def select(self, indices, primary=None):
        self.selected_atoms = set(indices)
        self.selected = primary if primary in self.selected_atoms else min(self.selected_atoms, default=None)
        if self.selected is not None:
            self.element.set(self.drawing["atoms"][self.selected]["symbol"])
        self._refresh_atom_properties()
        self.redraw()

    def _refresh_atom_properties(self):
        self.property_atom = self.selected if len(self.active_atoms()) == 1 else None
        for field in self.property_fields:
            field.configure(state="normal" if self.property_atom is not None and not self.busy else "disabled")
        if self.selected is None:
            self.atom_status.set("从画布选择原子")
            for variable in (self.charge, self.radicals, self.hydrogens):
                variable.set("")
        elif len(self.selected_atoms) > 1:
            self.atom_status.set(f"已选 {len(self.selected_atoms)} 个原子")
            for variable in (self.charge, self.radicals, self.hydrogens):
                variable.set("")
        else:
            record = self.drawing["atoms"][self.selected]
            valence = f"  ·  价态 {self.checked_valences[self.selected]}" if self.selected < len(self.checked_valences) else ""
            self.atom_status.set(f"{record['symbol']}  #{self.selected + 1}  ·  已选 {len(self.selected_atoms)}{valence}")
            for variable, key, default in ((self.charge, "charge", 0), (self.radicals, "radicals", 0),
                                           (self.hydrogens, "hydrogens", -1)):
                value = record.get(key, default)
                variable.set("自动" if key == "hydrogens" and value == -1 else str(value))

    def key(self, event):
        symbol = event.keysym.upper()
        command = bool(event.state & (0x0004 | (0x0008 if self.window.tk.call("tk", "windowingsystem") == "aqua" else 0)))
        if command and symbol in {"A", "C", "V", "Z", "Y"}:
            if self.busy:
                return "break"
            if symbol == "A":
                self.select(range(len(self.drawing["atoms"])))
            elif symbol == "C":
                self.copy_selection()
            elif symbol == "V":
                self.paste()
            elif symbol == "Y" or (symbol == "Z" and event.state & 1):
                self.redo()
            else:
                self.undo()
            return "break"
        if event.state & (0x0004 | 0x0008 | 0x0080):
            return None
        if self.busy:
            return "break"
        if symbol == "ESCAPE":
            self.cancel_gesture()
        elif symbol == "SPACE":
            self.pan_mode = True
        elif symbol in {"DELETE", "BACKSPACE"}:
            self.delete_selected()
        elif symbol in {"C", "N", "O", "S", "H", "P"}:
            self.replace_element(symbol)
        elif symbol in {"1", "2", "3"}:
            self.choose_bond({"1": "单键", "2": "双键", "3": "三键"}[symbol])
        else:
            return None
        return "break"

    def replace_element(self, symbol):
        self.element.set(symbol)
        index = self.hover_atom if self.hover_atom is not None else self.selected
        if index is not None and not self.busy:
            record = self.drawing["atoms"][index]
            if record["symbol"] != symbol:
                self.checkpoint()
                record["symbol"] = symbol
                self.changed()
                self.select({index}, index)

    def press(self, event):
        if self.busy:
            return
        self.canvas.focus_set()
        x, y = self.graph_point(event.x, event.y)
        atom = self.atom_at(x, y)
        tool = self.tool.get()
        self.drag_origin = (x, y)
        self.gesture = None
        if self.pan_mode:
            self.gesture = "pan"
            self.canvas.scan_mark(event.x, event.y)
            return
        if tool == "环模板":
            self.gesture = "ring"
            self.pointer_moved(event)
            return
        if tool == "删除":
            if atom is not None:
                self.select({atom}, atom)
                self.delete_selected()
            elif (bond := self.bond_at(x, y)) is not None:
                self.checkpoint()
                del self.drawing["bonds"][bond]
                self.changed()
            return
        if tool == "吸附锚点":
            if atom is not None:
                self.checkpoint()
                anchors = self.drawing["anchors"]
                anchors.remove(atom) if atom in anchors else anchors.append(atom)
                self.changed()
            return
        if tool == "选择/移动":
            self.gesture = "move" if atom is not None else "box"
            self.additive_selection = bool(getattr(event, "state", 0) & 1)
            selection = self.active_atoms().copy()
            if atom is None:
                self.select(selection if self.additive_selection else ())
            elif self.additive_selection:
                self.select(selection ^ {atom}, atom)
            elif atom not in selection:
                self.select({atom}, atom)
            if self.gesture == "move":
                self.gesture_drawing = deepcopy(self.drawing)
            return
        self.gesture_drawing = deepcopy(self.drawing)
        self.gesture = "bond"
        if atom is None:
            bond = self.bond_at(x, y)
            if bond is not None:
                self.checkpoint()
                self.drawing["bonds"][bond].update(self.bond_values())
                self.gesture = None
                self.changed()
                return
            try:
                atom = self.new_atom(x, y)
            except (TypeError, ValueError):
                self.status.set("请检查元素、电荷、自由基数和显式氢数。")
                self.gesture = None
                return
        self.selected = atom
        self.selected_atoms = {atom}
        self.redraw()

    def bond_end(self, x, y):
        target = self.atom_at(x, y)
        if target is not None:
            return target, x, y
        atom = self.drawing["atoms"][self.selected]
        angle = math.atan2(y - atom["y"], x - atom["x"])
        angle = round(angle / (math.pi / 6)) * (math.pi / 6)
        x = atom["x"] + BOND_LENGTH * math.cos(angle)
        y = atom["y"] + BOND_LENGTH * math.sin(angle)
        return self.atom_at(x, y), x, y

    def move(self, event):
        if self.busy or self.gesture is None:
            return
        if self.gesture == "pan":
            self.canvas.scan_dragto(event.x, event.y, gain=1)
            return
        if self.gesture == "ring":
            self.pointer_moved(event)
            return
        x, y = self.graph_point(event.x, event.y)
        ox, oy = self.drag_origin
        if self.gesture == "move":
            for index in self.active_atoms():
                atom = self.gesture_drawing["atoms"][index]
                self.drawing["atoms"][index].update(x=atom["x"] + x - ox, y=atom["y"] + y - oy)
            self.redraw()
            return
        self.canvas.delete("rubber")
        self.canvas.delete("hover")
        if self.gesture == "box":
            self.canvas.create_rectangle(*self.screen_point(ox, oy), *self.screen_point(x, y),
                                         outline=self.accent, dash=(4, 3), tags="rubber")
        elif self.gesture == "bond":
            target, x, y = self.bond_end(x, y)
            if target is not None:
                x, y = self.drawing["atoms"][target]["x"], self.drawing["atoms"][target]["y"]
            atom = self.drawing["atoms"][self.selected]
            self.canvas.create_line(*self.screen_point(atom["x"], atom["y"]), *self.screen_point(x, y),
                                    fill=self.accent, tags="rubber", dash=(4, 3))

    def release(self, event):
        gesture = self.gesture
        if gesture in (None, "pan") or self.busy:
            self.gesture = None
            return
        x, y = self.graph_point(event.x, event.y)
        if gesture == "ring":
            if 0 <= event.x < self.canvas.winfo_width() and 0 <= event.y < self.canvas.winfo_height():
                self.place_template(x, y)
            else:
                self.pointer_left(event)
                self.status.set("已取消放置，画布未改变。")
            self.gesture = None
            return
        self.gesture = None
        ox, oy = self.drag_origin
        if gesture == "box":
            xmin, xmax = sorted((ox, x))
            ymin, ymax = sorted((oy, y))
            indices = {index for index, atom in enumerate(self.drawing["atoms"])
                       if xmin <= atom["x"] <= xmax and ymin <= atom["y"] <= ymax}
            self.select(indices | self.active_atoms() if self.additive_selection else indices)
            return
        if gesture == "bond" and math.hypot(x - ox, y - oy) * self.zoom > 15:
            other, x, y = self.bond_end(x, y)
            if other is None:
                other = self.new_atom(x, y)
            if other != self.selected:
                pair = {other, self.selected}
                existing = next((b for b in self.drawing["bonds"] if {b["i"], b["j"]} == pair), None)
                if existing is None:
                    self.drawing["bonds"].append({"i": self.selected, "j": other, **self.bond_values()})
                else:
                    existing.update(self.bond_values())
        if self.drawing != self.gesture_drawing:
            current = self.drawing
            self.drawing = self.gesture_drawing
            self.checkpoint()
            self.drawing = current
            self.changed()
        else:
            self.redraw()
        if gesture == "bond":
            self._refresh_atom_properties()

    def cancel_gesture(self):
        if self.gesture in {"move", "bond"}:
            self.drawing = self.gesture_drawing
        self.gesture = self.drag_origin = None
        if self.tool.get() == "环模板":
            self.pointer = self.hover_atom = None
            self.tool.set("画键")
            self.status.set("已退出并环，拖动可画键。")
        self.select(())

    def apply_atom(self, _event=None):
        if self.property_atom is None or self.property_atom != self.selected or self.busy:
            return
        try:
            charge, radicals = int(self.charge.get()), int(self.radicals.get())
            hydrogens = -1 if self.hydrogens.get() == "自动" else int(self.hydrogens.get())
            if not 0 <= radicals <= 8 or not -1 <= hydrogens <= 8:
                raise ValueError
        except ValueError:
            self.status.set("请输入整数电荷、0–8 个自由基电子及显式氢数。")
            return
        record = self.drawing["atoms"][self.property_atom]
        changes = {"charge": charge, "radicals": radicals, "hydrogens": hydrogens}
        if all(record.get(key, -1 if key == "hydrogens" else 0) == value for key, value in changes.items()):
            return
        self.checkpoint()
        record.update(changes)
        self.changed()
        self._refresh_atom_properties()

    def delete_selected(self):
        indices = self.active_atoms()
        if indices and not self.busy:
            self.checkpoint()
            remaining = set(range(len(self.drawing["atoms"]))) - indices
            drawing = self.graph_subset(remaining)
            if remaining and "spin_multiplicity" in self.drawing:
                drawing["spin_multiplicity"] = self.drawing["spin_multiplicity"]
            self.restore(drawing)

    def graph_subset(self, indices):
        mapping = {old: new for new, old in enumerate(sorted(indices))}
        atoms = [deepcopy(self.drawing["atoms"][index]) for index in mapping]
        bonds = []
        for source in self.drawing["bonds"]:
            if not {source["i"], source["j"]} <= indices:
                continue
            bond = {**source, "i": mapping[source["i"]], "j": mapping[source["j"]]}
            stereo = source.get("stereo_atoms", [])
            if all(index in mapping for index in stereo):
                bond["stereo_atoms"] = [mapping[index] for index in stereo]
            else:
                bond.update(bond_stereo="STEREONONE", stereo_atoms=[])
            bonds.append(bond)
        subset = {"atoms": atoms, "bonds": bonds,
                  "anchors": [mapping[index] for index in self.drawing["anchors"] if index in mapping]}
        if len(atoms) == len(self.drawing["atoms"]) and "spin_multiplicity" in self.drawing:
            subset["spin_multiplicity"] = self.drawing["spin_multiplicity"]
        return subset

    def copy_selection(self, *, smiles=False):
        if self.active_atoms():
            drawing = self.graph_subset(self.active_atoms())
            self.work("copy", lambda: _chemistry("drawing_to_clipboard", drawing, smiles=smiles))

    def paste(self):
        if self.busy:
            return
        try:
            text = self.canvas.clipboard_get()
        except tk.TclError:
            return
        self.work("insert", lambda: _chemistry("drawing_from_clipboard", text))

    def insert_template(self, smiles, title="环模板"):
        self.work("template", lambda: (title, _chemistry("drawing_from_source", smiles)))

    def ring_placement(self, x, y):
        self.ring_error = ""
        try:
            target = fusion_target(self.drawing, (x, y), self.zoom, len(self.template["atoms"]))
            if target is not None:
                bond, direct = target
                points, shared = _chemistry("align_ring", self.template, self.drawing, bond,
                                            pointer=(x, y), explain=True)
                if not direct:
                    # A cursor deep inside an existing ring must not produce a
                    # second ring on a distant, opposite side of its perimeter.
                    a, b = (points[i] for i in shared)
                    def side(p):
                        return (b[0]-a[0]) * (p[1]-a[1]) - (b[1]-a[1]) * (p[0]-a[0])
                    if side((x, y)) * sum(map(side, points)) <= 0:
                        raise ValueError("请靠近要共用的外侧边。")
                return points, shared
            if self.gesture == "ring" and fusion_target(
                    self.drawing, self.drag_origin, self.zoom, len(self.template["atoms"])) is not None:
                raise ValueError("已移出并环范围，未添加新环。请靠近外侧边。")
            points = [(x + dx, y + dy) for dx, dy in template_offsets(self.template)]
            _chemistry("check_ring_space", self.template, self.drawing, points)
            return points, {}
        except ValueError as error:
            self.ring_error = str(error)
            return None

    def place_template(self, x, y):
        proposal = self.ring_placement(x, y) if self.template is not None else None
        if proposal is None:
            self.status.set(self.ring_error or "请选择相容的键拼接，或将环放在画布空白处。")
            return
        points, shared = proposal
        fragment = deepcopy(self.template)
        for atom, (px, py) in zip(fragment["atoms"], points):
            atom.update(x=px, y=py)
        drawing = deepcopy(self.drawing)

        def place():
            merged = _chemistry("merge_drawings", drawing, fragment, shared=shared)
            _chemistry("validate_clipboard_drawing", merged)
            return merged, bool(shared), _chemistry("sketch_summary", merged)

        self.work("place", place)

    def _reveal_ring(self):
        """Keep the camera still unless a new atom would be clipped."""
        margin = 15
        left, top = self.canvas.canvasx(0), self.canvas.canvasy(0)
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        for atom in self.drawing["atoms"]:
            x, y = self.screen_point(atom["x"], atom["y"])
            if not (margin <= x-left <= width-margin and margin <= y-top <= height-margin):
                self.fit_view()
                break

    def add_graph(self, graph):
        self.checkpoint()
        count = len(self.drawing["atoms"])
        center = self.view_center()
        if count:
            center = (max(a["x"] for a in self.drawing["atoms"]) + 135, center[1])
        _chemistry("place_drawing", graph, *center)
        if count:
            graph = _chemistry("merge_drawings", self.drawing, graph)
            graph.pop("spin_multiplicity", None)
        self.restore(graph)
        self.select(range(count, len(graph["atoms"])))
        self.fit_view()
        if count:
            self.status.set("已粘贴片段，请核对合并后的自旋多重度。")
        elif "spin_multiplicity" not in graph:
            self.status.set("剪贴板未声明多重度，请核对自旋多重度。")

    def view_center(self):
        return self.graph_point(self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2)

    def graph_point(self, x, y):
        return self.canvas.canvasx(x) / self.zoom, self.canvas.canvasy(y) / self.zoom

    def screen_point(self, x, y):
        return x * self.zoom, y * self.zoom

    def _set_view(self, zoom, center, screen):
        self.zoom = min(3.0, max(.35, zoom))
        cx, cy = self.screen_point(*center)
        self.canvas.xview_moveto((cx - screen[0] + 12000) / 24000)
        self.canvas.yview_moveto((cy - screen[1] + 12000) / 24000)
        self.zoom_text.set(f"{self.zoom:.0%}")
        self.redraw()

    def zoom_canvas(self, factor, x=None, y=None):
        if self.gesture is not None:
            return
        point = (self.canvas.winfo_width() / 2 if x is None else x,
                 self.canvas.winfo_height() / 2 if y is None else y)
        self._set_view(self.zoom * factor, self.graph_point(*point), point)

    def wheel_zoom(self, event, direction=None):
        units = direction if direction is not None else event.delta / 120
        if direction is None and self.window.tk.call("tk", "windowingsystem") == "aqua" and abs(event.delta) < 120:
            units = event.delta
        self.zoom_canvas(1.12 ** max(-5, min(5, units)), event.x, event.y)
        return "break"

    def fit_view(self):
        if not self.drawing["atoms"]:
            self._set_view(1.0, self.view_center(), (self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2))
            return
        xs, ys = ([atom[axis] for atom in self.drawing["atoms"]] for axis in ("x", "y"))
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = min(1.45, max(1, width - 54) / max(65, max(xs) - min(xs)),
                   max(1, height - 54) / max(65, max(ys) - min(ys)))
        center = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        self._set_view(zoom, center, (width / 2, height / 2))

    def rotate_selection(self, degrees=30):
        indices = self.active_atoms()
        if self.busy or not indices:
            return
        atoms = [self.drawing["atoms"][index] for index in indices]
        x = sum(a["x"] for a in atoms) / len(atoms)
        y = sum(a["y"] for a in atoms) / len(atoms)
        angle = math.radians(degrees)
        sine, cosine = math.sin(angle), math.cos(angle)
        self.checkpoint()
        for atom in atoms:
            dx, dy = atom["x"] - x, atom["y"] - y
            atom.update(x=x + dx * cosine - dy * sine, y=y + dx * sine + dy * cosine)
        self.changed()

    def context_menu(self, event):
        self.canvas.focus_set()
        self.pointer_moved(event)
        if self.hover_atom is not None and self.hover_atom not in self.active_atoms():
            self.select({self.hover_atom}, self.hover_atom)
        menu = tk.Menu(self.canvas, tearoff=False)
        if self.hosted and self.drawing["atoms"] and not self.has_draft:
            menu.add_command(label="重新核对绘图", command=self.check, state="disabled" if self.busy else "normal")
        for label, command in (("复制分子", self.copy_selection), ("复制 SMILES", lambda: self.copy_selection(smiles=True)),
                               ("粘贴分子", self.paste), ("删除选择", self.delete_selected),
                               ("顺时针旋转 30°", self.rotate_selection), ("自动排版", self.layout),
                               ("撤销", self.undo), ("重做", self.redo), ("清空绘图", self.clear)):
            menu.add_command(label=label, command=command)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
        return "break"

    def layout(self):
        drawing = deepcopy(self.drawing)
        self.work("layout", lambda: _chemistry("layout_drawing", drawing))

    def undo(self):
        if self._ketcher.enabled:
            self._ketcher.history()
            return
        if self.gesture is not None:
            self.cancel_gesture()
            return
        if self.history and not self.busy:
            self.future.append(deepcopy(self.drawing))
            self.restore(self.history.pop())

    def redo(self):
        if self._ketcher.enabled:
            self._ketcher.history(redo=True)
            return
        if self.gesture is not None:
            self.cancel_gesture()
            return
        if self.future and not self.busy:
            self.history.append(deepcopy(self.drawing))
            self.restore(self.future.pop())

    def clear(self, *, reset=False):
        if reset:
            self.supersede_save()
            self.pending_operation = None
            self.import_text.set("")
        elif self.busy:
            return
        self.checkpoint()
        self.restore({"atoms": [], "bonds": [], "anchors": []})

    def redraw(self):
        self.canvas.delete("all")
        atoms = self.drawing["atoms"]
        background = self.canvas.cget("background")
        ink = getattr(self, "ink", "#25364a")
        bonded = set()
        for index, bond in enumerate(self.drawing["bonds"]):
            bonded.update((bond["i"], bond["j"]))
            a, b = atoms[bond["i"]], atoms[bond["j"]]
            x1, y1 = self.screen_point(a["x"], a["y"])
            x2, y2 = self.screen_point(b["x"], b["y"])
            length = max(1, math.hypot(x2 - x1, y2 - y1))
            ox, oy = -(y2 - y1) / length * 4, (x2 - x1) / length * 4
            if bond.get("stereo") == "wedge":
                self.canvas.create_polygon(x1, y1, x2 + ox, y2 + oy, x2 - ox, y2 - oy, fill=ink)
            elif bond.get("stereo") == "dash":
                for step in range(1, 8):
                    t = step / 8
                    self.canvas.create_line(x1 + (x2 - x1) * t - ox * t, y1 + (y2 - y1) * t - oy * t,
                        x1 + (x2 - x1) * t + ox * t, y1 + (y2 - y1) * t + oy * t, fill=ink, width=2)
            else:
                order = self._display_orders[index] if index < len(self._display_orders) else bond["order"]
                center = self._ring_centers.get(tuple(sorted((bond["i"], bond["j"]))))
                if order == 2 and center:
                    cx, cy = self.screen_point(*center)
                    sign = 1 if (cx - x1)*ox + (cy - y1)*oy > 0 else -1
                    inset = sign * min(.11 * length, 10) / 4
                    dx, dy = .14 * (x2 - x1), .14 * (y2 - y1)
                    self.canvas.create_line(x1 + dx + inset * ox, y1 + dy + inset * oy,
                                            x2 - dx + inset * ox, y2 - dy + inset * oy,
                                            width=2, fill=ink, capstyle="round", tags="ring_inner")
                    order = 1
                offsets = {1: (0,), 1.5: (-0.65, 0.65), 2: (-0.65, 0.65), 3: (-1.1, 0, 1.1)}[order]
                for offset in offsets:
                    options = {"dash": (4, 3)} if order == 1.5 and offset > 0 else {}
                    self.canvas.create_line(x1 + offset * ox, y1 + offset * oy, x2 + offset * ox,
                                            y2 + offset * oy, width=2, fill=ink, capstyle="round", **options)
        selected = self.active_atoms()
        font_size = max(10, min(21, round(14 * self.zoom ** .4)))
        for index, atom in enumerate(atoms):
            x, y = self.screen_point(atom["x"], atom["y"])
            anchor = index in self.drawing["anchors"]
            single = index in selected and len(selected) == 1
            if index in selected and not single and not anchor:
                self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=self.accent, outline=background)
            caption = (str(atom["isotope"]) if atom.get("isotope") else "") + atom["symbol"]
            h = atom.get("hydrogens", -1)
            if h > 0:
                caption += "H" + (str(h) if h > 1 else "")
            charge = atom.get("charge", 0)
            caption += (str(abs(charge)) if abs(charge) > 1 else "") + ("+" if charge > 0 else "−" if charge < 0 else "")
            caption += "·" * atom.get("radicals", 0)
            if caption != "C" or index not in bonded or single or anchor:
                label = self.canvas.create_text(x, y, text=caption, font=("TkDefaultFont", font_size), fill=ink)
                bounds = self.canvas.bbox(label)
                mask = self.canvas.create_rectangle(*bounds, fill=background, outline=background)
                self.canvas.tag_lower(mask, label)
                if single or anchor:
                    rx = max(17, (bounds[2] - bounds[0]) / 2 + 5)
                    ry = max(17, (bounds[3] - bounds[1]) / 2 + 4)
                    self.canvas.create_oval(x - rx, y - ry, x + rx, y + ry,
                        outline=self.anchor_ink if anchor else self.accent, width=2)
                    self.canvas.create_text(x + rx, y + ry, text=str(index + 1), fill=ink, font=("TkDefaultFont", 9))
        self.draw_hover()

    def recolor(self, palette):
        from .desktop_workbench import toolbar_icons

        self.ink = palette["ink"]
        self.accent = palette["accent"]
        self.muted, self.tint = palette["muted"], palette["selected"]
        self.invalid_ink = "#FCA5A5" if palette.get("dark") else "#B42318"
        self.anchor_ink = "#FBBF24" if palette.get("dark") else "#B45309"
        self.tool_images = toolbar_icons(self.window, self.ink, TOOL_PATHS)
        for name, button in self.icon_buttons.items():
            if name in self.tool_images:
                button.configure(image=self.tool_images[name], compound="left" if name == "苯" else "none")
        self.canvas.configure(background=palette["panel"], highlightbackground=palette["border"],
                              highlightcolor=palette["accent"])
        self.status_text.configure(background=palette["background"], foreground=self.ink)
        self.refresh_tools()
        self.redraw()

    @property
    def has_draft(self):
        return self._ketcher.dirty or (bool(self.drawing["atoms"]) and self.revision != self._applied_revision)

    @property
    def saving(self):
        return self.pending_operation == "save"

    def _update_actions(self, *, saving_changed=False, save_error=None):
        if hasattr(self, "_ketcher"):
            self._ketcher.workspace(self._ketcher.visible)
        if not self.hosted:
            ready = bool(self.drawing["atoms"]) and not self.busy
            self.check_button.configure(state="normal" if ready else "disabled")
            checked = ready and self.checked_revision == self.revision
            self.accept_button.configure(state="normal" if checked else "disabled")
        if self.on_state is not None:
            self.on_state(saving_changed=saving_changed, save_error=save_error)

    def supersede_save(self):
        self._input_epoch += 1
        if self.saving:
            self.pending_operation = None
            self.status.set("已切换当前吸附物。绘图仍在画布中。")
            self._update_actions(saving_changed=True)

    def open_ketcher(self):
        self._ketcher.launch()

    def show_basic_drawing(self):
        self._ketcher.basic()

    def set_workspace_visible(self, visible):
        self._ketcher.workspace(visible)

    def restore_ketcher_draft(self):
        if not self._ketcher.view:
            self.status.set("请先载入 Ketcher 绘图，再恢复 KET 草稿。")
            return
        path = filedialog.askopenfilename(parent=self.window, initialdir=self.directory,
                                          filetypes=(("Ketcher 绘图", "*.ket"),))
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
        for field in self.property_fields:
            field.configure(state="disabled")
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
        # A click on the next edge should not have to wait through a 50 ms
        # polling interval after the short template operation has finished.
        delay = 12 if self.pending_operation in {"template", "place"} else 50
        self.poll_id = self.timer_host.after(delay, self.poll)

    def import_graph(self, source):
        self.work("import", lambda: (source, _chemistry("drawing_from_source", source)))

    def browse(self):
        path = filedialog.askopenfilename(parent=self.window, filetypes=(("分子图", "*.mol *.sdf"),))
        if path:
            self.import_text.set(path)
            self.import_graph(path)

    def check(self):
        if self._ketcher.enabled:
            self._ketcher.review()
            return
        if self.busy:
            return
        self._applied_revision = None
        drawing = deepcopy(self.drawing)
        self.work("check", lambda: _chemistry("inspect_drawing", drawing))

    def accept(self):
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
            self._refresh_atom_properties()
            if pending is None:
                self._update_actions()
                return
            if operation == "save" and self._ketcher.unreviewed:
                self.status.set("绘图已在生成三维期间变动，已保留新草稿。请重新核对。")
                self._update_actions(saving_changed=True)
                return
            if error:
                if operation in {"check", "save"} and isinstance(value, int):
                    self.select({value}, value)
                self.status.set("未完成：" + error)
            elif operation in {"import", "load", "layout"}:
                if operation == "import":
                    source, value = value
                    if self.import_text.get() == source:
                        self.import_text.set("")
                self.checkpoint()
                self.restore(value, applied=operation == "load")
                self.fit_view()
                if operation != "layout" and "spin_multiplicity" not in value:
                    self.status.set("导入来源未声明多重度，请核对自旋多重度。")
            elif operation == "insert":
                self.add_graph(value)
            elif operation == "template":
                self.template_name, self.template = value
                self.choose_tool("环模板")
                self.status.set(f"{self.template_name} · 点空白处放置，点高亮边并环。Esc 退出。")
            elif operation == "place":
                graph, fused, summary = value
                self.checkpoint()
                self.pointer = None
                self.restore(graph, summary=summary)
                self._reveal_ring()
                if not fused and len(graph["atoms"]) > len(self.template["atoms"]):
                    self.status.set("已放置独立片段。若想并环，请撤销后点击高亮的共边。")
                else:
                    result = "已并环" if fused else "已放置" + self.template_name
                    self.status.set(f"{result} · 移到外侧边可继续并环。Esc 退出。")
            elif operation == "copy":
                self.canvas.clipboard_clear()
                self.canvas.clipboard_append(value)
                self.status.set("已复制所选分子结构。")
            elif operation == "check":
                self.checked_revision = self.revision
                self.checked_valences = value["valences"]
                self.select(self.active_atoms(), self.selected)
                spin = value["spin_multiplicity"] or "未指定"
                self.status.set(f"请确认：{value['formula']}；电荷 {value['charge']}；H 数 {value['hydrogens']}；"
                    f"自由基电子 {value['radicals']}；多重度 {spin}；锚点 {value['anchors'] or '尚未指定'}。\n"
                    f"{value['smiles']}  ·  {value['stereochemistry']}")
            else:
                self._applied_revision = self.revision
                self._queue_summary()
                self.on_accept(value)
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
        if self._summary_timer is not None:
            self.timer_host.after_cancel(self._summary_timer)
        if self.poll_id is not None:
            self.timer_host.after_cancel(self.poll_id)
        if not self.hosted:
            self.window.destroy()
