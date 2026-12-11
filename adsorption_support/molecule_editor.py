"""On-demand native 2D sketcher. Tk stays on the main thread.

Chemistry validation, imports and 3D embedding run in a worker; the canvas
only edits a plain graph. No browser runtime or network connection is needed.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk


def _chemistry(name, *args, **kwargs):
    from . import drawing_chemistry
    return getattr(drawing_chemistry, name)(*args, **kwargs)


class MoleculeEditor:
    def __init__(self, parent, directory, on_accept, source="", seed=61453, *, host=None, sidebars=None):
        self.hosted = host is not None
        self.window = host if self.hosted else tk.Toplevel(parent)
        if not self.hosted:
            self.window.title("绘制吸附分子或中间体")
            self.window.geometry("940x710")
            self.window.minsize(760, 610)
        self.directory, self.on_accept, self.seed = directory, on_accept, seed
        self.drawing = {"atoms": [], "bonds": [], "anchors": []}
        self.history, self.future = [], []
        self.selected = self.drag_origin = None
        self.selected_atoms = set()
        self.revision = 0
        self.checked_revision = None
        self.checked_valences = []
        self.events = queue.Queue()
        self.busy = self.closed = False
        self.tool = tk.StringVar(self.window, value="画键")
        self.element = tk.StringVar(self.window, value="C")
        self.order = tk.StringVar(self.window, value="单键")
        self.charge = tk.StringVar(self.window, value="0")
        self.radicals = tk.StringVar(self.window, value="0")
        self.hydrogens = tk.StringVar(self.window, value="自动")
        self.import_text = tk.StringVar(self.window, value=source)
        self.status = tk.StringVar(self.window, value="点击添加原子，拖动画键。")
        box = ttk.Frame(self.window, padding=8)
        box.pack(fill="both", expand=True)
        line = ttk.Frame(box)
        line.pack(fill="x", pady=(0, 6))
        for name, label in (("画键", "画键"), ("选择/移动", "选择"), ("删除", "删除"), ("吸附锚点", "锚点")):
            ttk.Radiobutton(line, text=label, value=name, variable=self.tool).pack(side="left", padx=(0, 6))
        if sidebars:
            left, right = sidebars
        else:
            left = right = box
        palette = ttk.Frame(left, padding=(2, 8))
        palette.pack(fill="x")
        ttk.Label(palette, text="元素").grid(row=0, column=0, columnspan=3, sticky="w")
        for index, symbol in enumerate(("C", "N", "O", "S", "H", "P")):
            ttk.Radiobutton(palette, text=symbol, variable=self.element, value=symbol).grid(
                row=1 + index // 3, column=index % 3, sticky="w", padx=(0, 6), pady=3)
        ttk.Combobox(palette, textvariable=self.element, values=("F", "Cl", "Br", "I", "B", "Si"),
                     width=6).grid(row=3, column=0, columnspan=3, sticky="w")
        ttk.Label(palette, text="键型").grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 2))
        ttk.Combobox(palette, textvariable=self.order, values=("单键", "双键", "三键", "芳香键", "实楔键", "虚楔键"),
                     state="readonly", width=10).grid(row=5, column=0, columnspan=3, sticky="w")
        templates = ttk.Menubutton(palette, text="环模板")
        templates.grid(row=6, column=0, columnspan=3, sticky="w", pady=(8, 0))
        menu = tk.Menu(templates, tearoff=False)
        for size in range(3, 9):
            menu.add_command(label=f"{size} 元环", command=lambda n=size: self.insert_template("C1" + "C" * (n - 1) + "1"))
        for label, smiles in (("苯", "c1ccccc1"), ("吡啶", "n1ccccc1"), ("呋喃", "o1cccc1"),
                              ("咪唑", "c1ncc[nH]1"), ("萘", "c1ccc2ccccc2c1")):
            menu.add_command(label=label, command=lambda graph=smiles: self.insert_template(graph))
        templates.configure(menu=menu)
        props = ttk.LabelFrame(right, text="选中原子", padding=8)
        props.pack(fill="x", pady=(4, 8))
        self.atom_status = tk.StringVar(self.window, value="从画布选择原子")
        ttk.Label(props, textvariable=self.atom_status).grid(row=0, column=0, columnspan=2, sticky="w")
        for row, (title, variable, values) in enumerate((
            ("电荷", self.charge, ("-2", "-1", "0", "1", "2")),
            ("自由基电子", self.radicals, ("0", "1", "2")),
            ("显式氢", self.hydrogens, ("自动", "0", "1", "2", "3", "4"))), 1):
            ttk.Label(props, text=title).grid(row=row, column=0, sticky="w", padx=(0, 6), pady=2)
            ttk.Combobox(props, textvariable=variable, values=values, width=5).grid(row=row, column=1, sticky="w")
        self.apply_atom_button = ttk.Button(props, text="应用属性", command=self.apply_atom)
        self.apply_atom_button.grid(row=4, column=0, columnspan=2, sticky="w", pady=(5, 0))
        self.canvas = tk.Canvas(box, background="white", highlightthickness=1,
                                highlightbackground="#CBD5E1", takefocus=True,
                                scrollregion=(-12000, -12000, 12000, 12000), confine=False)
        self.canvas.xview_moveto(0.5)
        self.canvas.yview_moveto(0.5)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<KeyPress>", self.key)
        self.canvas.bind("<KeyRelease-space>", lambda _: setattr(self, "pan_mode", False))
        self.canvas.bind("<FocusOut>", lambda _: setattr(self, "pan_mode", False))
        self.canvas.bind("<Motion>", self.pointer_moved)
        self.canvas.bind("<Leave>", lambda _: setattr(self, "hover_atom", None))
        for event in ("<Button-3>", "<Control-Button-1>"):
            self.canvas.bind(event, self.context_menu)
        self.pan_mode = False
        self.hover_atom = None
        self.gesture = None
        imports = ttk.Frame(left)
        imports.pack(fill="x", pady=(4, 6))
        ttk.Label(imports, text="SMILES / MOL").pack(anchor="w")
        entry = ttk.Entry(imports, textvariable=self.import_text, width=16)
        entry.pack(fill="x", pady=4)
        entry.bind("<Return>", lambda _: self.import_graph(self.import_text.get()))
        imported = ttk.Frame(imports)
        imported.pack(fill="x")
        ttk.Button(imported, text="到画布", command=lambda: self.import_graph(self.import_text.get())).pack(side="left")
        ttk.Button(imported, text="选文件…", command=self.browse).pack(side="left", padx=(4, 0))
        from .guided_setup import _wrap
        _wrap(ttk.Label(box, textvariable=self.status, wraplength=300, justify="left"), minimum=120).pack(fill="x", pady=(6, 0))
        self.check_button = ttk.Button(right, text="核对化学身份", command=self.check)
        self.check_button.pack(anchor="w", pady=(4, 4))
        self.accept_button = ttk.Button(right, style="Primary.TButton", text="生成三维并使用", command=self.accept, state="disabled")
        self.accept_button.pack(anchor="w")
        if not self.hosted:
            self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.timer_host = parent
        self.poll_id = None
        if source:
            self.load_source(source)

    def load_source(self, source):
        if not source:
            return
        self.import_text.set(source)
        sidecar = Path(source).with_suffix(".drawing.json")
        try:
            self.restore(json.loads(sidecar.read_text(encoding="utf-8"))["drawing"])
        except (OSError, ValueError, KeyError):
            if source.startswith("smiles:") or Path(source).suffix.lower() in {".mol", ".sdf"}:
                self.import_graph(source)

    def restore(self, drawing):
        self.drawing = deepcopy(drawing)
        self.selected = None
        self.selected_atoms.clear()
        self.atom_status.set("从画布选择原子")
        self.changed()

    def checkpoint(self):
        self.history.append(deepcopy(self.drawing))
        self.history = self.history[-100:]
        self.future.clear()

    def changed(self):
        self.revision += 1
        self.checked_revision = None
        self.checked_valences = []
        self.accept_button.configure(state="disabled")
        self.status.set("绘图已修改；请重新核对分子式、电荷、氢数与自由基。")
        self.redraw()

    def atom_at(self, x, y):
        hits = [(math.hypot(a["x"] - x, a["y"] - y), i) for i, a in enumerate(self.drawing["atoms"])]
        return min(hits)[1] if hits and min(hits)[0] < 21 else None

    def bond_at(self, x, y):
        for index, bond in enumerate(self.drawing["bonds"]):
            a, b = (self.drawing["atoms"][bond[key]] for key in ("i", "j"))
            dx, dy = b["x"] - a["x"], b["y"] - a["y"]
            t = max(0, min(1, ((x - a["x"]) * dx + (y - a["y"]) * dy) / max(1, dx * dx + dy * dy)))
            if math.hypot(a["x"] + t * dx - x, a["y"] + t * dy - y) < 8:
                return index
        return None

    def new_atom(self, x, y):
        self.drawing["atoms"].append({"symbol": self.element.get().strip(), "x": x, "y": y,
            "charge": 0, "radicals": 0, "hydrogens": -1})
        return len(self.drawing["atoms"]) - 1

    def bond_values(self):
        return {"order": {"双键": 2, "三键": 3, "芳香键": 1.5}.get(self.order.get(), 1),
                "bond_stereo": "STEREONONE", "stereo_atoms": [],
                "stereo": {"实楔键": "wedge", "虚楔键": "dash"}.get(self.order.get())}

    def pointer_moved(self, event):
        self.hover_atom = self.atom_at(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))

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
        if self.selected is None:
            self.atom_status.set("从画布选择原子")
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
            self.order.set({"1": "单键", "2": "双键", "3": "三键"}[symbol])
            self.tool.set("画键")
        else:
            return None
        return "break"

    def replace_element(self, symbol):
        self.element.set(symbol)
        index = self.selected if self.selected is not None else self.hover_atom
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
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        atom = self.atom_at(x, y)
        tool = self.tool.get()
        self.drag_origin = (x, y)
        self.gesture = None
        if self.pan_mode:
            self.gesture = "pan"
            self.canvas.scan_mark(event.x, event.y)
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
        x = atom["x"] + 65 * math.cos(angle)
        y = atom["y"] + 65 * math.sin(angle)
        return self.atom_at(x, y), x, y

    def move(self, event):
        if self.busy or self.gesture is None:
            return
        if self.gesture == "pan":
            self.canvas.scan_dragto(event.x, event.y, gain=1)
            return
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        ox, oy = self.drag_origin
        if self.gesture == "move":
            for index in self.active_atoms():
                atom = self.gesture_drawing["atoms"][index]
                self.drawing["atoms"][index].update(x=atom["x"] + x - ox, y=atom["y"] + y - oy)
            self.redraw()
            return
        self.canvas.delete("rubber")
        if self.gesture == "box":
            self.canvas.create_rectangle(ox, oy, x, y, outline="#238098", dash=(4, 3), tags="rubber")
        elif self.gesture == "bond":
            target, x, y = self.bond_end(x, y)
            if target is not None:
                x, y = self.drawing["atoms"][target]["x"], self.drawing["atoms"][target]["y"]
            atom = self.drawing["atoms"][self.selected]
            self.canvas.create_line(atom["x"], atom["y"], x, y, fill="#238098", tags="rubber", dash=(4, 3))

    def release(self, event):
        gesture, self.gesture = self.gesture, None
        if gesture is None or self.busy:
            return
        if gesture == "pan":
            return
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        ox, oy = self.drag_origin
        if gesture == "box":
            xmin, xmax = sorted((ox, x))
            ymin, ymax = sorted((oy, y))
            indices = {index for index, atom in enumerate(self.drawing["atoms"])
                       if xmin <= atom["x"] <= xmax and ymin <= atom["y"] <= ymax}
            self.select(indices | self.active_atoms() if self.additive_selection else indices)
            return
        if gesture == "bond" and math.hypot(x - ox, y - oy) > 20:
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
        self.select(())

    def apply_atom(self):
        if self.selected is None or self.busy:
            return
        try:
            charge, radicals = int(self.charge.get()), int(self.radicals.get())
            hydrogens = -1 if self.hydrogens.get() == "自动" else int(self.hydrogens.get())
            if not 0 <= radicals <= 8 or not -1 <= hydrogens <= 8:
                raise ValueError
        except ValueError:
            self.status.set("请输入整数电荷、0–8 个自由基电子及显式氢数。")
            return
        self.checkpoint()
        self.drawing["atoms"][self.selected].update(charge=charge, radicals=radicals, hydrogens=hydrogens)
        self.changed()
        self._refresh_atom_properties()

    def delete_selected(self):
        indices = self.active_atoms()
        if indices and not self.busy:
            self.checkpoint()
            remaining = set(range(len(self.drawing["atoms"]))) - indices
            self.restore(self.graph_subset(remaining))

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
        return {"atoms": atoms, "bonds": bonds,
                "anchors": [mapping[index] for index in self.drawing["anchors"] if index in mapping]}

    def copy_selection(self):
        if self.active_atoms():
            self.canvas.clipboard_clear()
            self.canvas.clipboard_append(json.dumps({"adsorption-drawing": self.graph_subset(self.active_atoms())}))

    def paste(self):
        if self.busy:
            return
        try:
            text = self.canvas.clipboard_get()
        except tk.TclError:
            return
        try:
            graph = json.loads(text)["adsorption-drawing"]
        except (TypeError, ValueError, KeyError):
            self.work("insert", lambda: _chemistry("drawing_from_source", text))
        else:
            self.work("insert", lambda: _chemistry("validate_clipboard_drawing", graph))

    def insert_template(self, smiles):
        self.work("insert", lambda: _chemistry("drawing_from_source", smiles))

    def add_graph(self, graph):
        from .drawing_chemistry import place_drawing
        self.checkpoint()
        count = len(self.drawing["atoms"])
        center = self.view_center()
        if count:
            center = (max(a["x"] for a in self.drawing["atoms"]) + 135, center[1])
        place_drawing(graph, *center)
        self.drawing["atoms"].extend({**a, "map": count + index + 1} for index, a in enumerate(graph["atoms"]))
        self.drawing["bonds"].extend({**b, "i": b["i"] + count, "j": b["j"] + count,
                                      "stereo_atoms": [i + count for i in b.get("stereo_atoms", [])]} for b in graph["bonds"])
        self.drawing["anchors"].extend(i + count for i in graph.get("anchors", []))
        self.select(range(count, len(self.drawing["atoms"])))
        self.changed()
        self.fit_view()

    def view_center(self):
        return (self.canvas.canvasx(max(300, self.canvas.winfo_width()) / 2),
                self.canvas.canvasy(max(250, self.canvas.winfo_height()) / 2))

    def fit_view(self):
        from .drawing_chemistry import place_drawing
        place_drawing(self.drawing, *self.view_center())
        self.redraw()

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
        for label, command in (("复制", self.copy_selection), ("粘贴", self.paste), ("删除选择", self.delete_selected),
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
        self.work("import", lambda: _chemistry("layout_drawing", drawing))

    def undo(self):
        if self.history and not self.busy:
            self.future.append(deepcopy(self.drawing))
            self.restore(self.history.pop())

    def redo(self):
        if self.future and not self.busy:
            self.history.append(deepcopy(self.drawing))
            self.restore(self.future.pop())

    def clear(self):
        if not self.busy:
            self.checkpoint()
            self.restore({"atoms": [], "bonds": [], "anchors": []})

    def redraw(self):
        self.canvas.delete("all")
        atoms = self.drawing["atoms"]
        background = self.canvas.cget("background")
        ink = getattr(self, "ink", "#25364a")
        bonded = set()
        for bond in self.drawing["bonds"]:
            bonded.update((bond["i"], bond["j"]))
            a, b = atoms[bond["i"]], atoms[bond["j"]]
            x1, y1, x2, y2 = a["x"], a["y"], b["x"], b["y"]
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
                offsets = {1: (0,), 1.5: (-0.65, 0.65), 2: (-0.65, 0.65), 3: (-1.1, 0, 1.1)}[bond["order"]]
                for offset in offsets:
                    options = {"dash": (4, 3)} if bond["order"] == 1.5 and offset > 0 else {}
                    self.canvas.create_line(x1 + offset * ox, y1 + offset * oy, x2 + offset * ox,
                                            y2 + offset * oy, width=2, fill=ink, **options)
        selected = self.active_atoms()
        for index, atom in enumerate(atoms):
            x, y = atom["x"], atom["y"]
            anchor = index in self.drawing["anchors"]
            if index in selected or anchor:
                self.canvas.create_oval(x - 19, y - 19, x + 19, y + 19,
                    outline="#D97706" if anchor else "#2785a0", width=2)
            caption = (str(atom["isotope"]) if atom.get("isotope") else "") + atom["symbol"]
            h = atom.get("hydrogens", -1)
            if h > 0:
                caption += "H" + (str(h) if h > 1 else "")
            charge = atom.get("charge", 0)
            caption += (str(abs(charge)) if abs(charge) > 1 else "") + ("+" if charge > 0 else "−" if charge < 0 else "")
            caption += "·" * atom.get("radicals", 0)
            if caption != "C" or index not in bonded or index in selected or anchor:
                label = self.canvas.create_text(x, y, text=caption, font=("TkDefaultFont", 14), fill=ink)
                mask = self.canvas.create_rectangle(*self.canvas.bbox(label), fill=background, outline=background)
                self.canvas.tag_lower(mask, label)
            if index in selected or anchor:
                self.canvas.create_text(x + 16, y + 17, text=str(index + 1), fill=ink, font=("TkDefaultFont", 9))

    def recolor(self, palette):
        self.ink = palette["ink"]
        self.canvas.configure(background=palette["panel"], highlightbackground=palette["border"],
                              highlightcolor=palette["accent"])
        self.redraw()

    def work(self, operation, callback):
        if self.busy:
            return
        self.busy = True
        self.check_button.configure(state="disabled")
        self.accept_button.configure(state="disabled")
        self.status.set("正在校验分子图…" if operation != "save" else "正在生成三维坐标…")
        def run():
            try:
                self.events.put((operation, callback(), None))
            except Exception as error:
                self.events.put((operation, None, str(error)))
        threading.Thread(target=run, name="molecule-drawing", daemon=True).start()
        self.poll_id = self.timer_host.after(50, self.poll)

    def import_graph(self, source):
        self.work("import", lambda: _chemistry("drawing_from_source", source))

    def browse(self):
        path = filedialog.askopenfilename(parent=self.window, filetypes=(("分子图", "*.mol *.sdf"),))
        if path:
            self.import_text.set(path)
            self.import_graph(path)

    def check(self):
        drawing = deepcopy(self.drawing)
        self.work("check", lambda: _chemistry("inspect_drawing", drawing))

    def accept(self):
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
            self.busy = False
            self.check_button.configure(state="normal")
            if error:
                self.status.set("未完成：" + error)
            elif operation == "import":
                self.checkpoint()
                self.restore(value)
                self.fit_view()
            elif operation == "insert":
                self.add_graph(value)
            elif operation == "check":
                self.checked_revision = self.revision
                self.checked_valences = value["valences"]
                self.select(self.active_atoms(), self.selected)
                self.accept_button.configure(state="normal")
                self.status.set(f"请确认：{value['formula']}；电荷 {value['charge']}；H 数 {value['hydrogens']}；"
                    f"自由基电子 {value['radicals']}；锚点 {value['anchors'] or '尚未指定'}。\n"
                    f"{value['smiles']}  ·  {value['stereochemistry']}")
            else:
                self.on_accept(value)
                if not self.hosted:
                    self.close()
                    return
                self.status.set(f"已生成 {value['formula']} 的三维结构。")
                self.accept_button.configure(state="normal")
        if self.busy:
            self.poll_id = self.timer_host.after(50, self.poll)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.poll_id is not None:
            self.timer_host.after_cancel(self.poll_id)
        if not self.hosted:
            self.window.destroy()
