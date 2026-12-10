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
    def __init__(self, parent, directory, on_accept, source="", seed=61453, notebook=None):
        self.notebook = notebook
        self.window = ttk.Frame(notebook) if notebook is not None else tk.Toplevel(parent)
        if notebook is not None:
            notebook.add(self.window, text="分子绘图")
            notebook.select(self.window)
        else:
            self.window.title("绘制吸附分子或中间体")
            self.window.geometry("940x710")
            self.window.minsize(760, 610)
        self.directory, self.on_accept, self.seed = directory, on_accept, seed
        self.drawing = {"atoms": [], "bonds": [], "anchors": []}
        self.history, self.future = [], []
        self.selected = self.drag_origin = None
        self.revision = 0
        self.checked_revision = None
        self.events = queue.Queue()
        self.busy = self.closed = False
        self.tool = tk.StringVar(self.window, value="画键")
        self.element = tk.StringVar(self.window, value="C")
        self.order = tk.StringVar(self.window, value="单键")
        self.charge = tk.StringVar(self.window, value="0")
        self.radicals = tk.StringVar(self.window, value="0")
        self.hydrogens = tk.StringVar(self.window, value="自动")
        self.import_text = tk.StringVar(self.window, value=source)
        self.status = tk.StringVar(self.window, value="拖动画键；点击空白添加原子。画完后先核对分子身份。")
        box = ttk.Frame(self.window, padding=10)
        box.pack(fill="both", expand=True)
        line = ttk.Frame(box)
        line.pack(fill="x")
        for name in ("画键", "选择/移动", "删除", "吸附锚点"):
            ttk.Radiobutton(line, text=name, value=name, variable=self.tool).pack(side="left", padx=4)
        ttk.Button(line, text="撤销", command=self.undo).pack(side="right")
        ttk.Button(line, text="重做", command=self.redo).pack(side="right", padx=5)
        props = ttk.Frame(box)
        props.pack(fill="x", pady=7)
        property_rows = [ttk.Frame(props), ttk.Frame(props)]
        for row in property_rows:
            row.pack(fill="x", pady=2)
        for index, (title, variable, values, width) in enumerate((
            ("元素", self.element, ("C", "N", "O", "H", "S", "P", "F", "Cl", "Br", "I", "B", "Si"), 5),
            ("键", self.order, ("单键", "双键", "三键", "芳香键", "实楔键", "虚楔键"), 8),
            ("电荷", self.charge, ("-2", "-1", "0", "1", "2"), 4),
            ("自由基电子", self.radicals, ("0", "1", "2"), 3),
            ("补氢数", self.hydrogens, ("自动", "0", "1", "2", "3", "4"), 5))):
            row = property_rows[index // 3]
            ttk.Label(row, text=title).pack(side="left", padx=(6, 3))
            ttk.Combobox(row, textvariable=variable, values=values, width=width,
                         state="readonly" if title != "元素" else "normal").pack(side="left")
        ttk.Button(property_rows[1], text="应用原子属性", command=self.apply_atom).pack(side="left", padx=7)
        templates = ttk.Frame(box)
        templates.pack(fill="x", pady=(0, 5))
        for label, smiles in (("载入苯环", "c1ccccc1"), ("载入吡啶环", "n1ccccc1"), ("载入六元环", "C1CCCCC1")):
            ttk.Button(templates, text=label, command=lambda text=smiles: self.import_graph(text)).pack(side="left", padx=3)
        ttk.Button(templates, text="清空", command=self.clear).pack(side="right")
        self.canvas = tk.Canvas(box, background="white", highlightthickness=1,
                                highlightbackground="#CBD5E1", takefocus=True)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<Delete>", lambda _: self.delete_selected())
        self.canvas.bind("<BackSpace>", lambda _: self.delete_selected())
        self.canvas.bind("<Control-z>", lambda _: self.undo())
        self.canvas.bind("<Command-z>", lambda _: self.undo())
        imports = ttk.Frame(box)
        imports.pack(fill="x", pady=7)
        ttk.Label(imports, text="SMILES / MOL：").pack(side="left")
        ttk.Entry(imports, textvariable=self.import_text).pack(side="left", fill="x", expand=True)
        ttk.Button(imports, text="导入", command=lambda: self.import_graph(self.import_text.get())).pack(side="left", padx=5)
        ttk.Button(imports, text="选文件…", command=self.browse).pack(side="left")
        ttk.Label(box, text="中间体请明确补氢数与自由基；锚点单独标记。楔键表示立体方向，自旋多重度在主窗口确认。",
                  wraplength=880).pack(fill="x")
        ttk.Label(box, textvariable=self.status, wraplength=880, foreground="#334155").pack(fill="x", pady=7)
        actions = ttk.Frame(box)
        actions.pack(fill="x")
        self.check_button = ttk.Button(actions, text="1 核对分子身份", command=self.check)
        self.check_button.pack(side="left")
        self.accept_button = ttk.Button(actions, text="2 确认并生成三维", command=self.accept, state="disabled")
        self.accept_button.pack(side="left", padx=8)
        ttk.Button(actions, text="关闭", command=self.close).pack(side="right")
        if notebook is None:
            self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_id = self.window.after(70, self.poll)
        if source:
            sidecar = Path(source).with_suffix(".drawing.json")
            try:
                self.drawing = json.loads(sidecar.read_text(encoding="utf-8"))["drawing"]
                self.redraw()
            except (OSError, ValueError, KeyError):
                # Names/CAS require the main window's resolver; do not guess.
                if source.startswith("smiles:") or Path(source).suffix.lower() in {".mol", ".sdf"}:
                    self.import_graph(source)

    def checkpoint(self):
        self.history.append(deepcopy(self.drawing))
        self.history = self.history[-100:]
        self.future.clear()

    def changed(self):
        self.revision += 1
        self.checked_revision = None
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
            "charge": int(self.charge.get()), "radicals": int(self.radicals.get()),
            "hydrogens": -1 if self.hydrogens.get() == "自动" else int(self.hydrogens.get())})
        return len(self.drawing["atoms"]) - 1

    def bond_values(self):
        return {"order": {"双键": 2, "三键": 3, "芳香键": 1.5}.get(self.order.get(), 1),
                "bond_stereo": "STEREONONE", "stereo_atoms": [],
                "stereo": {"实楔键": "wedge", "虚楔键": "dash"}.get(self.order.get())}

    def press(self, event):
        if self.busy:
            return
        self.canvas.focus_set()
        atom = self.atom_at(event.x, event.y)
        tool = self.tool.get()
        if tool == "删除":
            self.selected = atom
            if atom is not None:
                self.delete_selected()
            elif (bond := self.bond_at(event.x, event.y)) is not None:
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
        self.selected = atom
        if tool == "选择/移动":
            self.drag_origin = (event.x, event.y)
            if atom is not None:
                record = self.drawing["atoms"][atom]
                for variable, key, default in ((self.element, "symbol", "C"), (self.charge, "charge", 0),
                                               (self.radicals, "radicals", 0), (self.hydrogens, "hydrogens", -1)):
                    value = record.get(key, default)
                    variable.set("自动" if key == "hydrogens" and value == -1 else str(value))
                self.checkpoint()
            self.redraw()
            return
        self.checkpoint()
        if atom is None:
            bond = self.bond_at(event.x, event.y)
            if bond is not None:
                self.drawing["bonds"][bond].update(self.bond_values())
                self.changed()
                return
            atom = self.new_atom(event.x, event.y)
        self.selected = atom
        self.drag_origin = (event.x, event.y)
        self.redraw()

    def move(self, event):
        if self.busy or self.drag_origin is None or self.selected is None:
            return
        if self.tool.get() == "选择/移动":
            self.drawing["atoms"][self.selected].update(x=event.x, y=event.y)
            self.redraw()
        else:
            self.canvas.delete("rubber")
            a = self.drawing["atoms"][self.selected]
            self.canvas.create_line(a["x"], a["y"], event.x, event.y, fill="#2563EB", tags="rubber", dash=(4, 3))

    def release(self, event):
        if self.busy or self.drag_origin is None or self.selected is None:
            return
        distance = math.hypot(event.x - self.drag_origin[0], event.y - self.drag_origin[1])
        if self.tool.get() == "画键" and distance > 20:
            other = self.atom_at(event.x, event.y)
            if other is None:
                other = self.new_atom(event.x, event.y)
            if other != self.selected:
                pair = {other, self.selected}
                existing = next((b for b in self.drawing["bonds"] if {b["i"], b["j"]} == pair), None)
                if existing is None:
                    self.drawing["bonds"].append({"i": self.selected, "j": other, **self.bond_values()})
                else:
                    existing.update(self.bond_values())
        self.drag_origin = None
        self.changed()

    def apply_atom(self):
        if self.selected is None or self.busy:
            return
        self.checkpoint()
        self.drawing["atoms"][self.selected].update(symbol=self.element.get().strip(),
            charge=int(self.charge.get()), radicals=int(self.radicals.get()),
            hydrogens=-1 if self.hydrogens.get() == "自动" else int(self.hydrogens.get()))
        self.changed()

    def delete_selected(self):
        if self.selected is None or self.busy:
            return
        self.checkpoint()
        index = self.selected
        del self.drawing["atoms"][index]
        self.drawing["bonds"] = [{**b, "i": b["i"] - (b["i"] > index), "j": b["j"] - (b["j"] > index)}
            for b in self.drawing["bonds"] if index not in (b["i"], b["j"])]
        for bond in self.drawing["bonds"]:
            stereo = bond.get("stereo_atoms", [])
            if index in stereo:
                bond.update(bond_stereo="STEREONONE", stereo_atoms=[])
            else:
                bond["stereo_atoms"] = [i - (i > index) for i in stereo]
        self.drawing["anchors"] = [i - (i > index) for i in self.drawing["anchors"] if i != index]
        self.selected = None
        self.changed()

    def undo(self):
        if self.history and not self.busy:
            self.future.append(deepcopy(self.drawing))
            self.drawing = self.history.pop()
            self.selected = None
            self.changed()

    def redo(self):
        if self.future and not self.busy:
            self.history.append(deepcopy(self.drawing))
            self.drawing = self.future.pop()
            self.selected = None
            self.changed()

    def clear(self):
        if self.busy:
            return
        self.checkpoint()
        self.drawing = {"atoms": [], "bonds": [], "anchors": []}
        self.selected = None
        self.changed()

    def redraw(self):
        self.canvas.delete("all")
        atoms = self.drawing["atoms"]
        for bond in self.drawing["bonds"]:
            a, b = atoms[bond["i"]], atoms[bond["j"]]
            x1, y1, x2, y2 = a["x"], a["y"], b["x"], b["y"]
            length = max(1, math.hypot(x2 - x1, y2 - y1))
            ox, oy = -(y2 - y1) / length * 4, (x2 - x1) / length * 4
            if bond.get("stereo") == "wedge":
                self.canvas.create_polygon(x1, y1, x2 + ox, y2 + oy, x2 - ox, y2 - oy, fill="#334155")
            elif bond.get("stereo") == "dash":
                for step in range(1, 8):
                    t = step / 8
                    self.canvas.create_line(x1 + (x2 - x1) * t - ox * t, y1 + (y2 - y1) * t - oy * t,
                        x1 + (x2 - x1) * t + ox * t, y1 + (y2 - y1) * t + oy * t, fill="#334155", width=2)
            else:
                offsets = (-1, 1) if bond["order"] == 2 else (-2, 0, 2) if bond["order"] == 3 else (0,)
                for offset in offsets:
                    options = {"dash": (5, 3)} if bond["order"] == 1.5 else {}
                    self.canvas.create_line(x1 + offset * ox, y1 + offset * oy, x2 + offset * ox,
                                            y2 + offset * oy, width=2, fill="#334155", **options)
        for index, atom in enumerate(atoms):
            x, y = atom["x"], atom["y"]
            if index == self.selected or index in self.drawing["anchors"]:
                self.canvas.create_oval(x - 19, y - 19, x + 19, y + 19,
                    outline="#D97706" if index in self.drawing["anchors"] else "#2563EB", width=2)
            caption = (str(atom["isotope"]) if atom.get("isotope") else "") + atom["symbol"]
            h = atom.get("hydrogens", -1)
            if h > 0:
                caption += "H" + (str(h) if h > 1 else "")
            charge = atom.get("charge", 0)
            caption += (str(abs(charge)) if abs(charge) > 1 else "") + ("+" if charge > 0 else "−" if charge < 0 else "")
            caption += "·" * atom.get("radicals", 0)
            self.canvas.create_rectangle(x - 12, y - 12, x + 12, y + 12, fill="white", outline="white")
            self.canvas.create_text(x, y, text=caption, font=("TkDefaultFont", 15),
                fill={"O": "#DC2626", "N": "#2563EB", "S": "#A16207"}.get(atom["symbol"], "#111827"))
            self.canvas.create_text(x + 16, y + 17, text=str(index + 1), fill="#64748B", font=("TkDefaultFont", 9))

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
        drawing = deepcopy(self.drawing)
        self.work("save", lambda: _chemistry("save_drawing", drawing, self.directory, seed=self.seed))

    def poll(self):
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
                self.drawing = value
                self.selected = None
                self.changed()
            elif operation == "check":
                self.checked_revision = self.revision
                self.accept_button.configure(state="normal")
                self.status.set(f"请确认：{value['formula']}；电荷 {value['charge']}；H 数 {value['hydrogens']}；"
                    f"自由基电子 {value['radicals']}；锚点 {value['anchors'] or '尚未指定'}。\n"
                    "确认后生成三维；自旋多重度仍需独立指定。")
            else:
                self.on_accept(value)
                self.close()
                return
        self.poll_id = self.window.after(70, self.poll)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.window.after_cancel(self.poll_id)
        if self.notebook is not None:
            self.notebook.forget(self.window)
        self.window.destroy()
