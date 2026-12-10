"""Independent substrate-site browser; workers exchange plain data only."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import queue
import re
import shutil
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, ttk


TYPE_NAMES = {"ontop": "顶位", "bridge": "桥位", "hollow": "空穴位", "off_symmetry": "偏心探索"}


def analyze_request(values, directory, preview_directory, backends, cancel):
    from .site_catalog import analyze_substrate, site_parameters, write_preview
    repeat = values.get("repeat", (1, 1, 1))
    if isinstance(repeat, str):
        repeat = tuple(int(v) for v in re.split(r"[,，\s]+", repeat.strip()) if v)
    side = {"上表面": "top", "下表面": "bottom", "双面": "both"}.get(values["surface_side"], values["surface_side"])
    mode = {"自动检查真空表面": "slab", "手动指定表面模式（记录判断依据）": "manual"}.get(values["geometry_mode"], values["geometry_mode"])
    backend = json.loads(values.get("backend_json") or "{}")
    params = site_parameters(site_types=values["site_types"], side=side,
        seed=int(values["seed"]), off_symmetry=int(values["off_symmetry"]), backends=backends,
        catkit_python=backend.get("catkit_python"), catkit_path=backend.get("catkit_path"),
        max_image_extent=backend.get("max_image_extent", 4))
    result = analyze_substrate(values["poscar"], directory=directory, repeat=repeat,
                                mode=mode, parameters=params, cancel_event=cancel)
    if cancel.is_set():
        raise InterruptedError("位点分析已取消。")
    result["preview"] = write_preview(result["catalog"], preview_directory)
    return result


class SitePanel:
    page_size = 200

    def __init__(self, app):
        self.app = app
        self.window = ttk.Frame(app.notebook)
        app.notebook.insert(app.enumeration_tab, self.window, text="基底位点")
        self.directory = Path(tempfile.mkdtemp(prefix="adsorption-site-view-"))
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.worker = None
        self.closed = self.busy = False
        self.result = None
        self.page = 0
        self.rows = []
        self.visible_rows = []
        self.selected_ids = set()
        self.active_site = None
        self.view_mode = tk.StringVar(self.window, value="完整位点")
        self.manual_atoms = []
        self.manual_mode = tk.BooleanVar(self.window, value=False)
        self.manual_offset = tk.StringVar(self.window, value="0,0,0")
        self.manual_normal = tk.StringVar(self.window, value="自动")
        self.box_mode = tk.BooleanVar(self.window, value=False)
        self.selection_mode = tk.StringVar(self.window, value="限定结合中心池")
        self.sampling_policy = tk.StringVar(self.window, value="稳定全池轮转")
        self.filter = tk.StringVar(self.window, value="全部")
        self.status = tk.StringVar(self.window, value="先分析基底，再查看位点与接近方向；可保存供不同分子复用。")
        self.detail = tk.StringVar(self.window, value="选择列表中的位点，查看组成原子、周期镜像和局部方向。")
        self.library = tk.StringVar(self.window, value="尚未分析")
        self.backends = {name: tk.BooleanVar(self.window, value=name in {"native", "pymatgen"})
                         for name in ("native", "pymatgen", "voronoi", "catkit", "spatial", "acat", "autoadsorbate")}
        box = ttk.Frame(self.window, padding=10)
        box.pack(fill="both", expand=True)
        toolbar = ttk.Frame(box)
        toolbar.pack(fill="x")
        self.run_button = ttk.Button(toolbar, text="分析当前基底", command=self.analyze)
        self.run_button.pack(side="left")
        self.cancel_button = ttk.Button(toolbar, text="取消", command=self.cancel.set, state="disabled")
        self.cancel_button.pack(side="left", padx=5)
        self.apply_button = ttk.Button(toolbar, text="使用所选位点 → 吸附物", command=self.apply, state="disabled")
        self.apply_button.pack(side="left", padx=5)
        ttk.Button(toolbar, text="打开位点库…", command=self.open).pack(side="right")
        ttk.Button(toolbar, text="另存位点库…", command=self.save).pack(side="right", padx=5)
        engines = ttk.Frame(box)
        engines.pack(fill="x", pady=7)
        ttk.Label(engines, text="位点来源：").pack(side="left")
        self.engine_widgets = []
        for name, label in (("native", "自有几何"), ("pymatgen", "pymatgen ASF"),
                            ("voronoi", "Voronoi"), ("catkit", "CatKit"), ("spatial", "三维探针"),
                            ("acat", "ACAT"), ("autoadsorbate", "AutoAdsorbate")):
            button = ttk.Checkbutton(engines, text=label, variable=self.backends[name])
            button.pack(side="left", padx=4)
            self.engine_widgets.append(button)
        ttk.Label(box, textvariable=self.status, wraplength=1060).pack(fill="x", pady=(0, 6))
        from .geometry import DIRECTION_BUDGET_POLICIES
        budget = ttk.Frame(box)
        budget.pack(fill="x", pady=(0, 5))
        ttk.Label(budget, text="接近方向预算：").pack(side="left")
        policy_value = app.values["direction_budget_policy"]
        policy_label = tk.StringVar(self.window)
        def refresh_policy(*_):
            policy_label.set(DIRECTION_BUDGET_POLICIES.get(policy_value.get(), policy_value.get()))
        policy_value.trace_add("write", refresh_policy)
        refresh_policy()
        policy_box = ttk.Combobox(budget, textvariable=policy_label, state="readonly", width=28,
                                 values=tuple(DIRECTION_BUDGET_POLICIES.values()))
        policy_box.pack(side="left")
        policy_box.bind("<<ComboboxSelected>>", lambda _: policy_value.set(next(
            key for key, label in DIRECTION_BUDGET_POLICIES.items() if label == policy_label.get())))
        panes = ttk.Panedwindow(box, orient="horizontal")
        panes.pack(fill="both", expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=4)
        panes.add(right, weight=6)
        filters = ttk.Frame(left)
        filters.pack(fill="x")
        ttk.Label(filters, text="位点类型：").pack(side="left")
        choice = ttk.Combobox(filters, textvariable=self.filter,
            values=("全部", *TYPE_NAMES.values()), state="readonly", width=14)
        choice.pack(side="left")
        choice.bind("<<ComboboxSelected>>", lambda _: self.show_page(0))
        self.tree = ttk.Treeview(left, columns=("type", "atoms", "source"), show="headings", selectmode="browse")
        for name, label, width in (("type", "类型/配位", 100), ("atoms", "元素组成", 100), ("source", "来源", 190)):
            self.tree.heading(name, text=label)
            self.tree.column(name, width=width, minwidth=70)
        self.tree.pack(fill="both", expand=True, pady=5)
        self.tree.bind("<<TreeviewSelect>>", self.selected)
        self.tree.bind("<ButtonRelease-1>", self.tree_clicked)
        pages = ttk.Frame(left)
        pages.pack(fill="x")
        ttk.Button(pages, text="上一页", command=lambda: self.show_page(self.page - 1)).pack(side="left")
        ttk.Button(pages, text="下一页", command=lambda: self.show_page(self.page + 1)).pack(side="left", padx=5)
        self.page_text = tk.StringVar(self.window)
        ttk.Label(pages, textvariable=self.page_text).pack(side="left")
        self.preview = app.input_preview
        self.preview_host = right
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        selectors = ttk.Frame(left)
        selectors.pack(fill="x", pady=5)
        ttk.Button(selectors, text="选择本类全部", command=self.select_filtered).pack(side="left")
        ttk.Button(selectors, text="清空选择", command=self.clear_selection).pack(side="left", padx=5)
        ttk.Button(left, text="仅选择已验证对称组代表", command=self.select_representatives).pack(anchor="w")
        ttk.Button(left, text="选择当前严格等价组", command=self.select_current_group).pack(anchor="w")
        display = ttk.Combobox(left, textvariable=self.view_mode, state="readonly", width=25,
            values=("完整位点", "严格代表", "近似代表", "当前等价组"))
        display.pack(anchor="w", pady=3)
        display.bind("<<ComboboxSelected>>", lambda _: self.sync_sites())
        ttk.Checkbutton(left, text="投影框选位点（拖动添加到选择）", variable=self.box_mode,
            command=lambda: self.preview.set_site_box_mode(self.box_mode.get())).pack(anchor="w")
        ttk.Checkbutton(left, text="点选基底原子建立额外候选位点", variable=self.manual_mode).pack(anchor="w")
        manual = ttk.Frame(left)
        manual.pack(fill="x", pady=4)
        for row, label, variable in ((0, "中心位移 / Å", self.manual_offset), (1, "接近方向", self.manual_normal)):
            ttk.Label(manual, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(manual, textvariable=variable, width=16).grid(row=row, column=1, sticky="ew")
        ttk.Button(manual, text="由所选原子新增位点", command=self.add_manual).grid(row=2, column=0, columnspan=2, sticky="w", pady=3)
        self.selection_text = tk.StringVar(self.window, value="已选 0 个位点")
        ttk.Label(left, textvariable=self.selection_text).pack(fill="x")
        ttk.Combobox(left, textvariable=self.selection_mode, state="readonly", width=25,
            values=("限定结合中心池", "仅限定参考起点", "指定所选多齿组合")).pack(anchor="w", pady=3)
        ttk.Combobox(left, textvariable=self.sampling_policy, state="readonly", width=25,
            values=("稳定全池轮转", "代表优先＋补采（实验）")).pack(anchor="w", pady=3)
        ttk.Label(box, textvariable=self.detail, wraplength=1060, justify="left").pack(fill="x", pady=7)
        ttk.Label(box, text="蓝：顶位；橙：桥位；紫：空穴；绿：偏心。标记沿法向抬高 0.85 Å 便于查看，实际位点坐标未变。\n"
            "完整位点均保留；环境分组不代表对称等价或相同吸附能。孔道、独立颗粒及复杂负载界面的完整覆盖尚未验证。",
            wraplength=1060).pack(fill="x")
        ttk.Label(box, textvariable=self.library, wraplength=1060).pack(fill="x", pady=(5, 0))
        self.poll_id = self.window.after(100, self.poll)

    def mount_preview(self):
        if self.closed:
            return
        self.preview.grid_forget()
        self.preview.grid(in_=self.preview_host, row=0, column=0, sticky="nsew")
        self.preview.set_site_box_mode(self.box_mode.get())
        if self.result and getattr(self.preview, "_path", None) != self.result["preview"][0]:
            self.preview.load(*self.result["preview"], camera_key=self.result["catalog"]["substrate_signature"])
            self.sync_sites()
            focus = getattr(self.preview, "choose_focus", None)
            if callable(focus):
                focus("sites")

    def sync_sites(self, site_id=None):
        if site_id is not None:
            self.active_site = site_id
        lookup = {s["site_id"]: s for s in self.rows}
        active = lookup.get(self.active_site)
        group = {s["site_id"] for s in self.rows if active and
                 s["exact_equivalence_id"] == active["exact_equivalence_id"]}
        mode = self.view_mode.get()
        visible = None
        if mode in {"严格代表", "近似代表"}:
            field = "exact_equivalence_id" if mode == "严格代表" else "approximate_equivalence_id"
            visible = sorted({s[field] for s in self.rows})
        elif mode == "当前等价组":
            visible = sorted(group)
        self.preview.select_site(self.active_site, selected_ids=sorted(self.selected_ids),
                                 visible_ids=visible, highlighted_ids=sorted(group))

    def select_current_group(self):
        active = next((s for s in self.rows if s["site_id"] == self.active_site), None)
        if active:
            self.selected_ids.update(s["site_id"] for s in self.rows
                                     if s["exact_equivalence_id"] == active["exact_equivalence_id"])
            self.show_page(self.page)
            self.sync_sites()

    def start_work(self, callback):
        if self.busy:
            return
        self.busy = True
        self.cancel.clear()
        self.run_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.apply_button.configure(state="disabled")
        for widget in self.engine_widgets:
            widget.configure(state="disabled")
        self.status.set("正在后台识别基底暴露原子、周期端点与局部位点…")
        events = self.events
        def work():
            try:
                events.put((callback(), None))
            except Exception as error:
                events.put((None, str(error)))
        self.worker = threading.Thread(target=work, name="substrate-sites", daemon=True)
        self.worker.start()

    def analyze(self):
        values = deepcopy(self.app._settings_snapshot())
        self.source_key = self.app._surface_input_key()
        engines = tuple(name for name, variable in self.backends.items() if variable.get())
        if not engines:
            self.status.set("请至少选择一个位点来源。")
            return
        from .task_store import default_store_path
        cache = default_store_path().parent / "substrate_sites"
        directory, cancel = self.directory, self.cancel
        self.requested_values = values
        self.start_work(lambda: analyze_request(values, cache, directory, engines, cancel))

    def open(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(parent=self.window.winfo_toplevel(), title="打开基底位点库", filetypes=(("JSON", "*.json"),))
        if not path:
            return
        values = deepcopy(self.app._settings_snapshot())
        directory = self.directory
        def load():
            from .site_catalog import prepare_substrate, validate_catalog, write_preview
            raw = values["repeat"]
            repeat = tuple(int(v) for v in re.split(r"[,，\s]+", raw)) if isinstance(raw, str) else raw
            mode = "manual" if "手动" in str(values["geometry_mode"]) or values["geometry_mode"] == "manual" else "slab"
            slab, check, mapping = prepare_substrate(values["poscar"], repeat=repeat, mode=mode)
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            validate_catalog(payload, slab)
            return {"path": path, "catalog": payload, "cache_hit": True, "surface_preflight": check,
                    "input_mapping": mapping, "preview": write_preview(payload, directory)}
        self.requested_values = values
        self.source_key = self.app._surface_input_key()
        self.start_work(load)

    def save(self):
        if not self.result or self.busy:
            return
        path = filedialog.asksaveasfilename(parent=self.window.winfo_toplevel(), title="保存完整基底位点库", defaultextension=".json",
                                           filetypes=(("JSON", "*.json"),))
        if path:
            from .task_store import atomic_json
            atomic_json(path, self.result["catalog"])
            self.status.set("已另存完整位点库；包含基底、位点拓扑、周期镜像和算法记录。")

    def poll(self):
        if self.closed:
            return
        try:
            result, error = self.events.get_nowait()
        except queue.Empty:
            pass
        else:
            self.busy = False
            self.run_button.configure(state="normal")
            self.cancel_button.configure(state="disabled")
            for widget in self.engine_widgets:
                widget.configure(state="normal")
            if error:
                self.status.set("位点分析未完成：" + error)
                self.result = None
            elif (self.source_key != self.app._surface_input_key() or any(
                self.app._settings_snapshot().get(key) != self.requested_values.get(key)
                for key in ("repeat", "surface_side", "seed", "off_symmetry", "site_types", "geometry_mode"))):
                self.result = None
                self.status.set("基底或分析设置已变化，已忽略旧结果，请重新分析。")
            elif not self.cancel.is_set():
                self.result = result
                payload = result["catalog"]
                self.rows = payload["sites"]
                self.active_site = None
                self.selected_ids = {s["site_id"] for s in self.rows}
                self.show_page(0)
                if self.app.notebook.select() == str(self.window):
                    self.mount_preview()
                counts = "、".join(f"{TYPE_NAMES.get(k, k)} {v}" for k, v in payload["summary"]["by_type"].items())
                self.status.set(f"{'复用缓存' if result['cache_hit'] else '分析完成'}：{len(self.rows)} 个完整位点；{counts}。"
                                f"严格组 {payload['summary']['symmetry_groups']}；近似组 {payload['summary'].get('approximate_groups', len(self.rows))}。"
                                "完整空间覆盖率未测量；三维最多显示 2000 点，列表保留全部。")
                failures = [name for name, faces in payload["diagnostics"].get("backends", {}).items()
                            if faces.get("status") in {"failed", "dependency_missing"} or any(
                                isinstance(entry, dict) and entry.get("status") in {"failed", "dependency_missing"} for entry in faces.values())]
                if failures:
                    self.status.set(self.status.get() + " 未完成来源：" + "、".join(failures))
                self.library.set("位点库：" + result["path"])
                self.apply_button.configure(state="normal")
        self.poll_id = self.window.after(100, self.poll)

    def show_page(self, page):
        name = self.filter.get()
        rows = [s for s in self.rows if name == "全部" or TYPE_NAMES.get(s["site_type"]) == name]
        self.page = max(0, min(page, (len(rows) - 1) // self.page_size))
        self.visible_rows = rows[self.page * self.page_size:(self.page + 1) * self.page_size]
        self.tree.delete(*self.tree.get_children())
        for site in self.visible_rows:
            composition = Counter(a["element"] for a in site["surface_atoms"])
            label = "".join(f"{k}{v if v != 1 else ''}" for k, v in sorted(composition.items()))
            self.tree.insert("", "end", iid=site["site_id"], values=(
                ("✓ " if site["site_id"] in self.selected_ids else "") + TYPE_NAMES.get(site["site_type"], site["site_type"]) + f"/{len(site['surface_atoms'])}",
                label, "+".join(site["sources"])))
        self.page_text.set(f"{self.page + 1}/{max(1, (len(rows) + self.page_size - 1) // self.page_size)} 页 · {len(rows)} 位点")
        self.selection_text.set(f"已选 {len(self.selected_ids)} / {len(self.rows)} 个；多选默认是分别生成候选。")

    def selected(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        site = next(s for s in self.visible_rows if s["site_id"] == selection[0])
        endpoints = "; ".join(f"{a['index'] + 1}:{a['element']} 镜像 {tuple(a['image'])}" for a in site["surface_atoms"])
        point = ", ".join(f"{v:.3f}" for v in site["coordinate"])
        label = TYPE_NAMES.get(site["site_type"], site["site_type"]) + str(site["site_index"])
        from .site_backends import quality_label
        self.detail.set(f"{label} · 实际坐标 ({point}) Å\n端点：{endpoints}\n"
                        f"局部方向 {len(site['normals'])} 个；{site['environment']}\n{quality_label(site)}")
        self.sync_sites(site["site_id"])

    def tree_clicked(self, event):
        site_id = self.tree.identify_row(event.y)
        if site_id:
            self.toggle_site(site_id)

    def toggle_site(self, site_id):
        if self.busy or not self.result or not any(s["site_id"] == site_id for s in self.rows):
            return
        if site_id in self.selected_ids:
            self.selected_ids.remove(site_id)
        else:
            self.selected_ids.add(site_id)
        self.show_page(self.page)
        if site_id in {s["site_id"] for s in self.visible_rows}:
            self.tree.selection_set(site_id)
            self.tree.see(site_id)
        self.sync_sites(site_id)

    def select_filtered(self):
        name = self.filter.get()
        self.selected_ids.update(s["site_id"] for s in self.rows
                                if name == "全部" or TYPE_NAMES.get(s["site_type"]) == name)
        self.show_page(self.page)
        self.sync_sites()

    def add_sites(self, site_ids):
        if self.closed or self.busy:
            return
        valid = {s["site_id"] for s in self.rows}
        self.selected_ids.update(set(site_ids) & valid)
        self.show_page(self.page)
        self.sync_sites()

    def collect_atom(self, atom):
        if not self.result or self.busy or not isinstance(atom, dict):
            return
        record = {"index": int(atom["poscar_index"]) - 1, "image": list(atom.get("image", [0, 0, 0]))}
        if record in self.manual_atoms:
            self.manual_atoms.remove(record)
        elif len(self.manual_atoms) < 8:
            self.manual_atoms.append(record)
        self.detail.set("手动位点端点：" + "；".join(f"原子 {a['index'] + 1} 镜像 {tuple(a['image'])}" for a in self.manual_atoms)
                        + "。默认取几何中心，可修改位移和接近方向后添加。")

    def add_manual(self):
        if not self.result or self.busy:
            return
        payload = deepcopy(self.result["catalog"])
        atoms = deepcopy(self.manual_atoms)
        try:
            offset = [float(v) for v in re.split(r"[,，\s]+", self.manual_offset.get().strip())]
            raw = self.manual_normal.get().strip()
            normal = None if raw == "自动" else [float(v) for v in re.split(r"[,，\s]+", raw)]
        except ValueError:
            self.status.set("中心位移和方向请使用三个数字，方向也可选择“自动”。")
            return
        from .task_store import default_store_path
        cache = default_store_path().parent / "substrate_sites"
        directory, original = self.directory, dict(self.result)
        def edit():
            from .site_catalog import add_manual_site, write_preview
            from .task_store import atomic_json
            edited = add_manual_site(payload, atoms, displacement=offset, normal=normal)
            path = cache / f"manual-{edited['content_sha256']}.json"
            atomic_json(path, edited)
            return {**original, "catalog": edited, "path": str(path), "cache_hit": False,
                    "preview": write_preview(edited, directory)}
        self.start_work(edit)

    def clear_selection(self):
        self.selected_ids.clear()
        self.show_page(self.page)
        self.sync_sites()

    def select_representatives(self):
        self.selected_ids = {s["symmetry_group"] for s in self.rows}
        self.show_page(self.page)
        self.sync_sites()
        self.status.set("已选择保守对称组代表；多齿搜索建议保留完整位点池，以覆盖不同距离和方向的组合。")

    def apply(self):
        if not self.result or self.busy:
            return
        if not self.selected_ids:
            self.status.set("请至少选择一个位点。多选表示独立候选；是否组合为多齿由结合方式决定。")
            return
        if not self.app._can_accept_drop():
            self.status.set("请等待当前生成或结果操作结束后再应用位点库。")
            return
        current = self.app._settings_snapshot()
        for key in ("poscar", "repeat", "surface_side", "seed", "off_symmetry", "site_types", "geometry_mode"):
            if current.get(key) != self.requested_values.get(key):
                self.status.set("基底或位点设置已变化，请重新分析后再应用。")
                return
        params = self.result["catalog"]["parameters"]
        # A library is an explicit source; generation checks substrate and
        # matching sampling settings again before using any saved endpoint.
        selected = self.app.values["surface_side"].get()
        side = {"上表面": "top", "下表面": "bottom", "双面": "both"}.get(selected, selected)
        if (params["side"] != side or params["off_symmetry"] != int(current["off_symmetry"])
            or params["seed"] != int(current["seed"]) or set(params["site_types"]) != set(current["site_types"])):
            self.status.set("此位点库的吸附侧、偏心采样或种子与当前设置不同，请重新分析。")
            return
        mode = {"限定结合中心池": "pool", "仅限定参考起点": "reference", "指定所选多齿组合": "combination"}[self.selection_mode.get()]
        if mode == "combination" and not 2 <= len(self.selected_ids) <= 3:
            self.status.set("指定多齿组合需要恰好选择 2–3 个位点；一般多选请使用限定结合中心池。")
            return
        self.app.values["site_catalog"].set(self.result["path"])
        self.app.values["site_sampling_policy"].set(
            "representative_first_v1" if self.sampling_policy.get() == "代表优先＋补采（实验）" else "all")
        ids = sorted(self.selected_ids)
        # Selecting the complete catalog means the entire periodic surface,
        # including long-range images required by multidentate placement.
        self.app.values["selected_site_ids"].set(",".join(ids) if len(ids) != len(self.rows) or mode == "combination" else "")
        self.app.values["site_selection_mode"].set(mode)
        self.app.values["site_combinations"].set(json.dumps([ids] if mode == "combination" else []))
        self.app.status.set("已选择基底位点库；更换分子可复用，生成前再次校验基底与拓扑。")
        self.status.set("已用于本次吸附生成；分子尚可继续输入或更换。")
        self.app.notebook.select(self.app.basic_tab)
        self.app.preview_molecule_input() if self.app.values["adsorbate"].get().strip() else self.app.preview_surface_input()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.cancel.set()
        self.window.after_cancel(self.poll_id)
        self.app.notebook.forget(self.window)
        self.window.destroy()
        directory, worker = self.directory, self.worker
        def cleanup():
            if worker is not None:
                worker.join()
            shutil.rmtree(directory, ignore_errors=True)
        threading.Thread(target=cleanup, name="site-view-cleanup", daemon=True).start()
