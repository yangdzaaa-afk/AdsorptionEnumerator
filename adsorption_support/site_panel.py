"""Independent substrate-site browser; workers exchange plain data only."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import queue
import re
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, font, ttk


TYPE_NAMES = {"ontop": "顶位", "bridge": "桥位", "hollow": "空穴位", "off_symmetry": "偏心探索"}


def site_label(site):
    return f"{TYPE_NAMES.get(site['site_type'], site['site_type'])} {site['site_index']}"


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
    selection_modes = {"pool": "限定结合中心池", "reference": "仅限定参考起点", "combination": "指定所选多齿组合"}
    image_policies = {"catalog": "位点库原像", "nearest": "相对 A 最近像"}
    sampling_policies = {"all": "稳定全池轮转", "representative_first_v1": "代表优先＋补采（实验）"}

    def __init__(self, app):
        self.app = app
        self.window = app.site_tab
        self.workspace = tempfile.TemporaryDirectory(prefix="adsorption-site-view-")
        self.directory = Path(self.workspace.name)
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.worker = None
        self.closed = self.busy = False
        self.result = None
        self.page = 0
        self.rows = []
        self.visible_rows = []
        self.selected_ids = set()
        self.scope_pending = False
        self.undo_stack, self.redo_stack = [], []
        self.active_site = None
        self._desktop_resume = None
        self._site_camera_keys = set()
        self.view_mode = tk.StringVar(self.window, value="完整位点")
        self.manual_atoms = []
        self.manual_mode = tk.BooleanVar(self.window, value=False)
        self.manual_offset = tk.StringVar(self.window, value="0,0,0")
        self.manual_normal = tk.StringVar(self.window, value="自动")
        self.box_mode = tk.BooleanVar(self.window, value=False)
        self.selection_mode = tk.StringVar(self.window, value="限定结合中心池")
        self.image_policy = tk.StringVar(self.window, value=self.image_policies["catalog"])
        self.image_text = tk.StringVar(self.window)
        self.sampling_policy = tk.StringVar(self.window, value="稳定全池轮转")
        self.filter = tk.StringVar(self.window, value="全部")
        self.status = tk.StringVar(self.window, value="先分析基底，再查看位点与接近方向；可保存供不同分子复用。")
        self.analysis_text = tk.StringVar(self.window)
        self.detail = tk.StringVar(self.window, value="点选位点查看坐标、来源和周期端点。")
        self.evidence_text = tk.StringVar(self.window)
        self.manual_text = tk.StringVar(self.window, value="未选端点")
        self.library = tk.StringVar(self.window, value="尚未分析")
        self.backends = {name: app.values[f"site_{name}"]
                         for name in ("native", "pymatgen", "voronoi", "catkit", "spatial", "acat", "autoadsorbate")}
        from .desktop_workbench import WorkspacePanes, disclosure
        from .guided_setup import _wrap, build_surface_input
        from .gui import make_embedded_preview

        panes = WorkspacePanes(self.window, widths=(285, 260))
        panes.pack(fill="both", expand=True)
        app.workspaces[str(self.window)] = panes
        left = ttk.Frame(panes.left, padding=(0, 0, 6, 0))
        left.pack(fill="both", expand=True)
        center = ttk.Frame(panes.center, padding=(4, 0))
        center.pack(fill="both", expand=True)
        right, _ = app._scrollable(panes.right)
        self.preview_host = center
        app.input_status = tk.StringVar(app.root, value="")
        self.preview = app.input_preview = make_embedded_preview(center,
            on_atom=lambda atom: app._input_atom_picked(atom, "surface"),
            on_site=self.toggle_site, on_sites=self.add_sites, on_error=app._preview_error)
        self.preview.pack(fill="both", expand=True)
        self.preview.clear("导入基底后自动分析并在此显示位点。")
        self.display_limits = ttk.Frame(center)
        self.limit_text = tk.StringVar(self.window)
        self.clear_display_button = ttk.Button(self.display_limits, text="清除显示限制",
                                                command=self.clear_display_limits)
        self.clear_display_button.pack(side="right", padx=(4, 0))
        _wrap(ttk.Label(self.display_limits, textvariable=self.limit_text, wraplength=210),
              minimum=75).pack(side="left", fill="x", expand=True)
        _wrap(ttk.Label(center, textvariable=app.input_status, wraplength=300), minimum=100).pack(fill="x")
        build_surface_input(app, left)
        libraries = ttk.Frame(left)
        libraries.pack(fill="x")
        ttk.Button(libraries, text="打开位点库…", command=self.open).pack(side="left", padx=(0, 4))
        ttk.Button(libraries, text="另存库…", command=self.save).pack(side="left")
        filters = ttk.Frame(left)
        filters.pack(fill="x", pady=(8, 2))
        ttk.Label(filters, text="显示位点").pack(side="left", padx=(0, 5))
        choice = ttk.Combobox(filters, textvariable=self.filter,
            values=("全部", *TYPE_NAMES.values()), state="readonly", width=9)
        choice.pack(side="left")
        choice.bind("<<ComboboxSelected>>", lambda _: (self.show_page(0), self.sync_sites()))
        table = ttk.Frame(left)
        table.pack(fill="both", expand=True)
        table.rowconfigure(0, weight=1)
        table.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(table, columns=("type", "atoms", "source"), show="headings", selectmode="browse", height=5)
        for name, label, width in (("type", "位点", 86), ("atoms", "组成", 55), ("source", "来源", 92)):
            self.tree.heading(name, text=label)
            self.tree.column(name, width=width, minwidth=width, stretch=name == "source")
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        horizontal.grid(row=1, column=0, sticky="ew")

        def scroll_columns(first, last):
            horizontal.set(first, last)
            if float(first) > 0 or float(last) < 1:
                horizontal.grid()
            else:
                horizontal.grid_remove()

        self.tree.configure(yscrollcommand=scroll.set, xscrollcommand=scroll_columns)
        self.tree.bind("<<TreeviewSelect>>", self.selected)
        self.tree.bind("<ButtonRelease-1>", self.tree_clicked)
        self.tree.bind("<space>", self.tree_space)
        self.pages = ttk.Frame(left)
        ttk.Button(self.pages, text="‹", width=3, command=lambda: self._turn_page(-1)).pack(side="left")
        ttk.Button(self.pages, text="›", width=3, command=lambda: self._turn_page(1)).pack(side="left", padx=3)
        self.page_text = tk.StringVar(self.window)
        ttk.Label(self.pages, textvariable=self.page_text).pack(side="left", padx=4)

        right.columnconfigure(0, weight=1)
        summary = ttk.Frame(right, padding=(6, 2))
        summary.grid(row=0, column=0, sticky="ew")
        self.selection_text = tk.StringVar(self.window, value="已选 0 个位点")
        ttk.Label(summary, textvariable=self.selection_text, font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        ttk.Combobox(summary, textvariable=self.selection_mode, state="readonly", width=20,
            values=tuple(self.selection_modes.values())).pack(fill="x", pady=3)
        self.image_box = ttk.Frame(summary)
        ttk.Label(self.image_box, text="伙伴镜像 (a,b) 与位点中心间距").pack(anchor="w")
        ttk.Combobox(self.image_box, textvariable=self.image_policy, state="readonly", width=18,
                     values=tuple(self.image_policies.values())).pack(fill="x", pady=2)
        _wrap(ttk.Label(self.image_box, textvariable=self.image_text, wraplength=205,
                        justify="left"), minimum=100).pack(fill="x")
        self.full_button = ttk.Button(summary, text="改用完整位点池", command=lambda: self.apply(full_pool=True), state="disabled")
        self.full_button.pack(fill="x", pady=(3, 6))
        _wrap(ttk.Label(summary, textvariable=self.status, wraplength=222), minimum=120).pack(fill="x")

        properties = ttk.LabelFrame(right, text="当前位点", padding=8)
        properties.grid(row=1, column=0, sticky="ew", pady=(7, 0))
        properties.columnconfigure(0, weight=1)
        _wrap(ttk.Label(properties, textvariable=self.detail, wraplength=205, justify="left"), minimum=85).grid(
            row=0, column=0, sticky="ew")
        self.evidence = disclosure(properties, "环境与探针", row=1, column=0, sticky="ew", pady=(3, 0))
        _wrap(ttk.Label(self.evidence, textvariable=self.evidence_text, wraplength=185, justify="left"), minimum=65).pack(fill="x")
        self.evidence.master.grid_remove()

        view = disclosure(right, "显示与批量选择", row=2, column=0, sticky="ew", pady=(5, 0))
        display = ttk.Combobox(view, textvariable=self.view_mode, state="readonly", width=17,
            values=("完整位点", "当前列表页", "严格代表", "近似代表", "当前等价组"))
        display.pack(fill="x", pady=3)
        display.bind("<<ComboboxSelected>>", lambda _: self.sync_sites())
        ttk.Checkbutton(view, text="拖动框选位点", variable=self.box_mode).pack(anchor="w")
        for label, action in (("选中当前类型", self.select_filtered), ("反选当前类型", self.invert_filtered),
                              ("清空选择", self.clear_selection), ("选中当前严格等价组", self.select_current_group),
                              ("选中所有严格组代表", self.select_representatives)):
            ttk.Button(view, text=label, command=action).pack(fill="x", pady=2)
        manual = disclosure(right, "添加手动位点", row=3, column=0, sticky="ew", pady=(5, 0))
        self.manual_options = manual
        ttk.Checkbutton(manual, text="点选基底原子", variable=self.manual_mode).grid(row=0, column=0, columnspan=2, sticky="w")
        for row, label, variable in ((1, "位移 / Å", self.manual_offset), (2, "方向", self.manual_normal)):
            ttk.Label(manual, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(manual, textvariable=variable, width=12).grid(row=row, column=1, sticky="ew")
        ttk.Button(manual, text="由所选端点新增", command=self.add_manual).grid(row=3, column=0, columnspan=2, sticky="w", pady=3)
        _wrap(ttk.Label(manual, textvariable=self.manual_text, wraplength=185, justify="left"), minimum=65).grid(
            row=4, column=0, columnspan=2, sticky="ew")

        engines = disclosure(right, "枚举来源与预算", row=4, column=0, sticky="ew", pady=(5, 0))
        self.engine_options = engines
        self.engine_widgets = []
        for name, label in (("native", "自有几何"), ("pymatgen", "pymatgen ASF"),
                            ("voronoi", "Voronoi"), ("catkit", "CatKit"), ("spatial", "三维探针"),
                            ("acat", "ACAT"), ("autoadsorbate", "AutoAdsorbate")):
            button = ttk.Checkbutton(engines, text=label, variable=self.backends[name])
            button.pack(anchor="w")
            self.engine_widgets.append(button)
        ttk.Combobox(engines, textvariable=self.sampling_policy, state="readonly", width=17,
            values=tuple(self.sampling_policies.values())).pack(fill="x", pady=3)
        self.run_button = ttk.Button(engines, text="重新分析", command=self.analyze)
        self.run_button.pack(fill="x", pady=2)
        self.cancel_button = ttk.Button(engines, text="停止分析", command=self.cancel.set, state="disabled")
        self.cancel_button.pack(fill="x", pady=2)
        _wrap(ttk.Label(engines, textvariable=self.analysis_text, wraplength=200, justify="left"), minimum=85).pack(fill="x")
        _wrap(ttk.Label(engines, textvariable=self.library, wraplength=200), minimum=120).pack(fill="x", pady=3)
        self.poll_id = None
        self.selection_mode.trace_add("write", self.scope_edited)
        self.image_policy.trace_add("write", self.scope_edited)
        self.sampling_policy.trace_add("write", self.scope_edited)
        self._pick_tools = (self.box_mode, self.manual_mode, app.region_options_open)
        for tool in self._pick_tools:
            tool.trace_add("write", lambda *_, control=tool: self._pick_tool_changed(control))

    def _pick_tool_changed(self, control):
        if self.closed:
            return
        if control.get():
            for tool in self._pick_tools:
                if tool is not control and tool.get():
                    tool.set(False)
            self.preview.set_site_pick_mode("box" if control is self.box_mode else "atom")
        elif not any(tool.get() for tool in self._pick_tools):
            self.preview.set_site_pick_mode("site")

    def restore_camera_state(self, state):
        cameras = state.get("cameras")
        if isinstance(cameras, dict):
            self._site_camera_keys.update(cameras)
        self.preview.restore_state(state)

    def desktop_draft(self, pending=None):
        draft = {"site_page": self.page, "site_active_id": self.active_site,
                 "site_manual_draft": self._manual_draft(),
                 "site_view_catalog": self.result["path"] if self.result else None,
                 "site_scope_pending": self.scope_pending, "site_draft_mode": self.selection_mode.get(),
                 "site_draft_image_policy": self.image_policy.get(),
                 "site_draft_sampling": self.sampling_policy.get(), "site_draft_ids": sorted(self.selected_ids),
                 "site_source": self.app.values["poscar"].get()}
        resume = self._desktop_resume or pending
        if self.result is None and resume is not None and not self.cancel.is_set():
            source_key, _, saved = resume
            if source_key == self.app._surface_input_key():
                return {key: saved.get(key, value) for key, value in draft.items()}
        return draft

    def _manual_draft(self):
        if self.result is None:
            return None
        return {"catalog_sha256": self.result["catalog"]["content_sha256"],
                "atoms": deepcopy(self.manual_atoms), "offset": self.manual_offset.get(),
                "normal": self.manual_normal.get(), "picking": self.manual_mode.get(),
                "visible": bool(self.manual_options.winfo_manager())}

    def _restore_desktop_draft(self, saved):
        active = saved.get("site_active_id")
        if isinstance(active, str):
            self.active_site = active
        page = saved.get("site_page")
        if type(page) is int and page >= 0:
            self.page = page
        ids = saved.get("site_draft_ids")
        if isinstance(ids, list):
            self.selected_ids.update(site_id for site_id in ids if isinstance(site_id, str))
        if saved.get("site_draft_mode") in self.selection_modes.values():
            self.selection_mode.set(saved["site_draft_mode"])
        if saved.get("site_draft_image_policy") in self.image_policies.values():
            self.image_policy.set(saved["site_draft_image_policy"])
        if saved.get("site_draft_sampling") in self.sampling_policies.values():
            self.sampling_policy.set(saved["site_draft_sampling"])
        self.scope_pending = saved.get("site_scope_pending") is True
        self._restore_manual_draft(saved.get("site_manual_draft"))

    def _restore_manual_draft(self, draft):
        payload = self.result["catalog"]
        if not isinstance(draft, dict) or draft.get("catalog_sha256") != payload["content_sha256"]:
            return
        atoms, offset, normal = draft.get("atoms"), draft.get("offset"), draft.get("normal")
        if not isinstance(atoms, list) or len(atoms) > 8 or not isinstance(offset, str) or not isinstance(normal, str):
            return
        size = len(payload["structure"]["sites"])
        pbc = payload["structure"]["lattice"]["pbc"]
        endpoints = set()
        for atom in atoms:
            if not isinstance(atom, dict):
                return
            index, image = atom.get("index"), atom.get("image")
            if (type(index) is not int or not 0 <= index < size or not isinstance(image, list)
                    or len(image) != 3 or any(type(value) is not int for value in image)
                    or image[2] or any(value and not periodic for value, periodic in zip(image, pbc))):
                return
            endpoints.add((index, tuple(image)))
        if len(endpoints) != len(atoms):
            return
        self.manual_atoms = [{"index": atom["index"], "image": atom["image"][:]} for atom in atoms]
        self.manual_offset.set(offset)
        self.manual_normal.set(normal)
        self.manual_mode.set(draft.get("picking") is True)
        self.manual_options.reveal(self.manual_mode.get() or draft.get("visible") is True)
        self._show_manual_endpoints()

    def mount_preview(self, *, reload=False):
        if self.closed:
            return
        if not self.result:
            return
        path, metadata = self.result["preview"]
        if reload or getattr(self.preview, "_path", None) != str(Path(path).resolve()):
            key = f"surface|{self.source_key}"
            self.preview.load(path, metadata, camera_key=key)
            self.sync_sites()
            focus = getattr(self.preview, "choose_focus", None)
            if key not in self._site_camera_keys and callable(focus):
                focus("sites")
            self._site_camera_keys.add(key)

    def sync_sites(self):
        mode = self.view_mode.get()
        visible = None
        highlighted = []
        if mode in {"严格代表", "近似代表"}:
            field = "exact_equivalence_id" if mode == "严格代表" else "approximate_equivalence_id"
            visible = sorted({s[field] for s in self.rows})
        elif mode == "当前等价组":
            active = next((site for site in self.rows if site["site_id"] == self.active_site), None)
            if active is not None:
                highlighted = sorted(site["site_id"] for site in self.rows
                                     if site["exact_equivalence_id"] == active["exact_equivalence_id"])
                visible = highlighted
        if mode == "当前列表页":
            visible = [site["site_id"] for site in self.visible_rows]
        elif self.filter.get() != "全部":
            matching = self.filtered_ids()
            visible = sorted(matching if visible is None else matching.intersection(visible))
        limits = []
        if self.filter.get() != "全部":
            limits.append(self.filter.get())
        if mode != "完整位点":
            limits.append(mode if mode != "当前等价组" or highlighted else "尚未指定等价组")
        if limits and self.rows:
            matched = len(self.rows) if visible is None else len(visible)
            hidden = 0 if visible is None else len(self.selected_ids.difference(visible))
            reason = " ∩ ".join(limits)
            if not matched:
                reason += " 无匹配"
            selection = f" · 隐藏的 {hidden} 个勾选仍有效" if hidden else ""
            self.limit_text.set(f"三维筛选 {matched}/{len(self.rows)} · {reason}{selection}")
            self.display_limits.pack(before=self.preview, fill="x", pady=(0, 4))
        else:
            self.display_limits.pack_forget()
        self.preview.select_site(self.active_site, selected_ids=sorted(self.selected_ids),
                                 visible_ids=visible, highlighted_ids=highlighted)

    def clear_display_limits(self):
        self.filter.set("全部")
        self.view_mode.set("完整位点")
        active_index = next((i for i, s in enumerate(self.rows) if s["site_id"] == self.active_site), 0)
        self.show_page(active_index // self.page_size)
        self.sync_sites()

    def select_current_group(self):
        active = next((s for s in self.rows if s["site_id"] == self.active_site), None)
        if active:
            self.change_selection(self.selected_ids | {s["site_id"] for s in self.rows
                                                       if s["exact_equivalence_id"] == active["exact_equivalence_id"]})

    def invalidate(self, *, clear_applied=False):
        if self.busy:
            self.cancel.set()
        self.result = self.active_site = None
        self.rows = []
        self.display_limits.pack_forget()
        self.selected_ids.clear()
        self.image_policy.set(self.image_policies["catalog"])
        self.scope_pending = False
        self.manual_atoms.clear()
        self._show_manual_endpoints()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.library.set("尚未分析")
        self.analysis_text.set("")
        self.status.set("基底或位点设置已变化，旧位点已清除。")
        self._show_site_details("点选位点查看坐标、来源和周期端点。")
        self.show_page(0)
        self.refresh_actions()
        if clear_applied:
            for field, value in (("site_catalog", ""), ("selected_site_ids", ""), ("site_combinations", "[]"),
                                 ("site_selection_mode", "pool"), ("site_image_policy", "catalog")):
                self.app.values[field].set(value)

    def _image_choice(self):
        if self.selection_mode.get() == self.selection_modes["reference"]:
            return "catalog"
        return next(key for key, label in self.image_policies.items() if label == self.image_policy.get())

    def _show_images(self):
        policy = self._image_choice()
        if (not self.result or self.selection_mode.get() == self.selection_modes["reference"]
                or (policy == "catalog" and not 2 <= len(self.selected_ids) <= 3)):
            self.image_box.pack_forget()
            return
        lattice = self.result["catalog"]["structure"]["lattice"]
        if not any(lattice["pbc"][:2]):
            self.image_box.pack_forget()
            return
        from .site_constraints import image_summary, relative_site_images
        self.image_box.pack(before=self.full_button, fill="x", pady=3)
        chosen = [s for s in self.rows if s["site_id"] in self.selected_ids]
        if not 2 <= len(chosen) <= 3:
            self.image_text.set("最近像需选 2–3 个位点，其他范围请改用位点库原像。")
            return
        images = relative_site_images(chosen, lattice["matrix"], lattice["pbc"], policy)
        self.image_text.set(image_summary(images))

    def refresh_actions(self):
        available = self.result is not None and not self.busy
        self._show_images()
        self.selection_text.set(f"已选 {len(self.selected_ids)} / {len(self.rows)} 个位点")
        self.full_button.configure(state="normal" if available and self.selected_ids else "disabled")
        if not self.app.values["poscar"].get().strip():
            label = "选择基底文件…"
        elif available:
            label = f"使用选中的 {len(self.selected_ids)} 个位点 →" if self.selected_ids else "使用完整位点池 →"
        else:
            label = "吸附物 →"
        self.app.next_substrate_button.configure(text=label)

    def continue_to_molecule(self):
        if not self.app.values["poscar"].get().strip():
            self.app._browse_poscar()
        elif self.result is None or self.busy:
            self.app.notebook.select(self.app.basic_tab)
        elif not self.apply(full_pool=not self.selected_ids):
            self.app.status.set(self.status.get())

    def scope_edited(self, *_args):
        if self.result is not None:
            self.scope_pending = True
            self._show_images()

    def restore_scope(self, values):
        self.selected_ids.clear()
        mode = "pool"
        policy = "catalog"
        if self.result and values["site_catalog"] == self.result["path"]:
            ids = set(re.split(r"[,，\s]+", values["selected_site_ids"]))
            self.selected_ids.update(site["site_id"] for site in self.rows if site["site_id"] in ids)
            mode = values["site_selection_mode"]
            policy = values["site_image_policy"]
        self.selection_mode.set(self.selection_modes.get(mode, self.selection_modes["pool"]))
        self.image_policy.set(self.image_policies.get(policy, self.image_policies["catalog"]))
        self.sampling_policy.set(self.sampling_policies.get(values["site_sampling_policy"], self.sampling_policies["all"]))
        self.scope_pending = False
        self.undo_stack.clear()
        self.redo_stack.clear()

    def change_selection(self, selection):
        if self.busy or selection == self.selected_ids:
            return
        self.undo_stack.append(self.selected_ids.copy())
        self.undo_stack = self.undo_stack[-100:]
        self.redo_stack.clear()
        self._set_selection(selection)

    def _set_selection(self, selection):
        changed = self.selected_ids ^ selection
        self.selected_ids = selection
        self.scope_edited()
        for site in self.visible_rows:
            site_id = site["site_id"]
            if site_id in changed:
                self.tree.set(site_id, "type", self._row_label(site))
        self.sync_sites()
        self.refresh_actions()

    def selection_history(self, *, redo=False):
        prior, after = (self.redo_stack, self.undo_stack) if redo else (self.undo_stack, self.redo_stack)
        if prior and not self.busy:
            after.append(self.selected_ids)
            self._set_selection(prior.pop())
        elif not redo:
            self.app.undo_input_pick()

    def start_work(self, callback):
        if self.busy:
            return
        self.busy = True
        self.cancel.clear()
        self.run_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.refresh_actions()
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
        self.poll_id = self.app.root.after(80, self.poll)

    def matches_settings(self, values):
        common = ("poscar", "repeat", "surface_side", "seed", "off_symmetry", "site_types", "geometry_mode",
                  *[f"site_{name}" for name in self.backends])
        if any(values.get(key) != self.requested_values.get(key) for key in common):
            return False
        try:
            current = json.loads(values.get("backend_json") or "{}")
            before = json.loads(self.requested_values.get("backend_json") or "{}")
        except (TypeError, ValueError):
            return False
        return all(current.get(key) == before.get(key) for key in ("catkit_python", "catkit_path", "max_image_extent"))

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
        if path:
            self.open_catalog(path)

    def open_catalog(self, path, *, desktop=None):
        if self.busy:
            return
        values = deepcopy(self.app._settings_snapshot())
        directory = self.directory
        def load():
            from .site_catalog import prepare_substrate, validate_catalog, write_preview
            raw = values["repeat"]
            repeat = tuple(int(v) for v in re.split(r"[,，\s]+", raw)) if isinstance(raw, str) else raw
            from .gui import GEOMETRY_MODES
            mode = {label: key for key, label in GEOMETRY_MODES.items()}.get(values["geometry_mode"], values["geometry_mode"])
            slab, check, mapping = prepare_substrate(values["poscar"], repeat=repeat, mode=mode)
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            validate_catalog(payload, slab)
            return {"path": path, "catalog": payload, "cache_hit": True, "surface_preflight": check,
                    "input_mapping": mapping, "preview": write_preview(payload, directory)}
        self.requested_values = values
        self.source_key = self.app._surface_input_key()
        self._desktop_resume = (self.source_key, path, desktop) if desktop is not None else None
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
        self.poll_id = None
        if self.closed:
            return
        try:
            result, error = self.events.get_nowait()
        except queue.Empty:
            pass
        else:
            resume, self._desktop_resume = self._desktop_resume, None
            self.busy = False
            self.run_button.configure(state="normal")
            self.cancel_button.configure(state="disabled")
            for widget in self.engine_widgets:
                widget.configure(state="normal")
            if self.source_key != self.app._surface_input_key() or not self.matches_settings(self.app._settings_snapshot()):
                self.invalidate()
                self.status.set("基底或分析设置已变化，已忽略旧结果，请重新分析。")
            elif error:
                if resume is not None and not self.cancel.is_set():
                    self.invalidate(clear_applied=True)
                    self.analyze()
                    self.app.status.set(f"原位点库无法恢复。{error}")
                    return
                self.status.set("位点分析未完成：" + error)
                self.refresh_actions()
            elif not self.cancel.is_set():
                self.result = result
                payload = result["catalog"]
                self.rows = payload["sites"]
                if resume is not None:
                    self._restore_desktop_draft(resume[2])
                table_font = font.nametofont("TkDefaultFont", root=self.window)
                sources = {"+".join(site["sources"]) for site in self.rows}
                source_width = max(92, max(map(table_font.measure, sources), default=0) + 14)
                self.tree.column("source", width=source_width, minwidth=source_width)
                valid_ids = {site["site_id"] for site in self.rows}
                if self.active_site not in valid_ids:
                    self.active_site = None
                    self._show_site_details("点选位点查看坐标、来源和周期端点。")
                else:
                    self._inspect_site(next(site for site in self.rows if site["site_id"] == self.active_site))
                applied = self.app.values["site_catalog"].get() == result["path"]
                if applied and not self.scope_pending:
                    self.restore_scope(self.app._settings_snapshot())
                else:
                    self.selected_ids.intersection_update(valid_ids)
                self.show_page(self.page)
                self.mount_preview(reload=True)
                counts = "、".join(f"{TYPE_NAMES.get(k, k)} {v}" for k, v in payload["summary"]["by_type"].items())
                failures = [name for name, faces in payload["diagnostics"].get("backends", {}).items()
                            if faces.get("status") in {"failed", "dependency_missing"} or any(
                                isinstance(entry, dict) and entry.get("status") in {"failed", "dependency_missing"} for entry in faces.values())]
                note = "复用缓存" if result["cache_hit"] else "分析完成"
                if len(self.rows) > 2000:
                    note += "。三维最多显示 2000 点，可在「显示与批量选择」切换到「当前列表页」。"
                details = (f"{counts}\n严格组 {payload['summary']['symmetry_groups']} · "
                           f"近似组 {payload['summary'].get('approximate_groups', len(self.rows))}\n"
                           "完整空间覆盖率未测量。三维最多显示 2000 点，列表保留全部。")
                if failures:
                    note += f" · {len(failures)} 个来源未完成"
                    details += "\n未完成来源 " + "、".join(failures)
                self.status.set(note)
                self.analysis_text.set(details)
                self.library.set("位点库：" + result["path"])
            self.refresh_actions()
        if self.busy:
            self.poll_id = self.app.root.after(80, self.poll)

    def _turn_page(self, step):
        self.show_page(self.page + step)
        if self.view_mode.get() == "当前列表页":
            self.sync_sites()

    def show_page(self, page):
        rows = self._filtered_sites()
        if len(rows) > self.page_size:
            self.pages.pack(before=self.tree.master, fill="x", pady=(0, 3))
        else:
            self.pages.pack_forget()
        self.page = max(0, min(page, (len(rows) - 1) // self.page_size))
        self.visible_rows = rows[self.page * self.page_size:(self.page + 1) * self.page_size]
        if self.visible_rows:
            # Reserve the check mark before selection so toggling never shifts the columns.
            table_font = font.nametofont("TkDefaultFont", root=self.tree)
            width = max(table_font.measure("✓ " + site_label(site)) for site in self.visible_rows) + 14
            if width > self.tree.column("type", "minwidth"):
                self.tree.column("type", minwidth=width, width=max(width, self.tree.column("type", "width")))
        self.tree.delete(*self.tree.get_children())
        for site in self.visible_rows:
            composition = Counter(a["element"] for a in site["surface_atoms"])
            label = "".join(f"{k}{v if v != 1 else ''}" for k, v in sorted(composition.items()))
            self.tree.insert("", "end", iid=site["site_id"], values=(
                self._row_label(site), label, "+".join(site["sources"])))
        if self.active_site and self.tree.exists(self.active_site):
            self.tree.selection_set(self.active_site)
            self.tree.focus(self.active_site)
        self.page_text.set(f"{self.page + 1}/{max(1, (len(rows) + self.page_size - 1) // self.page_size)} 页 · {len(rows)} 位点")

    def _row_label(self, site):
        return ("✓ " if site["site_id"] in self.selected_ids else "") + site_label(site)

    def selected(self, _event=None):
        selection = self.tree.selection()
        if not selection or selection[0] == self.active_site:
            return
        site = next(s for s in self.visible_rows if s["site_id"] == selection[0])
        self._inspect_site(site)
        self.sync_sites()

    def _inspect_site(self, site):
        self.active_site = site["site_id"]
        endpoints = "\n".join(f"#{a['index'] + 1} {a['element']} · 镜像 {tuple(a['image'])}" for a in site["surface_atoms"])
        point = ", ".join(f"{v:.3f}" for v in site["coordinate"])
        from .site_backends import quality_label
        self._show_site_details(
            f"{site_label(site)}\n实际坐标 / Å\n{point}\n来源 {'、'.join(site['sources'])}\n"
            f"局部方向 {len(site['normals'])} 个\n端点\n{endpoints}",
            f"{quality_label(site)}\n\n{site['environment']}\n位点 ID  {site['site_id']}\n编号仅用于本次位点库。",
        )

    def _show_site_details(self, text, evidence=""):
        self.detail.set(text)
        self.evidence_text.set(evidence)
        if evidence:
            self.evidence.master.grid()
        else:
            self.evidence.reveal(False)
            self.evidence.master.grid_remove()

    def tree_clicked(self, event):
        site_id = self.tree.identify_row(event.y)
        if site_id:
            self.toggle_site(site_id)

    def tree_space(self, _event):
        if selection := self.tree.selection():
            self.toggle_site(selection[0])
        return "break"

    def toggle_site(self, site_id):
        if self.busy or not self.result:
            return
        site = next((site for site in self.rows if site["site_id"] == site_id), None)
        if site is None:
            return
        self._inspect_site(site)
        if not self.tree.exists(site_id):
            for index, row in enumerate(self._filtered_sites()):
                if row["site_id"] == site_id:
                    self.show_page(index // self.page_size)
                    break
        if self.tree.exists(site_id):
            if self.tree.selection() != (site_id,):
                self.tree.selection_set(site_id)
            self.tree.focus(site_id)
            self.tree.see(site_id)
        self.change_selection(self.selected_ids ^ {site_id})

    def _filtered_sites(self):
        name = self.filter.get()
        return [site for site in self.rows if name == "全部" or TYPE_NAMES.get(site["site_type"]) == name]

    def filtered_ids(self):
        return {site["site_id"] for site in self._filtered_sites()}

    def select_filtered(self):
        self.change_selection(self.selected_ids | self.filtered_ids())

    def invert_filtered(self):
        self.change_selection(self.selected_ids ^ self.filtered_ids())

    def add_sites(self, site_ids):
        if self.closed or self.busy:
            return
        valid = {s["site_id"] for s in self.rows}
        self.change_selection(self.selected_ids | (set(site_ids) & valid))

    def collect_atom(self, atom):
        if not self.result or self.busy or not isinstance(atom, dict):
            return
        record = {"index": int(atom["poscar_index"]) - 1, "image": list(atom.get("image", [0, 0, 0]))}
        if record in self.manual_atoms:
            self.manual_atoms.remove(record)
        elif len(self.manual_atoms) < 8:
            self.manual_atoms.append(record)
        self._show_manual_endpoints()

    def _show_manual_endpoints(self):
        endpoints = "\n".join(f"原子 #{a['index'] + 1} · 镜像 {tuple(a['image'])}" for a in self.manual_atoms)
        self.manual_text.set(f"端点（默认取几何中心）\n{endpoints}" if endpoints else "未选端点")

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
        self.change_selection(set())

    def select_representatives(self):
        self.change_selection({s["symmetry_group"] for s in self.rows})
        self.status.set("已选择保守对称组代表；多齿搜索建议保留完整位点池，以覆盖不同距离和方向的组合。")

    def scope_settings(self, current, *, full_pool=False):
        if self.busy:
            raise ValueError("请等位点分析完成后再使用搜索范围。")
        if not self.result:
            raise ValueError(self.status.get())
        if not self.selected_ids and not full_pool:
            raise ValueError("请至少选择一个位点，或返回基底页明确使用完整位点池。")
        if not self.matches_settings(current):
            raise ValueError("基底或位点设置已变化，请重新分析后再应用。")
        params = self.result["catalog"]["parameters"]
        # A library is an explicit source; generation checks substrate and
        # matching sampling settings again before using any saved endpoint.
        selected = current["surface_side"]
        side = {"上表面": "top", "下表面": "bottom", "双面": "both"}.get(selected, selected)
        if (params["side"] != side or params["off_symmetry"] != int(current["off_symmetry"])
            or params["seed"] != int(current["seed"]) or set(params["site_types"]) != set(current["site_types"])):
            raise ValueError("此位点库的吸附侧、偏心采样或种子与当前设置不同，请重新分析。")
        mode = "pool" if full_pool else next(key for key, label in self.selection_modes.items()
                                                if label == self.selection_mode.get())
        if mode == "combination" and not 2 <= len(self.selected_ids) <= 3:
            raise ValueError("指定多齿组合需要恰好选择 2–3 个位点。一般多选请使用限定结合中心池。")
        sampling = next(key for key, label in self.sampling_policies.items() if label == self.sampling_policy.get())
        # The complete pool includes long-range images used by multidentate placement.
        ids = [] if full_pool else sorted(self.selected_ids)
        image_policy = "catalog" if full_pool else self._image_choice()
        if image_policy == "nearest" and not 2 <= len(ids) <= 3:
            raise ValueError("最近像需选 2–3 个位点，其他范围请改用位点库原像。")
        return {"site_catalog": self.result["path"], "site_sampling_policy": sampling,
                "selected_site_ids": ",".join(ids), "site_selection_mode": mode,
                "site_image_policy": image_policy,
                "site_combinations": json.dumps([ids] if mode == "combination" else [])}

    def apply(self, *, full_pool=False, advance=True):
        if not self.app._can_accept_drop():
            self.status.set("请等待当前生成或结果操作结束后再应用位点库。")
            return
        try:
            scope = self.scope_settings(self.app._settings_snapshot(), full_pool=full_pool)
        except ValueError as error:
            self.status.set(str(error))
            return
        if full_pool:
            self.change_selection(set())
            self.selection_mode.set(self.selection_modes["pool"])
            self.image_policy.set(self.image_policies["catalog"])
        self.scope_pending = False
        for field, value in scope.items():
            self.app.values[field].set(value)
        self.status.set("当前任务使用完整位点库。" if full_pool else f"当前任务使用 {len(self.selected_ids)} 个指定位置。")
        self.app.status.set(self.status.get())
        if advance:
            self.app.notebook.select(self.app.basic_tab)
        return True

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.cancel.set()
        if self.poll_id is not None:
            self.app.root.after_cancel(self.poll_id)
        workspace, worker = self.workspace, self.worker
        def cleanup():
            if worker is not None:
                worker.join()
            workspace.cleanup()
        threading.Thread(target=cleanup, name="site-view-cleanup", daemon=True).start()
