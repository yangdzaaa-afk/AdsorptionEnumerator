"""Progressive disclosure for the existing desktop preparation workflow.

The widgets share AdsorptionApp's variables and callbacks. This module never
chooses sampling defaults, resolves a molecule, or starts a worker.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


def _set_text(variable, text):
    """Keep identical display text from invalidating Tk's text layout."""
    if variable.get() != text:
        variable.set(text)


def _wrap(label, minimum=140, *, inset=0):
    last_width = None

    def resized(event=None):
        nonlocal last_width
        width = event.width if event is not None else label.winfo_width()
        if width <= 1 or not label.winfo_ismapped():
            return
        width = max(minimum, width - inset)
        if width != last_width:
            last_width = width
            label.configure(wraplength=width)

    label.bind("<Configure>", resized)
    label.bind("<Map>", lambda _event: resized())
    return label


def _input_field(app, parent, field, title, button):
    """Stack the label above its field so a narrow input pane stays usable."""
    parent.columnconfigure(0, weight=1)
    _wrap(ttk.Label(parent, text=title), minimum=80).grid(
        row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))
    entry = ttk.Entry(parent, textvariable=app.values[field], width=18)
    entry.grid(row=1, column=0, sticky="ew")
    browse = ttk.Button(parent, text=button[0], command=button[1])
    browse.grid(row=1, column=1, padx=(6, 0))
    app._entries[field] = entry
    app._editable.extend((entry, browse))
    return entry


def open_region_options(app):
    """Open the surface region controls and enable atom picking."""
    app.region_options_open.set(True)
    app.notebook.select(app.site_tab)


def refresh_input_context(app):
    """Only show molecular disambiguation controls when they apply."""
    value = str(app.values["adsorbate"].get()).strip()
    for code in ("co", "no"):
        choices = getattr(app, code + "_choices", None)
        if choices is not None:
            if value.casefold() == code:
                choices.grid()
            else:
                choices.grid_remove()
    if hasattr(app, "component_area"):
        base = value.split("::component=", 1)[0]
        component_path = str(getattr(app, "_component_path", ""))
        applicable = bool(getattr(app, "_component_options", None)) and base == component_path
        if applicable:
            app.component_area.grid()
        else:
            app.component_area.grid_remove()
    if hasattr(app, "selection_scope_text"):
        region = str(app.values["surface_region_indices"].get()).strip()
        anchors = str(app.values["anchors"].get()).strip()
        required = str(app.values["required_anchor_indices"].get()).strip()
        region_label = f"指定原子 {region}" if region else "整个所选表面"
        anchor_label = {"heavy": "允许非氢原子", "all": "允许所有原子（含 H）"}.get(anchors, f"允许原子 {anchors}")
        if required:
            anchor_label += f"；必须同时结合 {required}"
        _set_text(app.selection_scope_text, f"搜索区域：{region_label}\n结合原子：{anchor_label}")


def build_surface_input(app, parent):
    from .gui import SURFACE_SIDES

    surface = ttk.LabelFrame(parent, text="基底文件", padding=8)
    surface.pack(fill="x", pady=(0, 8))
    app.surface_input_card = surface
    _input_field(app, surface, "poscar", "POSCAR / CONTCAR", ("选择文件…", app._browse_poscar))
    app.surface_drop_zone = _wrap(ttk.Label(surface, textvariable=app.file_drop_text,
                                           style="FileDrop.TLabel", wraplength=225, justify="center"), inset=16)
    app.surface_drop_zone.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
    app.surface_check_label = _wrap(ttk.Label(surface, textvariable=app.surface_check_text,
                                             wraplength=225, justify="left"))
    app.surface_check_label.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(5, 0))
    ttk.Button(surface, text="检查依据", command=app.show_surface_diagnostics).grid(
        row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
    side = ttk.Frame(surface)
    side.grid(row=5, column=0, columnspan=2, sticky="ew")
    side.columnconfigure(1, weight=1)
    app._choice(side, 0, "surface_side", "吸附侧", SURFACE_SIDES)
    app.region_options_open = tk.BooleanVar(app.root, value=False)
    app.region_toggle = ttk.Checkbutton(surface, text="点选表面原子限定区域", variable=app.region_options_open)
    app.region_toggle.grid(row=7, column=0, columnspan=2, sticky="w", pady=(5, 0))
    app._editable.append(app.region_toggle)
    app.region_options = ttk.Frame(surface)
    app.region_options.grid(row=8, column=0, columnspan=2, sticky="ew")
    app.region_options.columnconfigure(1, weight=1)
    app._entry(app.region_options, 0, "surface_region_indices", "原子编号")
    app._choice(app.region_options, 2, "surface_region_rule", "多中心", {"any": "至少一个在区内", "all": "全部在区内"})
    ttk.Button(app.region_options, text="清空区域", command=lambda: app.clear_input_pick("surface")).grid(
        row=3, column=0, columnspan=2, sticky="w", pady=3)
    app.selection_mode_text = tk.StringVar(app.root)
    _wrap(ttk.Label(app.region_options, textvariable=app.selection_mode_text, wraplength=200)).grid(
        row=4, column=0, columnspan=2, sticky="ew")
    app.region_options.grid_remove()
    app.region_options_open.trace_add("write", lambda *_: show_region_options(app))
    return surface


def show_region_options(app):
    if app.region_options_open.get():
        app.region_options.grid()
    else:
        app.region_options.grid_remove()


def build_preparation(app):
    """Keep molecule input, the drawing, and its 3D anchor view in one workspace."""
    from .desktop_workbench import WorkspacePanes
    from .gui import make_embedded_preview

    panes = WorkspacePanes(app.basic_tab, widths=(250, 235))
    panes.pack(fill="both", expand=True)
    app.workspaces[str(app.basic_tab)] = panes
    molecule = ttk.LabelFrame(panes.left, text="本次吸附物", padding=8)
    molecule.pack(fill="x", pady=(0, 8))
    app.molecule_input_card = molecule
    _input_field(app, molecule, "adsorbate", "名称、SMILES、CAS 或文件", ("选文件…", app._browse_molecule))
    _wrap(ttk.Label(molecule, textvariable=app.input_identity, wraplength=220, justify="left")).grid(
        row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
    app.co_choices, app.no_choices = ttk.Frame(molecule), ttk.Frame(molecule)
    for frame, code, name, other in ((app.co_choices, "CO", "一氧化碳 CO", "甲醇 CH₃OH"),
                                     (app.no_choices, "NO", "一氧化氮 NO", "羟胺 NH₂OH")):
        frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=4)
        for label, value in ((name, f"name:{code}"), (f"SMILES {other}", f"smiles:{code}")):
            button = ttk.Button(frame, text=label, command=lambda selected=value: app.values["adsorbate"].set(selected))
            button.pack(anchor="w", pady=2)
            app._editable.append(button)
    app.component_area = ttk.Frame(molecule)
    app.component_area.grid(row=4, column=0, columnspan=2, sticky="ew", pady=4)
    ttk.Label(app.component_area, text="文件中的分子组分").pack(anchor="w")
    app.component_combo = ttk.Combobox(app.component_area, state="readonly", values=(), width=16)
    app.component_combo.pack(fill="x")
    app.component_combo.bind("<<ComboboxSelected>>", app._choose_component)
    app._editable.append(app.component_combo)
    app._readonly.append(app.component_combo)

    center = ttk.Frame(panes.center)
    center.pack(fill="both", expand=True)
    switch = ttk.Frame(center, padding=(8, 0))
    switch.pack(fill="x")
    scene = ttk.Frame(center)
    scene.pack(fill="both", expand=True)
    scene.rowconfigure(0, weight=1)
    scene.columnconfigure(0, weight=1)
    edit_host, preview_host = ttk.Frame(scene), ttk.Frame(scene, padding=8)
    for host in (edit_host, preview_host):
        host.grid(row=0, column=0, sticky="nsew")
    app.preparation_preview = preview_host
    app.molecule_view_visible = False
    drawing_tools = ttk.Frame(panes.left)

    def show_drawing():
        app.molecule_view_visible = False
        drawing_tools.pack(fill="x")
        electron.pack_forget()
        drawing_properties.pack(fill="x")
        edit_host.tkraise()
        app._molecule_editor.set_workspace_visible(True)
        app._molecule_editor.canvas.focus_set()
        app._update_molecule_action()

    def show_molecule():
        app.molecule_view_visible = True
        app._molecule_editor.set_workspace_visible(False)
        drawing_tools.pack_forget()
        drawing_properties.pack_forget()
        electron.pack(fill="x", pady=(14, 0))
        preview_host.tkraise()
        app._update_molecule_action()

    app.show_drawing = show_drawing
    app.show_molecule_view = show_molecule
    ttk.Button(switch, text="二维绘图", command=show_drawing).pack(side="left")
    ttk.Button(switch, text="三维与锚点", command=app.preview_molecule_input).pack(side="left", padx=4)
    options = ttk.Frame(preview_host)
    options.pack(fill="x", pady=(0, 4))
    options.columnconfigure(0, weight=1)
    app.anchor_pick_mode = tk.StringVar(app.root, value="允许结合（任选）")
    anchor_mode = ttk.Combobox(options, textvariable=app.anchor_pick_mode, state="readonly",
                              values=("允许结合（任选）", "必须同时结合"), width=20)
    anchor_mode.grid(row=0, column=0, sticky="ew")
    app._editable.append(anchor_mode)
    app._readonly.append(anchor_mode)
    ttk.Button(options, text="清空锚点", command=lambda: app.clear_input_pick("molecule")).grid(
        row=0, column=1, padx=(4, 0))
    app.molecule_status = tk.StringVar(app.root, value="输入分子后可在三维结构上点选锚点。")
    _wrap(ttk.Label(preview_host, textvariable=app.molecule_status, wraplength=280), minimum=125).pack(fill="x")
    app.molecule_preview = make_embedded_preview(preview_host, on_error=app._preview_error,
        adaptive_controls=True, show_compact_info=True,
        on_atom=lambda atom: app._input_atom_picked(atom, "molecule"))
    if hasattr(app.molecule_preview, "display"):
        app.molecule_preview.display["show_cell"].set(False)
        app.molecule_preview.display["show_labels"].set(True)
    app.molecule_preview.pack(fill="both", expand=True)
    app.molecule_preview.clear("输入分子或从画布生成三维。")
    right = ttk.Frame(panes.right, padding=(8, 0, 3, 0))
    right.pack(fill="both", expand=True)
    drawing_properties = ttk.Frame(right)
    drawing_tools.pack(fill="x")
    drawing_properties.pack(fill="x")
    app.build_molecule_editor(edit_host, (drawing_tools, drawing_properties))
    electron = ttk.Frame(right)
    electron.columnconfigure(1, weight=1)
    app._entry(electron, 0, "molecular_charge", "净电荷", width=6)
    app._entry(electron, 1, "molecular_multiplicity", "自旋多重度", width=6)
    edit_host.tkraise()
    refresh_input_context(app)


def build_advanced_inputs(app, parent, start_row=4):
    from .desktop_workbench import disclosure
    from .gui import CHEMISTRY_POLICIES, GEOMETRY_MODES, PIPELINES

    frame = disclosure(parent, "任务与结构输入", row=start_row, column=0, sticky="ew", pady=3)
    app._entry(frame, 0, "task_name", "任务名称", width=12)
    app._choice(frame, 1, "pipeline", "生成算法", PIPELINES)
    app._choice(frame, 2, "geometry_mode", "表面模式", GEOMETRY_MODES)
    app._entry(frame, 3, "repeat", "面内扩胞 a,b,1", width=12)
    app._choice(frame, 4, "chemistry_policy", "化学分析", CHEMISTRY_POLICIES)
    for row, field, label in ((5, "offline", "离线解析物种"), (6, "optimize", "优化孤立分子构象"),
                               (7, "make_plot", "保存表面位点图")):
        widget = ttk.Checkbutton(frame, text=label, variable=app.values[field])
        widget.grid(row=row, column=0, columnspan=2, sticky="w", pady=3)
        app._editable.append(widget)
    return frame


def arrange_generation_form(common, advanced):
    """Pair the existing labelled controls where both values fit comfortably."""
    from tkinter import font

    ttk.Style(common).configure("Generation.TButton", anchor="w", padding=(6, 5))

    def align_sections(parent):
        for child in parent.winfo_children():
            if hasattr(child, "reveal"):
                for button in parent.grid_slaves(row=0):
                    button.configure(style="Generation.TButton")
            if isinstance(child, ttk.Frame):
                align_sections(child)
            elif isinstance(child, ttk.Entry) and int(child.cget("width")) <= 10:
                child.grid_configure(sticky="w")

    align_sections(advanced)
    for group in advanced.winfo_children()[:-1]:
        ttk.Separator(group).grid(row=2, column=0, sticky="ew")

    # Capture the original single-column arrangement once, including the
    # model controls created by workflow_controls.build.
    fields = {row: (common.grid_slaves(row=row, column=0)[0], common.grid_slaves(row=row, column=1)[0])
              for row in (1, 2, 3, 4, 5, 6, 7, 9)}
    fields[1][1].configure(style="Generation.TButton")
    fields[3][1].grid_configure(sticky="w")
    budget = fields[5][1]
    budget.columnconfigure(0, weight=0)
    budget.columnconfigure(1, weight=1)
    note = _wrap(ttk.Label(budget, text="所有位点共用，限制尝试的原始起点数。", wraplength=200))
    note.grid(row=0, column=1, sticky="ew", padx=(12, 0))
    goal, = common.grid_slaves(row=0)
    normal = font.nametofont("TkDefaultFont", root=common)
    layout = None

    def arrange(event):
        nonlocal layout
        # A Tk font without a CJK glyph can report zero advance. Keep both
        # breakpoints scale-aware rather than forcing two columns even at 76 px.
        unit = normal.measure("原") or max(1, normal.metrics("linespace"))
        wide = event.width >= 44 * unit + 76
        stacked = event.width < 20 * unit + 54
        if layout == (wide, stacked):
            return
        layout = wide, stacked
        common.columnconfigure(3, weight=int(wide))
        goal.grid_configure(columnspan=4 if wide else 2)
        for index, (label, control) in fields.items():
            right = wide and index in (2, 4, 7)
            row = index * 2 if stacked else index - int(right)
            col = 2 if right else 0
            span = 3 if wide and index in (5, 9) else 1
            label.grid_configure(row=row, column=col, columnspan=2 if stacked else 1,
                                 padx=(18 if right else 0, 10), pady=(6, 0) if stacked else 3)
            control.grid_configure(row=row + int(stacked), column=0 if stacked else col + 1,
                                   columnspan=2 if stacked else span)
        if wide:
            note.grid()
        else:
            note.grid_remove()

    common.bind("<Configure>", arrange, add="+")


def build_generation_sidebars(app, left, right):
    left, canvas = app._scrollable(left, compact=True)
    canvas.configure(height=1, width=1)
    left.configure(padding=(0, 0, 6, 0))
    inputs = ttk.LabelFrame(left, text="任务输入", padding=8)
    inputs.pack(fill="x", pady=(0, 10))
    app.generation_surface = tk.StringVar(app.root)
    ttk.Label(inputs, text="基底", font="TkHeadingFont").pack(anchor="w")
    _wrap(ttk.Label(inputs, textvariable=app.generation_surface, wraplength=180), minimum=100).pack(fill="x")
    ttk.Button(inputs, text="查看位点", command=app.analyze_substrate_sites).pack(fill="x", pady=(2, 6))
    ttk.Separator(inputs).pack(fill="x", pady=(0, 8))
    ttk.Label(inputs, text="本次吸附物", font="TkHeadingFont").pack(anchor="w")
    app.generation_inputs = tk.StringVar(app.root)
    _wrap(ttk.Label(inputs, textvariable=app.generation_inputs, wraplength=180, justify="left"), minimum=100).pack(
        fill="x", pady=(3, 2))
    app.generation_molecule_button = ttk.Button(inputs, text="查看吸附物", command=app._show_generation_molecule)
    app.generation_molecule_button.pack(fill="x", pady=2)
    recent = ttk.LabelFrame(left, text="最近结果", padding=8)
    recent.pack(fill="x")
    app.recent_combo = ttk.Combobox(recent, state="readonly", width=14)
    app.recent_combo.pack(fill="x")
    app.recent_combo.bind("<<ComboboxSelected>>", app.open_recent)
    app.trial_button = ttk.Button(left, text="试跑 ≤100 起点", command=app.start_small_trial)
    app.trial_button.pack(fill="x", pady=(8, 0))
    app.restore_trial_button = ttk.Button(left, text="恢复完整设置", command=app.restore_full_settings)
    app.restore_trial_button.pack(fill="x", pady=(4, 0))
    sidebar = ttk.Frame(right, padding=(8, 0, 0, 0))
    sidebar.pack(fill="both", expand=True)
    review = app.generation_review = ttk.Frame(sidebar)
    overview = ttk.Frame(sidebar)
    overview.pack(fill="both", expand=True)
    right, summary_canvas = app._scrollable(overview, compact=True)
    summary_canvas.configure(height=1)
    summary = ttk.LabelFrame(right, text="本次生成摘要", padding=8)
    summary.pack(fill="x")
    _wrap(ttk.Label(summary, textvariable=app.effective_settings_short, wraplength=185, justify="left"), minimum=100).pack(fill="x")
    app.generation_model = tk.StringVar(app.root)
    _wrap(ttk.Label(summary, textvariable=app.generation_model, wraplength=185, justify="left"), minimum=100).pack(fill="x", pady=6)
    app.generation_review_button = ttk.Button(right, text="位点与预算", command=app.show_generation_summary)
    app.generation_review_button.pack(fill="x", pady=(6, 0))
    for label, callback in (("比较设置", app.show_setting_changes), ("复制 CLI", app.copy_cli)):
        ttk.Button(right, text=label, command=callback).pack(fill="x", pady=(6, 0))

    header = ttk.Frame(review)
    header.pack(fill="x")
    ttk.Label(header, text="预检明细").pack(side="left")
    ttk.Button(header, text="收起", command=review.pack_forget).pack(side="right")
    report = app.generation_review_text = tk.Text(
        review, width=12, height=4, wrap="word", padx=6, pady=6, state="disabled",
        font="TkDefaultFont")
    scrollbar = ttk.Scrollbar(review, orient="vertical", command=report.yview)
    scrollbar.pack(side="right", fill="y")
    report.configure(yscrollcommand=scrollbar.set)
    report.pack(fill="both", expand=True)

    def render_review(*_args):
        report.configure(state="normal")
        report.delete("1.0", "end")
        report.insert("1.0", app.summary_text.get())
        report.configure(state="disabled")

    app.summary_text.trace_add("write", render_review)
