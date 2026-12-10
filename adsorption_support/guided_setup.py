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


def _wrap(label, minimum=140):
    last_width = None

    def resized(event=None):
        nonlocal last_width
        width = event.width if event is not None else label.winfo_width()
        if width <= 1 or not label.winfo_ismapped():
            return
        width = max(minimum, width)
        if width != last_width:
            last_width = width
            label.configure(wraplength=width)

    label.bind("<Configure>", resized)
    label.bind("<Map>", lambda _event: resized())
    return label


def _input_field(app, parent, field, title, button):
    """Stack the label above its field so a narrow input pane stays usable."""
    parent.columnconfigure(0, weight=1)
    ttk.Label(parent, text=title).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 5))
    entry = ttk.Entry(parent, textvariable=app.values[field], width=18)
    entry.grid(row=1, column=0, sticky="ew")
    browse = ttk.Button(parent, text=button[0], command=button[1])
    browse.grid(row=1, column=1, padx=(6, 0))
    app._entries[field] = entry
    app._editable.extend((entry, browse))
    return entry


def open_region_options(app):
    """Reveal existing region/anchor choices without changing their values."""
    app.region_options.grid()
    app.region_options_open.set(True)
    app.region_toggle.configure(text="收起区域与结合原子")
    app.notebook.select(app.basic_tab)


def _toggle_region_options(app):
    if app.region_options_open.get():
        app.region_options.grid_remove()
        app.region_options_open.set(False)
        app.region_toggle.configure(text="指定区域 / 结合原子…")
    else:
        open_region_options(app)


def refresh_input_context(app):
    """Only show molecular disambiguation controls when they apply."""
    value = str(app.values["adsorbate"].get()).strip()
    if hasattr(app, "co_choices"):
        if value.casefold() == "co":
            app.co_choices.grid()
        else:
            app.co_choices.grid_remove()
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
    if hasattr(app, "legacy_input_group"):
        pipeline = str(app.values["pipeline"].get())
        if pipeline in {"legacy_grid_v2", "固定高度与角度网格 v2"}:
            app.legacy_input_group.grid()
        else:
            app.legacy_input_group.grid_remove()


def build_preparation(app):
    """Build the default input/preview workspace in the existing basic tab."""
    from .gui import SURFACE_SIDES, make_embedded_preview

    frame = app.basic_form
    frame.columnconfigure(0, weight=1)
    header = ttk.Frame(frame)
    header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
    header.columnconfigure(0, weight=1)
    ttk.Label(header, text="导入表面和分子，确认结构后生成候选。参数与流程均可修改。", font=("TkDefaultFont", 11)).grid(row=0, column=0, sticky="w")
    actions = ttk.Frame(header)
    actions.grid(row=1, column=0, sticky="w", pady=(8, 0))
    open_result = ttk.Button(actions, text="打开已有结果", command=app.open_existing)
    open_result.pack(side="left")
    example = ttk.Button(actions, text="载入示例", command=app.run_example)
    example.pack(side="left", padx=6)
    more = ttk.Menubutton(actions, text="更多任务")
    more.pack(side="left")
    menu = tk.Menu(more, tearoff=False)
    for label, callback in (("新建任务（当前推荐）", app.new_task),
                            ("新建任务（沿用当前参数）", lambda: app.new_task(recommended=False)),
                            ("使用当前推荐设置", app.use_recommended_settings),
                            ("沿用基底换分子", lambda: app.reuse_task("molecule")),
                            ("沿用分子换基底", lambda: app.reuse_task("surface")),
                            ("批量中间体…", app.open_queue),
                            ("保存设置…", app.save_settings),
                            ("加载设置…", app.load_settings)):
        menu.add_command(label=label, command=callback)
    more.configure(menu=menu)
    app._editable.extend((open_result, example, more))
    def workflow():
        app.notebook.select(app.enumeration_tab)
        app.root.after_idle(lambda: app._reveal_widget(app.workflow_controls))
    workflow_button = ttk.Button(actions, text="流程与预算…", command=workflow)
    workflow_button.pack(side="left", padx=6)
    app._editable.append(workflow_button)
    app.preparation_task_menu = menu
    config = ttk.Frame(header)
    config.grid(row=2, column=0, sticky="ew", pady=(5, 0))
    config.columnconfigure(0, weight=1)
    _wrap(ttk.Label(config, textvariable=app.effective_settings_short, wraplength=760,
                    justify="left")).grid(row=0, column=0, sticky="ew")
    from tkinter import messagebox
    recommended = ttk.Button(config, text="实际配置…", command=lambda: messagebox.showinfo(
        "本次实际配置", app.effective_settings.get(), parent=app.root))
    recommended.grid(row=0, column=1, sticky="ne", padx=(8, 0))
    app._editable.append(recommended)

    workspace = ttk.Frame(frame)
    workspace.grid(row=1, column=0, sticky="nsew")
    workspace.columnconfigure(0, weight=4, minsize=240)
    workspace.columnconfigure(1, weight=6, minsize=320)
    workspace.rowconfigure(0, weight=1)
    app.preparation_workspace = workspace
    inputs = ttk.Frame(workspace, padding=(0, 0, 12, 0))
    inputs.grid(row=0, column=0, sticky="new")
    inputs.columnconfigure(0, weight=1)
    app.preparation_inputs = inputs

    surface = ttk.LabelFrame(inputs, text="1  表面结构", padding=10)
    app.surface_input_card = surface
    surface.grid(row=0, column=0, sticky="ew", pady=(0, 10))
    _input_field(app, surface, "poscar", "POSCAR / CONTCAR 文件", ("选择文件…", app._browse_poscar))
    style = ttk.Style(app.root)
    style.configure("FileDrop.TLabel", background="#F1F5F9", foreground="#334155",
                    borderwidth=1, relief="solid", padding=(10, 8))
    style.configure("ActiveFileDrop.TLabel", background="#DBEAFE", foreground="#1D4ED8",
                    borderwidth=2, relief="solid", padding=(10, 8))
    app.surface_drop_zone = _wrap(ttk.Label(surface, textvariable=app.file_drop_text,
                                           style="FileDrop.TLabel", wraplength=260, justify="center"))
    app.surface_drop_zone.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(7, 0))
    app.surface_check_label = _wrap(ttk.Label(surface, textvariable=app.surface_check_text,
                                             wraplength=260, justify="left"))
    app.surface_check_label.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(5, 0))
    ttk.Button(surface, text="查看检查依据…", command=app.show_surface_diagnostics).grid(
        row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))

    molecule = ttk.LabelFrame(inputs, text="2  分子或中间体", padding=10)
    app.molecule_input_card = molecule
    molecule.grid(row=1, column=0, sticky="ew", pady=(0, 10))
    _input_field(app, molecule, "adsorbate", "名称、SMILES、CAS 或分子文件", ("选文件…", app._browse_molecule))
    draw = ttk.Button(molecule, text="绘制…", command=app.draw_molecule)
    draw.grid(row=1, column=2, sticky="e", padx=(5, 0))
    app._editable.append(draw)
    identity = getattr(app, "input_identity", app.identity_text)
    _wrap(ttk.Label(molecule, textvariable=identity, wraplength=260, justify="left")).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(7, 0))
    app.co_choices = ttk.Frame(molecule)
    app.co_choices.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
    _wrap(ttk.Label(app.co_choices, text="CO 有两种解释，请选择本次物种：", wraplength=260)).pack(anchor="w")
    for label, value in (("一氧化碳 CO", "name:CO"), ("SMILES：甲醇 CH₃OH", "smiles:CO")):
        button = ttk.Button(app.co_choices, text=label, command=lambda selected=value: app.values["adsorbate"].set(selected))
        button.pack(anchor="w", pady=(4, 0))
        app._editable.append(button)
    app.component_area = ttk.Frame(molecule)
    app.component_area.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0))
    app.component_area.columnconfigure(0, weight=1)
    ttk.Label(app.component_area, text="选择文件中的分子组分").grid(row=0, column=0, sticky="w")
    app.component_combo = ttk.Combobox(app.component_area, state="readonly", values=(), width=20)
    app.component_combo.grid(row=1, column=0, sticky="ew", pady=(4, 0))
    app.component_combo.bind("<<ComboboxSelected>>", app._choose_component)
    app._editable.append(app.component_combo)
    app._readonly.append(app.component_combo)

    side = ttk.LabelFrame(inputs, text="3  吸附侧", padding=10)
    side.grid(row=2, column=0, sticky="ew", pady=(0, 10))
    side.columnconfigure(1, weight=1)
    app._choice(side, 0, "surface_side", "选择表面", SURFACE_SIDES)
    app.selection_scope_text = tk.StringVar(app.root, value="")
    _wrap(ttk.Label(side, textvariable=app.selection_scope_text, wraplength=260, justify="left")).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))
    app.region_options_open = tk.BooleanVar(app.root, value=False)
    app.region_toggle = ttk.Button(side, text="指定区域 / 结合原子…", command=lambda: _toggle_region_options(app))
    app.region_toggle.grid(row=2, column=0, columnspan=2, sticky="w", pady=(7, 0))
    app._editable.append(app.region_toggle)
    advanced = ttk.Button(inputs, text="高级设置…", command=lambda: app.notebook.select(app.enumeration_tab))
    advanced.grid(row=3, column=0, sticky="w")
    output = ttk.Frame(inputs)
    output.grid(row=4, column=0, sticky="ew", pady=(8, 0))
    output.columnconfigure(0, weight=1)
    ttk.Label(output, text="结果保存到").grid(row=0, column=0, sticky="w")
    ttk.Entry(output, textvariable=app.values["output"], state="readonly", width=18).grid(row=1, column=0, sticky="ew")
    change_output = ttk.Button(output, text="更改…", command=app._browse_output)
    change_output.grid(row=1, column=1, padx=(5, 0))
    app._editable.append(change_output)

    preview = ttk.LabelFrame(workspace, text="当前结构 · VESTA 风格", padding=8)
    preview.grid(row=0, column=1, sticky="nsew")
    preview.columnconfigure(0, weight=1)
    preview.rowconfigure(2, weight=1)
    app.preparation_preview = preview
    preview_actions = ttk.Frame(preview)
    preview_actions.grid(row=0, column=0, sticky="w")
    surface_view = ttk.Button(preview_actions, text="查看表面", command=app.preview_surface_input)
    surface_view.pack(side="left")
    molecule_view = ttk.Button(preview_actions, text="查看分子", command=app.preview_molecule_input)
    molecule_view.pack(side="left", padx=5)
    site_view = ttk.Button(preview_actions, text="基底位点…", command=app.analyze_substrate_sites)
    site_view.pack(side="left", padx=5)
    app._editable.extend((surface_view, molecule_view, site_view))
    app.input_status = tk.StringVar(app.root, value="选择表面文件后，在这里检查结构；也可以切换查看分子。")
    _wrap(ttk.Label(preview, textvariable=app.input_status, wraplength=380, justify="left")).grid(row=1, column=0, sticky="ew", pady=6)
    app.input_preview = make_embedded_preview(app.root, on_atom=app._input_atom_picked,
        on_site=lambda site_id: app._site_panel.toggle_site(site_id) if getattr(app, "_site_panel", None) else None,
        on_sites=lambda site_ids: app._site_panel.add_sites(site_ids) if getattr(app, "_site_panel", None) else None,
        on_error=app._preview_error)
    app.input_preview.grid(in_=preview, row=2, column=0, sticky="nsew")
    if hasattr(app.input_preview, "canvas"):
        app.input_preview.canvas.configure(width=320, height=300)
    preview_info = getattr(app.input_preview, "info", None)
    if hasattr(preview_info, "bind"):
        _wrap(preview_info)
    app._input_preview_kind = None

    app.region_options = ttk.LabelFrame(frame, text="区域与结合原子（可选）", padding=10)
    app.region_options.grid(row=2, column=0, sticky="ew", pady=(10, 0))
    app.region_options.columnconfigure(1, weight=1)
    app._entry(app.region_options, 0, "surface_region_indices", "表面原子编号", "留空搜索整个所选表面；编号对应原始基底。")
    app._choice(app.region_options, 2, "surface_region_rule", "多中心选区规则", {"any": "至少一个中心在选区内", "all": "全部中心都在选区内"})
    app.anchor_pick_mode = tk.StringVar(app.root, value="允许结合（任选）")
    ttk.Label(app.region_options, text="点击分子原子的含义").grid(row=3, column=0, sticky="w", pady=5)
    anchor_mode = ttk.Combobox(app.region_options, textvariable=app.anchor_pick_mode, state="readonly",
                              values=("允许结合（任选）", "必须同时结合"), width=20)
    anchor_mode.grid(row=3, column=1, sticky="ew")
    app._editable.append(anchor_mode)
    app._readonly.append(anchor_mode)
    controls = ttk.Frame(app.region_options)
    controls.grid(row=4, column=0, columnspan=2, sticky="w", pady=(5, 0))
    for label, callback in (("撤销点选", app.undo_input_pick),
                            ("清空当前选区 / 锚点", app.clear_input_pick),
                            ("输入结合原子编号…", lambda: app.return_to_generation_setting("anchors"))):
        button = ttk.Button(controls, text=label, command=callback)
        button.pack(side="left", padx=(0, 5))
        app._editable.append(button)
    app.selection_mode_text = tk.StringVar(app.root, value="等待结构显示后可点选；选中原子会持续显示外圈。")
    _wrap(ttk.Label(app.region_options, textvariable=app.selection_mode_text,
                    wraplength=650, justify="left")).grid(row=5, column=0, columnspan=2, sticky="ew", pady=(7, 0))
    _wrap(ttk.Label(app.region_options, text="蓝色：表面选区　橙色：允许锚点　紫色：必须同时结合",
                    wraplength=650)).grid(row=6, column=0, columnspan=2, sticky="ew", pady=(3, 0))
    app.region_options.grid_remove()
    refresh_input_context(app)
    return frame


def build_advanced_inputs(app, parent, start_row=4):
    """Keep all former basic settings available below sampling controls."""
    from .gui import CHEMISTRY_POLICIES, GEOMETRY_MODES, PIPELINES

    frame = ttk.LabelFrame(parent, text="任务、输入与兼容设置", padding=12)
    frame.grid(row=start_row, column=0, columnspan=2, sticky="ew", pady=(12, 0))
    frame.columnconfigure(1, weight=1)
    app._entry(frame, 0, "task_name", "任务名称", "留空时按基底、分子和吸附面命名。")
    app._entry(frame, 2, "output", "结果保存到", "每轮生成建立独立目录。", button=("选择目录…", app._browse_output))
    app._choice(frame, 4, "pipeline", "生成算法", PIPELINES)
    app._choice(frame, 5, "geometry_mode", "表面判断模式", GEOMETRY_MODES)
    app._entry(frame, 6, "repeat", "面内扩胞 a,b,c", "例如 2,2,1；表面法向 c 必须为 1。")
    app._choice(frame, 7, "chemistry_policy", "化学分析", CHEMISTRY_POLICIES)

    identity = ttk.LabelFrame(frame, text="分子电荷、自旋与来源", padding=10)
    identity.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(8, 10))
    identity.columnconfigure(1, weight=1)
    app._entry(identity, 0, "molecular_charge", "分子净电荷", width=12)
    app._entry(identity, 1, "molecular_multiplicity", "自旋多重度 2S+1", "留空保留来源信息；来源不足的状态记录为未知。", width=12)
    _wrap(ttk.Label(identity, textvariable=app.identity_text, wraplength=650, justify="left")).grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))

    reference = ttk.LabelFrame(frame, text="本地文件中的参考分子几何", padding=10)
    reference.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(0, 10))
    for row, label, value in ((0, "保留输入文件的分子几何", True), (1, "允许重新采样内部构象", False)):
        widget = ttk.Radiobutton(reference, text=label, variable=app.values["reference_geometry"], value=value)
        widget.grid(row=row, column=0, sticky="w", pady=3)
        app._editable.append(widget)
    _wrap(ttk.Label(reference, text="名称或 SMILES 仍需生成三维结构。这里只控制本地参考文件的处理方式。", wraplength=650)).grid(row=2, column=0, sticky="ew", pady=(4, 0))

    sites = ttk.LabelFrame(frame, text="候选位点", padding=10)
    sites.grid(row=10, column=0, columnspan=2, sticky="ew", pady=(0, 10))
    for column, (kind, label) in enumerate((("ontop", "顶位"), ("bridge", "桥位"), ("hollow", "空穴"))):
        widget = ttk.Checkbutton(sites, text=label, variable=app.site_values[kind])
        widget.grid(row=0, column=column, sticky="w", padx=(0, 18))
        app._editable.append(widget)

    app.legacy_input_group = ttk.LabelFrame(frame, text="固定高度 v2 兼容设置", padding=10)
    app.legacy_input_group.grid(row=11, column=0, columnspan=2, sticky="ew", pady=(0, 10))
    app.legacy_input_group.columnconfigure(1, weight=1)
    app._legacy_widgets.append(app._entry(app.legacy_input_group, 0, "height", "初始高度 / Å", "仅固定高度 v2 使用。"))

    switches = ttk.LabelFrame(frame, text="运行选项", padding=10)
    switches.grid(row=12, column=0, columnspan=2, sticky="ew", pady=(0, 10))
    for row, field, label in ((0, "offline", "离线模式（禁用名称与 CAS 在线查询）"),
                               (1, "optimize", "生成或重采样分子时，用可用分子力场优化内部构象"),
                               (2, "make_plot", "保存表面位点图")):
        widget = ttk.Checkbutton(switches, text=label, variable=app.values[field])
        widget.grid(row=row, column=0, sticky="w", pady=4)
        app._editable.append(widget)

    tools = ttk.LabelFrame(frame, text="设置复用与生成摘要", padding=10)
    tools.grid(row=13, column=0, columnspan=2, sticky="ew")
    tools.columnconfigure(0, weight=1)
    app.recent_combo = ttk.Combobox(tools, state="readonly", width=30)
    app.recent_combo.grid(row=0, column=0, sticky="ew")
    app.recent_combo.bind("<<ComboboxSelected>>", app.open_recent)
    rows = ((("保存设置…", app.save_settings), ("加载设置…", app.load_settings), ("比较设置", app.show_setting_changes), ("复制 CLI", app.copy_cli)),
            (("本次生成摘要", app.show_generation_summary), ("小规模试跑（≤100起点）", app.start_small_trial), ("恢复完整设置", app.restore_full_settings)))
    for row, items in enumerate(rows, start=1):
        line = ttk.Frame(tools)
        line.grid(row=row, column=0, sticky="w", pady=(6, 0))
        for label, callback in items:
            widget = ttk.Button(line, text=label, command=callback)
            widget.pack(side="left", padx=(0, 5))
            app._editable.append(widget)
    app.summary_text = tk.StringVar(app.root, value="按需查看实际生成范围，或先运行小规模试跑。完整采样设置会保留。")
    _wrap(ttk.Label(tools, textvariable=app.summary_text, wraplength=650, justify="left")).grid(row=3, column=0, sticky="ew", pady=(8, 0))
    refresh_input_context(app)
    return start_row + 1
