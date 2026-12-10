"""Small desktop controls for the shared, editable scientific workflow."""

import json
from dataclasses import asdict

from .backend_config import BackendOptions, RESEARCH_GOALS, SCREENING_STRATEGIES, TRAINING_OUTPUTS, load_backend_config
from .workflow import PRESET_VERSION, STARTUP_NOTICE, recommended_backend
from .geometry import SamplingOptions


def fields(backend=None, *, enabled=False):
    backend = BackendOptions.from_dict(backend).as_dict()
    return {"backend_enabled": enabled, "backend_json": json.dumps(backend, ensure_ascii=False),
            "soap_enabled": backend["postprocess"], "model_enabled": bool(backend["models"]),
            "secondary_enabled": len(backend["models"]) > 1,
            "model_mode": backend["model_mode"],
            "research_goal": backend["research_goal"],
            "screening_strategy": backend["screening_strategy"], "training_output": backend["training_output"],
            "model_evaluation_budget": backend["model_evaluation_budget"],
            "selection_budget": backend["selection_budget"], "relaxation_budget": backend["relaxation_budget"],
            "model_max_steps": backend["relaxation"].get("max_steps", 50),
            "model_fmax": backend["relaxation"].get("fmax", .1),
            "model_maxstep": backend["relaxation"].get("maxstep", .1),
            "model_energy_window": backend["grouping"]["energy_window_eV"],
            "model_identity_guard": backend["relaxation"].get("identity_guard", False),
            "adaptive_rounds": backend["adaptive_rounds"], "workflow_preset": PRESET_VERSION if enabled else None,
            **{name: value for name, value in asdict(SamplingOptions()).items() if name in
               {"joint_torsions", "experimental_multidentate", "torsion_max_evaluations", "training_perturbations",
                "fit_evaluation_budget", "perturbation_scales", "direction_budget_policy"}},
            **{"site_" + name: name in backend["site_backends"] for name in ("native", "voronoi", "catkit", "pymatgen", "spatial", "acat", "autoadsorbate")}}


def from_values(values):
    if not values.get("backend_enabled"):
        return None
    backend = json.loads(values.get("backend_json") or json.dumps(recommended_backend()))
    if "site_native" in values:
        backend["site_backends"] = [name for name in ("native", "voronoi", "catkit", "pymatgen", "spatial", "acat", "autoadsorbate") if values.get("site_" + name)]
    backend["postprocess"] = bool(values.get("soap_enabled", True))
    backend["model_mode"] = values.get("model_mode", backend.get("model_mode", BackendOptions().model_mode))
    backend["research_goal"] = values.get("research_goal", backend.get("research_goal", "structure_search"))
    for key, choices in (("screening_strategy", SCREENING_STRATEGIES), ("training_output", TRAINING_OUTPUTS)):
        value = values.get(key, backend.get(key, next(iter(choices))))
        backend[key] = {label: name for name, label in choices.items()}.get(value, value)
    raw_limit = values.get("model_evaluation_budget", backend.get("model_evaluation_budget"))
    backend["model_evaluation_budget"] = int(raw_limit) if raw_limit is not None and str(raw_limit).strip() else None
    if values.get("model_enabled") and not backend["postprocess"]:
        raise ValueError("模型预弛豫依赖 SOAP 后处理；请启用 SOAP，或同时关闭模型预弛豫。")
    if values.get("model_enabled") and not backend.get("models") and backend["screening_strategy"] != "geometry":
        raise ValueError("请先加载带本地 checkpoint 的模型配置；程序不会在线下载模型。")
    if not values.get("model_enabled"):
        backend["models"] = []
    elif not values.get("secondary_enabled"):
        backend["models"] = backend["models"][:1]
    for key in ("selection_budget", "relaxation_budget", "adaptive_rounds"):
        backend[key] = int(values.get(key, backend[key]))
    backend["relaxation"]["max_steps"] = int(values.get("model_max_steps", 50))
    for field, key in (("model_fmax", "fmax"), ("model_maxstep", "maxstep")):
        if field in values:
            backend["relaxation"][key] = float(values[field])
    if "model_energy_window" in values:
        backend["grouping"]["energy_window_eV"] = float(values["model_energy_window"])
    if "model_identity_guard" in values:
        backend["relaxation"]["identity_guard"] = values["model_identity_guard"]
    options = BackendOptions.from_dict(backend)
    options.validate_sampling(values)
    return options.as_dict()


def validate_snapshot_keys(values):
    """Accept current public settings only, for flat UI and nested CLI forms."""
    from .geometry import SamplingOptions
    sampling = set(SamplingOptions.__dataclass_fields__)
    allowed = sampling | set(fields()) | {"poscar", "adsorbate", "output", "site_types", "repeat",
        "offline", "seed", "optimize", "make_plot", "task_name", "backend", "options"}
    unsupported = set(values) - allowed
    options = values.get("options") or {}
    if not isinstance(options, dict):
        raise ValueError("options 必须是当前采样参数字典。")
    unsupported.update(set(options) - sampling)
    if unsupported:
        raise ValueError("不支持的设置字段：" + ", ".join(sorted(unsupported)))


def snapshot_goal(values):
    backend = values.get("backend")
    if isinstance(backend, dict):
        return backend.get("research_goal", "structure_search")
    if "research_goal" in values:
        return values["research_goal"]
    return json.loads(values.get("backend_json") or "{}").get("research_goal", "structure_search")


def snapshot_production(values):
    """Read the current snapshot using the shared scientific defaults."""
    from .geometry import SamplingOptions
    options = {**values, **(values.get("options") or {})}
    defaults = SamplingOptions()
    result = {key: options.get(key, getattr(defaults, key)) for key in
              ("training_perturbations", "perturbation_scales", "fit_evaluation_budget", "conformer_policy", "terminal_hydrogen_rotations", "chemical_exploration_fraction",
               "constrained_internal_samples", "joint_torsions", "experimental_multidentate", "torsion_max_evaluations", "site_catalog", "selected_site_ids", "site_selection_mode", "site_combinations", "site_sampling_policy", "direction_budget_policy")}
    backend = values.get("backend") or json.loads(values.get("backend_json") or "{}")
    for key in ("screening_strategy", "model_evaluation_budget", "training_output"):
        result[key] = backend.get(key, values.get(key, getattr(BackendOptions(), key)))
    return result


def update_goal_controls(app):
    training = app.values["research_goal"].get() == "training_data"
    locked = app.running or app._closing
    for widget in getattr(app, "_search_workflow_widgets", ()):
        widget.configure(state="disabled" if training or locked else "normal")
    secondary = app._entries.get("secondary_enabled")
    if secondary is not None:
        secondary.configure(state="disabled" if locked else "normal")


def build(app, parent, row):
    from tkinter import filedialog, messagebox, ttk
    box = ttk.LabelFrame(parent, text="推荐流程与参数（可修改）", padding=10)
    box.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 10))
    box.columnconfigure(1, weight=1)
    label = ttk.Label(box, text=STARTUP_NOTICE, wraplength=650, justify="left")
    label.grid(row=0, column=0, columnspan=2, sticky="ew")
    label.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(180, e.width)))
    for index, (key, text) in enumerate((("backend_enabled", "联合位点（原生 + Voronoi + CatKit，可在配置中调整）"),
                                       ("soap_enabled", "SOAP 多样性选样与推荐"),
                                       ("model_enabled", "本地模型计算（需加载模型配置）"),
                                       ("secondary_enabled", "额外模型复核（配置包含多个模型时）"),
                                       ("joint_torsions", "实验柔性扭转联合拟合")), 1):
        button = ttk.Checkbutton(box, text=text, variable=app.values[key])
        button.grid(row=index, column=0, columnspan=2, sticky="w", pady=3)
        app._editable.append(button)
        app._entries[key] = button
    sources = ttk.Frame(box)
    sources.grid(row=11, column=0, columnspan=2, sticky="w", pady=(6, 0))
    ttk.Label(sources, text="位点来源：").pack(side="left")
    for key, text in (("native", "原生周期几何"), ("voronoi", "Voronoi"), ("catkit", "CatKit"), ("pymatgen", "pymatgen ASF")):
        widget = ttk.Checkbutton(sources, text=text, variable=app.values["site_" + key])
        widget.pack(side="left", padx=4)
        app._editable.append(widget)
    modes = ttk.Frame(box)
    modes.grid(row=13, column=0, columnspan=2, sticky="w", pady=4)
    goals = ttk.Frame(box)
    goals.grid(row=12, column=0, columnspan=2, sticky="w", pady=4)
    ttk.Label(goals, text="科研用途：").pack(side="left")
    for key, text in RESEARCH_GOALS.items():
        widget = ttk.Radiobutton(goals, text=text, value=key, variable=app.values["research_goal"],
                                 command=app._update_controls)
        widget.pack(side="left", padx=4)
        app._editable.append(widget)
    ttk.Label(box, text="训练用途保持原始构型，推荐 VASP 单点能量/力标注；搜索用途沿用所选模型计算方式。",
              wraplength=650).grid(row=14, column=0, columnspan=2, sticky="w", pady=3)
    app._search_workflow_widgets = []
    for key, text in (("screen_relax", "单点初筛＋代表预优化"), ("single_point", "仅单点评价"), ("direct_relax", "几何选样后直接预优化")):
        widget = ttk.Radiobutton(modes, text=text, value=key, variable=app.values["model_mode"])
        widget.pack(side="left", padx=4)
        app._editable.append(widget)
        app._search_workflow_widgets.append(widget)
    for index, (key, title) in enumerate((("selection_budget", "每个中间体最终推荐上限"),
                                         ("relaxation_budget", "仅预优化：起点总上限"),
                                         ("model_max_steps", "仅预优化：每起点最大步数（0–50）"),
                                         ("adaptive_rounds", "仅预优化：反馈补采轮数（0–3）")), 6):
        app._entry(box, index, key, title, width=10)
        if key != "selection_budget":
            app._search_workflow_widgets.append(app._entries[key])
    widget = ttk.Checkbutton(box, text="预优化：持续断键或氢转移时提前停止并保留（实验，不约束键）",
                             variable=app.values["model_identity_guard"])
    widget.grid(row=22, column=0, columnspan=2, sticky="w", pady=3)
    app._editable.append(widget)
    app._entries["model_identity_guard"] = widget
    app._search_workflow_widgets.append(widget)
    def load():
        path = filedialog.askopenfilename(parent=app.root, title="加载离线位点/模型配置", filetypes=(("JSON", "*.json"),))
        if not path:
            return
        try:
            backend = load_backend_config(path, research_goal_default=app.values["research_goal"].get()).as_dict()
            values = fields(backend, enabled=True)
            values.pop("joint_torsions")
            for key in ("training_perturbations", "perturbation_scales", "fit_evaluation_budget"):
                values.pop(key)
            app._apply_settings(values)
            app.status.set("已加载本地后端配置；参数和流程仍可修改，请查看本次生成摘要。")
        except (OSError, ValueError, TypeError) as error:
            messagebox.showerror("后端配置未加载", str(error), parent=app.root)
    button = ttk.Button(box, text="加载位点 / 本地模型配置…", command=load)
    button.grid(row=10, column=0, columnspan=2, sticky="w", pady=(6, 0))
    app._editable.append(button)
    for index, (key, title, choices) in enumerate((("screening_strategy", "评价策略", SCREENING_STRATEGIES),
                                                   ("training_output", "训练构型输出", TRAINING_OUTPUTS)), 15):
        ttk.Label(box, text=title).grid(row=index, column=0, sticky="w", pady=3)
        widget = ttk.Combobox(box, textvariable=app.values[key], values=list(choices.values()), state="readonly", width=24)
        widget.grid(row=index, column=1, sticky="w", pady=3)
        app._editable.append(widget)
        app._entries[key] = widget
    app._entry(box, 17, "model_evaluation_budget", "单点评价总上限（空白不限；失败也计费）", width=10)
    widget = ttk.Checkbutton(box, text="训练用途：受约束非平衡扰动（共用原始起点预算）", variable=app.values["training_perturbations"])
    widget.grid(row=18, column=0, columnspan=2, sticky="w", pady=3)
    app._editable.append(widget)
    app._entries["training_perturbations"] = widget
    app._entry(box, 19, "perturbation_scales", "扰动比例 JSON（接触、位置、旋转、内部）", width=55)
    app._entry(box, 20, "fit_evaluation_budget", "内部拟合残差调用上限（空白不限）", width=10)
    ttk.Label(box, text="全部有效构型：核验来源后全部输出，跳过模型及 SOAP；自定义数量使用上方推荐上限。",
              wraplength=650).grid(row=21, column=0, columnspan=2, sticky="w", pady=3)
    for row, key, title, note in (
        (23, "model_fmax", "预优化力阈值 / eV·Å⁻¹", "仅判定模型数值收敛，分子身份与几何审核单独记录。"),
        (24, "model_maxstep", "预优化最大单步 / Å", "有限预优化的步长上限，不是合理键长。"),
        (25, "model_energy_window", "搜索推荐相对低能窗 / eV", "仅用于搜索选样；不删除原始库，训练用途不按此窗口淘汰。")):
        app._entry(box, row, key, title, note, width=10)
        app._search_workflow_widgets.append(app._entries[key])
    app.values["research_goal"].trace_add("write", lambda *_args: app._update_controls())
    app._entry(box, 26, "site_catalog", "本次使用的基底位点库", "留空时重新枚举；复用前核对基底、原子顺序、约束和采样参数。", width=45)
    return box
