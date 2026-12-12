"""Small desktop controls for the shared, editable scientific workflow."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .backend_config import (
    BackendOptions, RESEARCH_GOALS, SCREENING_STRATEGIES, TRAINING_OUTPUTS, load_backend_config, skips_soap_and_models,
)
from .workflow import PRESET_VERSION, recommended_backend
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
    use_models = values.get("model_enabled") and not skips_soap_and_models(
        backend["research_goal"], backend["screening_strategy"], backend["training_output"],
    )
    if not use_models:
        backend["models"] = []
    else:
        if not backend["postprocess"]:
            raise ValueError("模型评价依赖 SOAP 后处理。请勾选「生成后自动选样」。")
        if not backend.get("models"):
            raise ValueError("请先加载带本地 checkpoint 的模型配置。")
        if not values.get("secondary_enabled"):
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
               "constrained_internal_samples", "joint_torsions", "experimental_multidentate", "torsion_max_evaluations", "site_catalog", "selected_site_ids", "site_selection_mode", "site_image_policy", "site_combinations", "site_sampling_policy", "direction_budget_policy")}
    backend = values.get("backend") or json.loads(values.get("backend_json") or "{}")
    for key in ("screening_strategy", "model_evaluation_budget", "training_output"):
        result[key] = backend.get(key, values.get(key, getattr(BackendOptions(), key)))
    return result


def update_goal_controls(app):
    training = app.values["research_goal"].get() == "training_data"
    locked = app.running or getattr(app, "_queue_running", False) or app._closing
    for widget in getattr(app, "_search_workflow_widgets", ()):
        widget.configure(state="disabled" if training or locked else "normal")
    secondary = app._entries.get("secondary_enabled")
    if secondary is not None:
        secondary.configure(state="disabled" if locked else "normal")


MODEL_MODES = {"screen_relax": "单点评价 + 预优化", "single_point": "仅单点评价",
               "direct_relax": "几何选样后预优化"}


def build(app, common, frame):
    import tkinter as tk
    from tkinter import filedialog, ttk

    from .desktop_workbench import disclosure, hint

    goals = ttk.Frame(common)
    goals.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(3, 6))
    ttk.Label(goals, text="科研用途", font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
    goal_buttons = []
    for key, text in RESEARCH_GOALS.items():
        widget = ttk.Radiobutton(goals, text=text, value=key, variable=app.values["research_goal"])
        widget.grid(row=len(goal_buttons) + 1, column=0, sticky="w", pady=2)
        goal_buttons.append(widget)
        app._editable.append(widget)

    stacked = True

    def arrange_goals(event):
        nonlocal stacked
        gap = 8
        row_width = sum(button.winfo_reqwidth() for button in goal_buttons) + gap * (len(goal_buttons) - 1)
        narrow = event.width < row_width
        if narrow == stacked:
            return
        stacked = narrow
        for index, button in enumerate(goal_buttons):
            row, column = (index + 1, 0) if stacked else (1, index)
            button.grid_configure(row=row, column=column, padx=(gap if column else 0, 0))

    goals.bind("<Configure>", arrange_goals)
    app.model_mode_text = tk.StringVar(app.root)
    ttk.Label(common, text="模型计算方式").grid(row=6, column=0, sticky="w")
    mode_button = ttk.Menubutton(common, textvariable=app.model_mode_text)
    mode_button.grid(row=6, column=1, sticky="ew", pady=3)
    menu = tk.Menu(mode_button, tearoff=False)
    mode_button.configure(menu=menu)
    app._entries["model_mode"] = mode_button
    app._editable.append(mode_button)
    for key, text in MODEL_MODES.items():
        menu.add_radiobutton(label=text, variable=app.values["model_mode"], value=key)
    hint(mode_button, "训练数据准备保留原坐标，仅按所选评价策略运行单点。")

    app.model_name_text = tk.StringVar(app.root)
    ttk.Label(common, text="模型与权重").grid(row=7, column=0, sticky="w")
    picker = ttk.Menubutton(common, textvariable=app.model_name_text)
    picker.grid(row=7, column=1, sticky="ew", pady=3)
    app._entries["model_enabled"] = picker
    app._editable.append(picker)
    models_menu = tk.Menu(picker, tearoff=False)
    picker.configure(menu=models_menu)

    def use_model(index):
        settings = app._settings_snapshot()
        backend = json.loads(settings["backend_json"])
        models = backend["models"]
        backend["models"] = [models[index], *models[:index], *models[index + 1:]]
        app._apply_settings({**settings, "backend_json": json.dumps(backend, ensure_ascii=False),
                             "model_enabled": True, "soap_enabled": True, "backend_enabled": True},
                            preserve_site_draft=True)

    def load(path):
        if not path:
            return
        try:
            backend = load_backend_config(path, research_goal_default=app.values["research_goal"].get()).as_dict()
            controls = fields(backend, enabled=True)
            for key in ("joint_torsions", "experimental_multidentate", "torsion_max_evaluations",
                        "training_perturbations", "perturbation_scales", "fit_evaluation_budget", "direction_budget_policy"):
                controls.pop(key)
            app._apply_settings({**app._settings_snapshot(), **controls}, preserve_site_draft=True)
            app.status.set("已载入本地模型配置。请核对权重、主要模型和评价方式。")
        except (OSError, ValueError, TypeError) as error:
            app.status.set(f"未载入模型配置：{error}")

    def browse():
        load(filedialog.askopenfilename(parent=app.root, title="打开已有的位点或模型配置", filetypes=(("JSON", "*.json"),)))

    app.browse_backend_config = browse

    def refresh_menu():
        models_menu.delete(0, "end")
        models_menu.add_command(label="几何候选（关闭模型）", command=lambda: app.values["model_enabled"].set(False))
        models = app._update_generation_model(app._settings_snapshot(), refresh=True)
        for index, model in enumerate(models):
            models_menu.add_command(label=model.label, state="normal" if model.selectable else "disabled",
                                    command=lambda i=index: use_model(i))
        configured = Path(__file__).resolve().parent.parent / ".backends"
        profiles = sorted(configured.glob("backend-*.json"))
        models_menu.add_separator()
        for path in profiles:
            models_menu.add_command(label=f"载入已配置模型 · {path.stem.removeprefix('backend-')}",
                                    command=lambda local=path: load(local))
        models_menu.add_command(label="打开配置文件…", command=browse)

    models_menu.configure(postcommand=refresh_menu)
    box = disclosure(frame, "模型优化与选样", row=1, column=0, sticky="ew", pady=3)
    app._search_workflow_widgets = [mode_button]
    for row, key, text in ((0, "backend_enabled", "启用联合后端"),
                           (1, "soap_enabled", "生成后自动选样"),
                           (2, "secondary_enabled", "使用配置中的额外模型复核")):
        button = ttk.Checkbutton(box, text=text, variable=app.values[key])
        button.grid(row=row, column=0, columnspan=2, sticky="w", pady=3)
        app._editable.append(button)
        app._entries[key] = button
    ttk.Button(box, text="设置位点来源…", command=app.configure_site_sources).grid(
        row=3, column=0, columnspan=2, sticky="w", pady=3)
    for row, key, text, choices in ((4, "screening_strategy", "评价策略", SCREENING_STRATEGIES),
                                    (5, "training_output", "训练构型输出", TRAINING_OUTPUTS)):
        app._choice(box, row, key, text, choices)
    for row, key, text in ((6, "selection_budget", "推荐上限"), (7, "model_evaluation_budget", "单点评价总上限"),
                           (8, "relaxation_budget", "预优化起点上限"), (9, "model_max_steps", "每起点最大步数"),
                           (10, "adaptive_rounds", "反馈补采轮数"), (11, "model_fmax", "力阈值 / eV·Å⁻¹"),
                           (12, "model_maxstep", "最大单步 / Å"), (13, "model_energy_window", "搜索低能窗 / eV"),
                           (15, "perturbation_scales", "非平衡扰动比例")):
        field = app._entry(box, row, key, text, width=10)
        if 8 <= row <= 13:
            app._search_workflow_widgets.append(field)
    training = ttk.Checkbutton(box, text="受约束的非平衡扰动", variable=app.values["training_perturbations"])
    training.grid(row=14, column=0, columnspan=2, sticky="w", pady=3)
    app._entries["training_perturbations"] = training
    guard = ttk.Checkbutton(box, text="断键或氢转移持续时提前停止", variable=app.values["model_identity_guard"])
    guard.grid(row=16, column=0, columnspan=2, sticky="w", pady=3)
    app._entries["model_identity_guard"] = guard
    app._search_workflow_widgets.append(guard)
    app._editable.extend((training, guard))
    app.values["research_goal"].trace_add("write", lambda *_args: app._update_controls())
    return box


def model_choices(raw):
    try:
        models = json.loads(raw or "{}").get("models", [])
        if isinstance(models, list) and all(isinstance(model, dict) for model in models):
            return models
    except (AttributeError, TypeError, ValueError):
        pass
    return []


@dataclass(frozen=True)
class ModelDescription:
    name: str
    label: str
    detail: str
    selectable: bool


def model_description(model):
    from .model_artifacts import checkpoint_present
    from .model_routing import profile_for

    try:
        profile = profile_for(model) or {}
    except (AttributeError, KeyError, TypeError, ValueError):
        profile = {}
    system = {"adsorption": "吸附界面", "bulk": "体相", "molecule": "分子"}.get(profile.get("system"), "适用体系未核验")
    name = str(model.get("name") or model.get("kind") or "本地模型")
    weight = model.get("path")
    python = model.get("python")
    public_catalog = model.get("kind") == "public_catalog"
    # Inspect local paths here. The existing runtime checks catalog manifests,
    # imports the model, and evaluates applicability for the actual inputs.
    try:
        weights_present = isinstance(weight, str) and bool(weight) and (
            Path(weight).expanduser().exists() if public_catalog else checkpoint_present(model))
    except (OSError, RuntimeError, ValueError):
        weights_present = False
    try:
        interpreter_present = not python or (isinstance(python, str) and Path(python).expanduser().is_file())
    except (OSError, RuntimeError, ValueError):
        interpreter_present = False
    selectable = False
    if not model.get("enabled", True):
        installation = "已停用"
    elif not weights_present:
        installation = "权重缺失或不完整" if weight else "未指定权重"
    elif not interpreter_present:
        installation = "专用解释器缺失"
    else:
        installation = "权重路径已找到" if public_catalog else "权重已找到"
        selectable = True
    weight_name = Path(weight).name if isinstance(weight, str) and weight else "未指定权重"
    label = " · ".join((name, weight_name, system, installation))
    reference = profile.get("reference", "unverified")
    reference = "参考方法未核验" if reference == "unverified" else reference
    details = [f"{name} · {installation}", weight_name, f"{system} · {reference}"]
    for key, title in (("head", "模型头"), ("task", "模型任务"), ("adapter", "适配器"), ("weight_ref", "目录条目")):
        if model.get(key):
            details.append(f"{title} {model[key]}")
    if selectable:
        device = str(model.get("device") or "cpu").upper()
        details.append(f"{device} · {model.get('threads', 1)} 线程 · 运行待核验")
    elif model.get("disabled_reason"):
        details.append(str(model["disabled_reason"]))
    return ModelDescription(name, label, "\n".join(details), selectable)
