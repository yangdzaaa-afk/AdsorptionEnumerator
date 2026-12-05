"""Versioned, editable offline workflow defaults shared by both interfaces."""

from copy import deepcopy
import importlib.util
import os
from pathlib import Path

from .backend_config import BackendOptions, load_backend_config
from .geometry import resolve_search_strategy


PRESET_VERSION = "balanced-offline-3.9.2"
STARTUP_NOTICE = (f"推荐基线：{PRESET_VERSION}。所有参数和流程开关都可以修改，并非固定不变；"
                  "加载或修改设置后，以开始前显示的实际步骤、预算与输出位置为准。")


def recommended_backend():
    """Local configuration is explicit; weights are never downloaded."""
    configured = os.environ.get("ADSORPTION_BACKEND_CONFIG")
    if configured:
        return load_backend_config(configured).as_dict()
    installed = Path(__file__).resolve().parents[1] / ".backends/default-backend.json"
    if installed.is_file():
        return load_backend_config(installed).as_dict()
    options = BackendOptions(model_mode="screen_relax").as_dict()
    catkit = Path(__file__).resolve().parents[1] / ".backends/catkit"
    if catkit.is_dir():
        options["catkit_path"] = str(catkit)
    return options


def recommended_settings(config):
    result = deepcopy(config)
    result.update(offline=True)
    result.setdefault("options", {})["workflow_preset"] = PRESET_VERSION
    result["options"]["search_strategy"] = resolve_search_strategy(result)
    if "backend" not in result:
        result["backend"] = recommended_backend()
    return result


def workflow_text(config):
    options = config.get("options", {})
    backend = config.get("backend")
    steps = ["周期几何", "CHON 匹配" if options.get("chemistry_policy", "chon") == "chon" else "全部几何假设",
             "严格去重"]
    if backend is not None:
        settings = BackendOptions.from_dict(backend)
        settings.validate_sampling(options)
        steps.insert(0, "联合位点 " + "+".join(settings.site_backends))
        if settings.research_goal == "training_data":
            steps.append("科研用途：势函数训练数据准备")
            if settings.postprocess:
                steps.append("适用模型单点评价，保持原始坐标" if settings.models else "几何多样性选样（ML 未启用）")
                steps.append(f"覆盖几何与可用能量/受力区域，VASP 单点标注上限 {settings.selection_budget}")
                steps.append("预测失败保留几何探索，不用低能窗口或弛豫收敛筛除")
            else:
                steps.append("自动选样未启用，保留几何候选供人工选择")
            return " → ".join(steps)
        single_point = bool(settings.models) and settings.model_mode == "single_point"
        staged = bool(settings.models) and settings.model_mode == "screen_relax"
        if not single_point and not staged:
            steps.append(f"SOAP 多样性选样（推荐上限 {settings.selection_budget}）" if settings.postprocess else "SOAP/模型后处理：未启用")
        if settings.models:
            steps.append("按输入核对模型适用域（无匹配则几何选样）")
            steps.append("全库单点初筛 → 不同组代表预优化 → 身份/接触审核 → 终点分组推荐" if staged else
                         "ML 全库单点能量/力筛选（坐标不变）" if settings.model_mode == "single_point" else
                         f"本地模型预弛豫（总起点上限 {settings.relaxation_budget}，最多 {settings.relaxation.get('max_steps', 50)} 步）")
            if single_point:
                steps.append(f"实际几何分组＋组内低能代表（上限 {settings.selection_budget}，不凑满）")
            if len(settings.models) > 1:
                steps.append(f"注册 {len(settings.models)} 个模型，适用者才参与复核")
            if settings.adaptive_rounds and settings.model_mode == "relax":
                steps.append(f"反馈补采 {settings.adaptive_rounds} 轮（计入总预算）")
        else:
            steps.append("模型预弛豫/复核：未启用")
    else:
        steps.append("SOAP/模型后处理：未启用")
    steps.append("柔性扭转：" + ("启用" if options.get("joint_torsions") else "未启用"))
    if resolve_search_strategy(config) == "adaptive":
        steps.append("渐进预算＋参考姿态/Sobol取向（实验）；不代表低能收敛")
    return " → ".join(steps)


def screening_plan_text(config):
    """Put the chosen screening mode next to the generation confirmation."""
    if config.get("backend") is None:
        return "筛选模式：几何生成；SOAP 推荐与 ML 预筛选均未启用，结果需自行选样。"
    options = BackendOptions.from_dict(config["backend"])
    options.validate_sampling(config.get("options", {}))
    if options.research_goal == "training_data":
        if not options.postprocess:
            return "科研用途：训练数据准备；自动推荐已关闭，保留原始几何候选供人工选样。"
        prediction = ("适用模型做单点能量和力评价，预测失败不自动排除有效几何。" if options.models else
                      "ML 未启用，仅按几何多样性选样，不计算模型能量或力。")
        return ("科研用途：势函数训练数据准备；" + prediction +
                f"保持原始坐标，不做模型预优化；覆盖几何与可用预测区域，最多推荐 {options.selection_budget} 个供 VASP 单点能量/力标注。"
                "不用低能窗口或收敛要求筛除非平衡结构，完整候选库保留。")
    if not options.postprocess:
        return "筛选模式：几何生成；SOAP 推荐与 ML 预筛选均已关闭，结果需自行选样。"
    target = f"最终推荐上限 {options.selection_budget} 个／中间体；完整候选库保留用于追溯。"
    if not options.models:
        return "筛选模式：SOAP 几何多样性；ML 未启用，不计算模型能量或力。" + target
    names = "、".join(model.get("name") or model.get("kind", "未命名") for model in options.models)
    routing = (f"已注册 {len(options.models)} 个模型，按输入核对适用域；无匹配时使用几何多样性选样。"
               if len(options.models) > 1 else f"模型 {names}，计算前核对适用域；无匹配时使用几何多样性选样。")
    if options.model_mode == "screen_relax":
        return (f"筛选模式：全库单点初筛＋代表预优化；{routing}"
                f"最多预优化 {options.relaxation_budget} 个起点，每个最多 {options.relaxation.get('max_steps', 50)} 步；"
                "只推荐数值收敛、身份与终点审核通过的组代表，不补满。" + target)
    if options.model_mode == "single_point":
        return (f"筛选模式：ML 全库单点＋SOAP；{routing}适用时所有有效候选逐个计算能量和力，坐标不变。" + target)
    return (f"筛选模式：ML 预弛豫＋SOAP 多样性；{routing}"
            f"最多预弛豫 {options.relaxation_budget} 个起点，每个最多 {options.relaxation.get('max_steps', 50)} 步。" + target)


def next_output_directory(surface):
    parent = Path(surface).expanduser().resolve().parent.parent
    for index in range(1, 1000000):
        candidate = parent / f"adsorption_{index:03d}"
        if not candidate.exists():
            return candidate
    raise ValueError("同级结果目录编号已用尽，请指定输出目录。")


def validate_runtime(config):
    """Explain missing requested components before an expensive generation."""
    backend = config.get("backend")
    if backend is None:
        return
    options = BackendOptions.from_dict(backend)
    options.validate_sampling(config.get("options", {}))
    missing = []
    if options.postprocess and importlib.util.find_spec("dscribe") is None:
        missing.append("SOAP 需要 DScribe：安装 requirements-backend.txt")
    if "catkit" in options.site_backends and not options.catkit_python:
        local = Path(options.catkit_path) if options.catkit_path else None
        if not (local and (local / "catkit/__init__.py").is_file()) and importlib.util.find_spec("catkit") is None:
            missing.append("CatKit 未安装：按 docs/BACKEND.zh-CN.md 安装 CatKit 0.5.4，或在流程设置修改位点来源")
    # Model readiness belongs to input-aware routing. One optional missing
    # model must not block geometry generation or another matching model.
    if missing:
        raise ValueError("；".join(missing) + "。已填写的设置保留，可修改流程后重试。")
