"""Versioned, editable offline workflow defaults shared by both interfaces."""

from copy import deepcopy
import importlib.util
import os
from pathlib import Path

from .backend_config import BackendOptions, load_backend_config


PRESET_VERSION = "balanced-offline-3.7.0"
STARTUP_NOTICE = ("推荐基线：balanced-offline-3.7.0。所有参数和流程开关都可以修改，并非固定不变；"
                  "加载或修改设置后，以开始前显示的实际步骤、预算与输出位置为准。")


def recommended_backend():
    """Local configuration is explicit; weights are never downloaded."""
    configured = os.environ.get("ADSORPTION_BACKEND_CONFIG")
    if configured:
        return load_backend_config(configured).as_dict()
    options = BackendOptions().as_dict()
    catkit = Path(__file__).resolve().parents[1] / ".backends/catkit"
    if catkit.is_dir():
        options["catkit_path"] = str(catkit)
    return options


def recommended_settings(config):
    result = deepcopy(config)
    result.update(offline=True)
    result.setdefault("options", {})["workflow_preset"] = PRESET_VERSION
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
        steps.insert(0, "联合位点 " + "+".join(settings.site_backends))
        steps.append(f"SOAP 多样性选样（推荐上限 {settings.selection_budget}）" if settings.postprocess else "SOAP/模型后处理：未启用")
        if settings.models:
            steps.append(f"本地模型预弛豫（总起点上限 {settings.relaxation_budget}，"
                         f"最多 {settings.relaxation.get('max_steps', 50)} 步）")
            if len(settings.models) > 1:
                steps.append(f"额外 {len(settings.models) - 1} 个模型复核")
            if settings.adaptive_rounds:
                steps.append(f"反馈补采 {settings.adaptive_rounds} 轮（计入总预算）")
        else:
            steps.append("模型预弛豫/复核：未启用")
    else:
        steps.append("SOAP/模型后处理：未启用")
    steps.append("柔性扭转：" + ("启用" if options.get("joint_torsions") else "未启用"))
    return " → ".join(steps)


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
    missing = []
    if options.postprocess and importlib.util.find_spec("dscribe") is None:
        missing.append("SOAP 需要 DScribe：安装 requirements-backend.txt")
    if "catkit" in options.site_backends and not options.catkit_python:
        local = Path(options.catkit_path) if options.catkit_path else None
        if not (local and (local / "catkit/__init__.py").is_file()) and importlib.util.find_spec("catkit") is None:
            missing.append("CatKit 未安装：按 docs/BACKEND.zh-CN.md 安装 CatKit 0.5.4，或在流程设置修改位点来源")
    for model in options.models:
        if not Path(model.get("path", "")).expanduser().is_file():
            missing.append(f"本地模型文件不存在：{model.get('path')}")
        if model.get("python") and not Path(model["python"]).is_file():
            missing.append(f"模型解释器不存在：{model['python']}")
    if missing:
        raise ValueError("；".join(missing) + "。已填写的设置保留，可修改流程后重试。")
