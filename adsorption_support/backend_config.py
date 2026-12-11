"""Serializable scientific-backend settings, separate from desktop controls."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import json
from pathlib import Path


RESEARCH_GOALS = {"structure_search": "较优吸附构型搜索", "training_data": "势函数训练数据准备"}
SCREENING_STRATEGIES = {"geometry": "纯几何", "geometry_ml": "几何预选后 ML", "full_ml": "全库 ML"}
TRAINING_OUTPUTS = {"all": "全部有效构型", "representative": "代表性选样", "custom": "自定义数量"}
STAGED_SCREENING_VERSION = "staged-interface-screening-1.3"
RESUMABLE_SCREENING_STATUSES = {"running", "cancelled", "failed"}


def skips_soap_and_models(research_goal, screening_strategy, training_output):
    return screening_strategy == "geometry" or (research_goal == "training_data" and training_output == "all")


def is_resumable_screening(record):
    return (isinstance(record, dict) and record.get("version") == STAGED_SCREENING_VERSION
            and record.get("status") in RESUMABLE_SCREENING_STATUSES
            and isinstance(record.get("settings"), dict) and isinstance(record.get("input_identity"), str))


@dataclass
class BackendOptions:
    site_backends: tuple = ("native", "pymatgen")
    catkit_python: str | None = None
    catkit_path: str | None = None
    max_image_extent: int = 4
    selection_budget: int = 20
    relaxation_budget: int = 40
    descriptor_budget: int = 2000
    adaptive_rounds: int = 1
    bypass_fraction: float = .1
    soap: dict = field(default_factory=lambda: {"r_cut": 5., "n_max": 6, "l_max": 4, "sigma": .5})
    models: tuple = ()
    relaxation: dict = field(default_factory=lambda: {"max_steps": 50, "fmax": .1, "maxstep": .1})
    postprocess: bool = True
    model_mode: str = "screen_relax"
    research_goal: str = "structure_search"
    screening_strategy: str = "full_ml"
    model_evaluation_budget: int | None = None
    training_output: str = "representative"
    admission: dict = field(default_factory=lambda: {
        "contact_mode": "near_surface", "anchor_elements": [], "contact_radius_ratio": 1.5,
        "fixed_tolerance_angstrom": .002, "surface_motion_angstrom": 1.})
    grouping: dict = field(default_factory=lambda: {
        "soap_distance": .08, "height_angstrom": .35, "angle_degrees": 15.,
        "internal_angstrom": .15, "energy_window_eV": .5})

    @classmethod
    def from_dict(cls, value=None):
        result = cls(**dict(value or {}))
        if not isinstance(result.screening_strategy, str) or result.screening_strategy not in SCREENING_STRATEGIES:
            raise ValueError("screening_strategy 必须为 geometry / geometry_ml / full_ml。")
        if not isinstance(result.training_output, str) or result.training_output not in TRAINING_OUTPUTS:
            raise ValueError("training_output 必须为 all / representative / custom。")
        limit = result.model_evaluation_budget
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("model_evaluation_budget 必须为非负整数或留空。")
        if not isinstance(result.research_goal, str) or result.research_goal not in RESEARCH_GOALS:
            raise ValueError("research_goal 必须为 structure_search 或 training_data。")
        if result.model_mode not in {"single_point", "screen_relax", "direct_relax"}:
            raise ValueError("model_mode 必须为 single_point、screen_relax 或 direct_relax。")
        defaults = cls().admission
        if not isinstance(result.admission, dict) or set(result.admission) - set(defaults):
            raise ValueError("未知的终点审核参数。")
        result.admission = {**defaults, **result.admission}
        if result.admission["contact_mode"] not in {"near_surface", "anchors", "geometry_only"}:
            raise ValueError("终点接触策略必须为 near_surface / anchors / geometry_only。")
        elements = result.admission["anchor_elements"]
        from ase.data import atomic_numbers
        if not isinstance(elements, list) or any(not isinstance(e, str) or e not in atomic_numbers for e in elements):
            raise ValueError("anchor_elements 必须为有效元素列表。")
        if result.admission["contact_mode"] == "anchors" and not elements:
            raise ValueError("anchors 策略需要明确指定 anchor_elements。")
        for key in ("contact_radius_ratio", "fixed_tolerance_angstrom", "surface_motion_angstrom"):
            value = result.admission[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"终点审核 {key} 必须为有限正数。")
        if not isinstance(result.postprocess, bool):
            raise ValueError("postprocess 必须为布尔值。")
        defaults = cls().grouping
        if not isinstance(result.grouping, dict) or set(result.grouping) - set(defaults):
            raise ValueError("未知的相似分组参数。")
        result.grouping = {**defaults, **result.grouping}
        for key, value in result.grouping.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"相似分组 {key} 必须为有限正数。")
        if result.grouping["angle_degrees"] > 90 or result.grouping["soap_distance"] > 2:
            raise ValueError("相似分组角度不可超过 90°，SOAP 距离不可超过 2。")
        if isinstance(result.site_backends, str):
            result.site_backends = result.site_backends.split(",")
        result.site_backends = tuple(dict.fromkeys(result.site_backends))
        if not result.site_backends or set(result.site_backends) - {"native", "spatial", "voronoi", "catkit", "pymatgen", "acat", "autoadsorbate"}:
            raise ValueError("site_backends 必须包含 native / spatial / voronoi / catkit / pymatgen / acat / autoadsorbate。")
        for name in ("selection_budget", "relaxation_budget", "descriptor_budget", "max_image_extent"):
            number = getattr(result, name)
            if isinstance(number, bool) or int(number) != number or number < 1:
                raise ValueError(f"{name} 必须为正整数。")
            setattr(result, name, int(number))
        if result.max_image_extent < 2:
            raise ValueError("max_image_extent 必须至少为 2。")
        flexible_output = result.research_goal == "training_data" and result.training_output in {"all", "custom"}
        if not flexible_output and result.descriptor_budget < max(result.selection_budget, result.relaxation_budget if result.effective_model_mode in {"direct_relax", "screen_relax"} else 1):
            raise ValueError("descriptor_budget 不能小于选样或预弛豫预算。")
        if isinstance(result.adaptive_rounds, bool) or int(result.adaptive_rounds) != result.adaptive_rounds or not 0 <= result.adaptive_rounds <= 3:
            raise ValueError("adaptive_rounds 必须为 0–3 的整数。")
        if not math.isfinite(result.bypass_fraction) or not 0 <= result.bypass_fraction < 1:
            raise ValueError("bypass_fraction 必须在 [0,1) 内。")
        if not isinstance(result.soap, dict) or set(result.soap) - {"r_cut", "n_max", "l_max", "sigma"}:
            raise ValueError("SOAP 参数仅接受 r_cut / n_max / l_max / sigma。")
        if not isinstance(result.relaxation, dict) or set(result.relaxation) - {"max_steps", "fmax", "maxstep", "optimizer", "identity_guard"}:
            raise ValueError("弛豫参数仅接受 max_steps / fmax / maxstep / optimizer / identity_guard。")
        if not isinstance(result.relaxation.get("identity_guard", False), bool):
            raise ValueError("预弛豫 identity_guard 必须为布尔值。")
        for name in ("r_cut", "sigma"):
            value = result.soap.get(name, 5. if name == "r_cut" else .5)
            if isinstance(value, bool) or not math.isfinite(value) or value <= (1 if name == "r_cut" else 0):
                raise ValueError(f"SOAP {name} 必须为有效正数。")
        for name in ("n_max", "l_max"):
            value = result.soap.get(name, 6 if name == "n_max" else 4)
            if isinstance(value, bool) or int(value) != value or value < (1 if name == "n_max" else 0):
                raise ValueError(f"SOAP {name} 必须为有效整数。")
        steps = result.relaxation.get("max_steps", 50)
        if isinstance(steps, bool) or int(steps) != steps or not 0 <= steps <= 50:
            raise ValueError("预弛豫 max_steps 必须为 0–50 的整数。")
        for name in ("fmax", "maxstep"):
            value = result.relaxation.get(name, .1)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"预弛豫 {name} 必须为有限正数。")
        if result.relaxation.get("fmax", .1) > .5:
            raise ValueError("预弛豫 fmax 不应大于 0.5 eV/Å。")
        if result.relaxation.get("optimizer", "FIRE") not in {"FIRE", "BFGS"}:
            raise ValueError("预弛豫 optimizer 必须为 FIRE 或 BFGS。")
        result.models = tuple(dict(model) for model in result.models)
        if result.models and not result.postprocess:
            raise ValueError("模型预弛豫需要启用 SOAP 与后处理。")
        for model in result.models:
            known = {"kind", "path", "python", "head", "task", "device", "dtype", "threads", "timeout", "name", "scope", "energy_quantity", "dispersion", "profile", "applicability", "expected_sha256", "checkpoint_version", "adapter", "adapter_root", "expected_adapter_sha256", "enabled", "disabled_reason", "catalog_root", "weight_ref", "expected_catalog_sha256", "expected_runtime_sha256", "container_runtime"}
            if set(model) - known:
                raise ValueError(f"未知模型配置字段：{sorted(set(model) - known)}")
            if model.get("kind") not in {"mace", "uma", "chgnet", "nep", "deepmd", "shared_umlp", "public_catalog"}:
                raise ValueError("模型 kind 必须是 mace / uma / chgnet / nep / deepmd / shared_umlp / public_catalog。")
            if not model.get("path"):
                raise ValueError("模型必须指定本地 path。")
            if not isinstance(model.get("enabled", True), bool):
                raise ValueError("模型 enabled 必须为布尔值。")
            if model.get("enabled") is False and (not isinstance(model.get("disabled_reason"), str) or not model["disabled_reason"].strip()):
                raise ValueError("停用模型需要明确 disabled_reason。")
            if model.get("disabled_reason") is not None and model.get("enabled", True):
                raise ValueError("disabled_reason 仅用于明确停用的模型。")
            from .model_routing import profile_for
            profile_for(model)
            if "checkpoint_version" in model and (model["kind"] != "chgnet" or model["checkpoint_version"] not in {"0.2.0", "0.3.0", "r2scan"}):
                raise ValueError("checkpoint_version 仅用于 CHGNet 0.2.0 / 0.3.0 / r2scan 的显式兼容设置。")
            for field_name in ("expected_sha256", "expected_adapter_sha256", "expected_catalog_sha256", "expected_runtime_sha256"):
                checksum = model.get(field_name)
                if checksum is not None and (not isinstance(checksum, str) or len(checksum) != 64
                        or any(c not in "0123456789abcdef" for c in checksum)):
                    raise ValueError(f"{field_name} 必须是小写 SHA256 散列。")
            if model["kind"] in {"nep", "deepmd", "shared_umlp", "public_catalog"} and model.get("device", "cpu") != "cpu":
                raise ValueError("NEP／DeepMD／共享 uMLPs 适配器使用 CPU，不调用登录节点 GPU。")
            if model["kind"] == "shared_umlp":
                from .shared_models import ADAPTERS
                if model.get("adapter") not in ADAPTERS or not model.get("adapter_root"):
                    raise ValueError("shared_umlp 需要明确的 adapter 别名及本地 adapter_root。")
            elif model["kind"] == "public_catalog":
                required = ("catalog_root", "weight_ref", "python", "expected_catalog_sha256", "expected_adapter_sha256", "expected_runtime_sha256", "expected_sha256")
                if any(not isinstance(model.get(key), str) or not model[key].strip() for key in required):
                    raise ValueError("public_catalog 需要目录、精确 weight_ref、专用解释器及目录／适配器／运行入口／权重散列。")
                if any(key in model for key in ("adapter", "adapter_root", "head", "task")):
                    raise ValueError("public_catalog 的模型身份由精确目录条目决定，不接受 adapter/head/task 覆盖。")
                if model.get("threads", 1) > 10:
                    raise ValueError("公共模型入口 threads 不得超过 10。")
                if "container_runtime" in model:
                    from .catalog_models import validate_container_runtime
                    validate_container_runtime(model["container_runtime"])
            elif any(key in model for key in ("adapter", "adapter_root", "expected_adapter_sha256")):
                raise ValueError("共享适配器字段仅用于 shared_umlp。")
            if model["kind"] != "public_catalog" and any(key in model for key in ("catalog_root", "weight_ref", "expected_catalog_sha256", "expected_runtime_sha256", "container_runtime")):
                raise ValueError("公共目录字段仅用于 public_catalog。")
            if model.get("device", "cpu") not in {"cpu", "mps", "cuda"}:
                raise ValueError("模型 device 必须为 cpu / mps / cuda。")
            if model.get("dtype", "float64") not in {"float64", "float32"}:
                raise ValueError("模型 dtype 必须为 float64 / float32。")
            if isinstance(model.get("threads", 1), bool) or int(model.get("threads", 1)) != model.get("threads", 1) or model.get("threads", 1) < 1:
                raise ValueError("模型 threads 必须为正整数。")
            if not math.isfinite(model.get("timeout", 180)) or model.get("timeout", 180) <= 0:
                raise ValueError("模型 timeout 必须为有限正数。")
            dispersion = model.get("dispersion")
            if dispersion is not None and (model["kind"] != "mace" or not isinstance(dispersion, dict)
                    or dispersion.get("functional") != "pbe" or dispersion.get("damping", "d3bj") != "d3bj"
                    or set(dispersion) - {"functional", "damping", "path", "three_body"}):
                raise ValueError("显式色散配置目前支持 MACE + PBE D3(BJ)。")
        return result

    def as_dict(self):
        return asdict(self)

    @property
    def effective_model_mode(self):
        """The goal selects computation without overwriting the saved search preference."""
        if self.research_goal == "training_data" or self.screening_strategy == "geometry":
            return "single_point"
        return self.model_mode

    def validate_sampling(self, sampling):
        if self.research_goal == "training_data" and sampling.get("energy_prune"):
            raise ValueError("训练数据准备保留合理非平衡构象，请关闭孤立分子能量窗剔除。")


def load_backend_config(path, *, research_goal_default=None):
    """Resolve checkpoint/config paths relative to the file, not shell cwd."""
    path = Path(path).expanduser().resolve(strict=True)
    data = json.loads(path.read_text(encoding="utf-8"))
    if research_goal_default is not None:
        data.setdefault("research_goal", research_goal_default)
    for name in ("catkit_python", "catkit_path"):
        if data.get(name):
            value = Path(data[name]).expanduser()
            data[name] = str(value if value.is_absolute() else path.parent / value)
    for model in data.get("models", []):
        for name in ("path", "python", "adapter_root", "catalog_root"):
            if model.get(name):
                value = Path(model[name]).expanduser()
                # Keep venv Python symlinks intact; resolving those can bypass
                # the environment's site-packages.
                model[name] = str(value if value.is_absolute() else path.parent / value)
        if (model.get("dispersion") or {}).get("path"):
            value = Path(model["dispersion"]["path"]).expanduser()
            model["dispersion"]["path"] = str(value if value.is_absolute() else path.parent / value)
    return BackendOptions.from_dict(data)
