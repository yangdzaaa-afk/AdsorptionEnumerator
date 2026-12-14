"""跨平台的独立吸附构型生成界面，原生文件拖放由 tkinterdnd2 提供。

``create_app(root, callback, defaults)`` 构建界面而不进入 mainloop，便于测试。
生成回调在后台线程中执行；所有 Tk 调用都留在主线程。
"""

from __future__ import annotations

import csv
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tempfile
import time
import traceback
import uuid
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable

from .result_selection import (
    browser_notes, export_selected, load_browser_state, load_run, safe_candidate_path,
    save_browser_state, export_preview, checked_rows, selection_conflict, selection_counts, selection_source,
)
from .task_store import (TaskStore, atomic_json, cli_command, compare_settings,
                         SETTINGS_VERSION, TASK_SETTINGS_VERSION)
from .tasks import make_task_item, task_result_status, valid_task_item
from .result_catalog import VIEWS, CATEGORIES, in_category, decoded, screening_summary, view_rows, matches_hypothesis
from .workflow import screening_plan_text, workflow_text
from .contact_distances import POLICIES as DISTANCE_POLICIES, prior_text, resolve_distance_policy
from .geometry import (SEARCH_STRATEGIES, NOVELTY_POLICIES, NOVELTY_ARCHIVES, LOCAL_SEARCH_POLICIES,
                       SamplingOptions, resolve_search_strategy, CONFORMER_POLICIES, DIRECTION_BUDGET_POLICIES)
from .backend_config import SCREENING_STRATEGIES, TRAINING_OUTPUTS
from .result_labels import (
    label as status_label, endpoint_evidence_lines, geometry_evidence_lines, flags_text, pose_difference_lines,
    visible_axis_tilt, pose_advice as _pose_advice,
)
from .guided_setup import _set_text
from .identity import AMBIGUOUS_INPUTS, MoleculeFileChanged
from .input_preflight import SurfaceFileChanged


def make_embedded_preview(parent, **callbacks):
    """Import the optional renderer only when building the result viewport."""
    from .embedded_viewer import create_embedded_preview
    return create_embedded_preview(parent, **callbacks)


DEFAULTS = {
    "poscar": "POSCAR", "adsorbate": "CO2", "output": "adsorption_results",
    "site_types": ("ontop", "bridge", "hollow"), "repeat": (1, 1, 1),
    "offline": True, "seed": 61453, "optimize": True, "make_plot": True,
    "task_name": "", **asdict(SamplingOptions()),
}

PIPELINES = {"periodic_contact_v3": "周期接触与分层采样 v3"}
ADAPTIVE_ANGLE_NOTICE = ("自适应采样的普通单齿与自由取向使用参考姿态和 Sobol 取向，"
                         "不受角度网格限制。若要指定单齿倾角，请切换到稳定分层采样。")
SURFACE_SIDES = {"top": "上表面", "bottom": "下表面", "both": "双面"}
GEOMETRY_MODES = {"slab": "自动检查真空表面", "manual": "手动指定表面模式（记录判断依据）",
                  "particle": "独立颗粒（三维非周期）"}
CHEMISTRY_POLICIES = {"chon": "CHON 完整分子化学分析", "geometry": "保留全部几何假设"}
BINDING_LABELS = {"single": "单齿", "chelate_same_center": "双齿连接同一中心", "cross_center": "双齿跨两个中心",
                  "pi": "π 接触", "ring": "环面接触", "free": "自由取向", "triple": "三齿（实验）"}
EXPERIMENT_KEYS = ("novelty_policy", "novelty_archive", "local_refinement", "local_search_policy", "local_max_depth")
CHOICE_FIELDS = {"pipeline": PIPELINES, "surface_side": SURFACE_SIDES, "geometry_mode": GEOMETRY_MODES,
                "chemistry_policy": CHEMISTRY_POLICIES, "distance_policy": DISTANCE_POLICIES,
                "search_strategy": SEARCH_STRATEGIES, "novelty_policy": NOVELTY_POLICIES,
                "novelty_archive": NOVELTY_ARCHIVES, "local_search_policy": LOCAL_SEARCH_POLICIES}
CHOICE_FIELDS.update(screening_strategy=SCREENING_STRATEGIES, training_output=TRAINING_OUTPUTS)
CHOICE_FIELDS["conformer_policy"] = CONFORMER_POLICIES


def _experiment_settings(values):
    values = {**values, **(values.get("options") or {})}
    return {field: values.get(field, DEFAULTS[field]) for field in EXPERIMENT_KEYS}

STAT_LABELS = (
    ("sampled", "原始起点"),
    ("accepted", "已保留"),
    ("attempted", "含修复检查"),
    ("duplicate", "重复"),
    ("similarity", "近似归组"),
    ("flagged", "带标记保留"),
    ("repaired", "修复保留"),
    ("collision", "表面碰撞"),
    ("periodic_collision", "周期碰撞"),
    ("below_surface", "进入表面"),
    ("outside_cell", "越出晶胞"),
    ("invalid", "无效"),
)


def generation_summary(config, *, identity=None, counts=None):
    """Describe the effective public configuration without claiming coverage."""
    options = config.get("options") or {}
    side = SURFACE_SIDES.get(options.get("surface_side"), options.get("surface_side", "未记录"))
    region = options.get("surface_region_indices") or ()
    region_text = "全表面" if not region else "原始基底原子 " + ",".join(map(str, region))
    rule = "至少一个配位中心在选区内" if options.get("surface_region_rule", "any") == "any" else "全部配位中心在选区内"
    site_count = len(options.get("selected_site_ids") or ())
    if options.get("site_selection_mode") == "combination" and options.get("site_combinations"):
        scope = f"{len(options['site_combinations'])} 组指定多齿组合"
    elif site_count:
        selected_kind = "参考起点" if options.get("site_selection_mode") == "reference" else "结合中心"
        scope = f"{site_count} 个指定{selected_kind}"
    else:
        scope = "完整位点库" if options.get("site_catalog") else "按当前表面与选区分析"
    if site_count >= 2 and options.get("site_selection_mode") != "reference":
        scope += " · 相对 A 最近像" if options.get("site_image_policy") == "nearest" else " · 位点库原像"
    bindings = "、".join(BINDING_LABELS.get(item, item) for item in options.get("binding_kinds", ()))
    scales = options.get("distance_scales", ())
    formula = (identity or {}).get("formula") or config.get("adsorbate", "未解析")
    lines = [
        f"表面：{Path(str(config.get('poscar', ''))).name}；{side}；扩胞 {_display(config.get('repeat'))}",
        f"分子：{formula}；区域：{region_text}（{rule}）；搜索范围：{scope}",
        f"结合方式：{bindings or '未记录'}；允许锚点：{options.get('anchors', 'heavy')}；必须同时结合：{_display(options.get('required_anchor_indices')) or '未指定'}",
        f"目标原子对接触距离：{DISTANCE_POLICIES.get(options.get('distance_policy', 'auto'))} × {_display(scales)}，共 {len(scales)} 层；这是原子间距离，非法向高度。",
        f"内部构象请求 {options.get('conformers', '未记录')} 个；每分层起点上限 {options.get('budget_per_stratum', '未记录')}；总起点预算上限 {options.get('max_candidates', '未记录')}。",
        "起点预算限制尝试数量，所有位点共用。修复变体另计，写出数不能预先保证，可多于或少于起点数。",
        f"拟合评价上限 {options.get('fit_evaluation_budget') if options.get('fit_evaluation_budget') is not None else '未设'}，停止后保留已完成的结构。",
        f"输出根目录：{config.get('output', '')}（正式运行另建独立子目录）",
    ]
    if counts:
        lines.insert(0, f"预检：全表面几何位点 {counts.get('sites', '未计算')} 个，内部构象 {counts.get('conformers', '未计算')} 个。")
    else:
        lines.insert(4, "位点数与去重后的内部构象数待预检。")
    lines.append("实际启用流程：" + workflow_text(config))
    if resolve_search_strategy(config) == "adaptive":
        lines.append(ADAPTIVE_ANGLE_NOTICE)
    lines.append(screening_plan_text(config))
    return "\n".join(lines)


def small_trial_config(config):
    """Reduce explicit sampling budgets while preserving chemistry and region."""
    result = deepcopy(config)
    options = result.setdefault("options", {})
    options["conformers"] = min(2, int(options.get("conformers", 1)))
    options["budget_per_stratum"] = min(2, int(options.get("budget_per_stratum", 1)))
    options["max_candidates"] = min(100, int(options.get("max_candidates", 100)))
    if not options.get("site_catalog"):
        options["off_symmetry"] = min(1, int(options.get("off_symmetry", 0)))
    options["free_orientations"] = min(1, int(options.get("free_orientations", 0)))
    return result


def zero_result_recovery(stats, message=""):
    """Choose a concrete editable setting from the recorded rejection cause."""
    counts = {}
    for key in ("periodic_collision", "collision", "below_surface", "outside_cell", "invalid"):
        try:
            counts[key] = max(0, int(stats.get(key, 0)))
        except (TypeError, ValueError):
            counts[key] = 0
    dominant = max(counts, key=counts.get)
    if (counts[dominant] and dominant == "periodic_collision") or "周期副本" in message or "periodic" in message.lower():
        return "repeat", f"周期副本重叠 {counts['periodic_collision']:,} 次；先检查面内扩胞，保持其他设置。"
    if any(word in message.lower() for word in ("选区", "region", "分层", "stream", "strata")) or not any(counts.values()):
        return "surface_region_indices", "未得到可用起点；先检查表面选区、必需锚点和结合方式，再扩大搜索范围。"
    return "distance_scales", f"主要记录为{dict(STAT_LABELS).get(dominant, dominant)} {counts[dominant]:,} 次；先检查目标接触距离与结合原子。"


class InputError(ValueError):
    """用户可在界面中直接修正的参数错误。"""

    def __init__(self, field: str, message: str):
        super().__init__(message)
        self.field = field


def _numbers(value, field: str, label: str, *, integer=False, positive=False):
    tokens = list(value) if isinstance(value, (list, tuple)) else re.split(r"[,，;；\s]+", str(value).strip())
    if not tokens or tokens == [""]:
        raise InputError(field, f"请填写{label}；多个值用逗号分隔。")
    try:
        values = [int(token) if integer else float(token) for token in tokens]
    except (TypeError, ValueError) as exc:
        raise InputError(field, f"{label}应为{'整数' if integer else '数字'}，多个值用逗号分隔。") from exc
    if any(not math.isfinite(value) for value in values):
        raise InputError(field, f"{label}必须是有限数字。")
    if positive and any(value <= 0 for value in values):
        raise InputError(field, f"{label}必须大于 0。")
    return values


def _similarity_tolerance(value) -> float:
    values = _numbers(value, "similarity_tol", "近似精简容差")
    if len(values) != 1 or values[0] < 0:
        raise InputError("similarity_tol", "近似精简容差应为一个不小于 0 的有限数字。")
    return values[0]


def parse_settings(values: dict) -> dict:
    """校验普通字典，返回可直接传给 generate 的关键字参数。"""
    from .workflow_controls import validate_snapshot_keys
    try:
        validate_snapshot_keys(values)
    except ValueError as error:
        raise InputError("settings", str(error)) from error
    config = {}
    for field, label in (("poscar", "POSCAR 文件"), ("adsorbate", "分子输入"), ("output", "输出目录")):
        text = str(values.get(field, "")).strip()
        if not text:
            raise InputError(field, f"请填写{label}。")
        config[field] = str(Path(text).expanduser()) if field != "adsorbate" else text
    if issue := AMBIGUOUS_INPUTS.get(config["adsorbate"].casefold()):
        raise InputError("adsorbate", issue)
    if not Path(config["poscar"]).is_file():
        raise InputError("poscar", f"POSCAR 文件不存在：{config['poscar']}")
    if Path(config["output"]).exists() and not Path(config["output"]).is_dir():
        raise InputError("output", "输出目录指向已有文件，请选择一个目录。")

    def scalar(field, label, *, integer=False, minimum=None, strict=False):
        result = _numbers(values.get(field, ""), field, label, integer=integer)
        if len(result) != 1:
            raise InputError(field, f"{label}只能填写一个值。")
        result = result[0]
        if minimum is not None and (result <= minimum if strict else result < minimum):
            operator = "大于" if strict else "不小于"
            raise InputError(field, f"{label}应{operator} {minimum}。")
        return result

    config["seed"] = scalar("seed", "随机种子", integer=True, minimum=0)
    if config["seed"] > 2147483647:
        raise InputError("seed", "随机种子应不大于 2147483647。")
    repeat = _numbers(values.get("repeat", ""), "repeat", "扩胞倍数", integer=True, positive=True)
    if len(repeat) != 3:
        raise InputError("repeat", "扩胞倍数需要三个正整数，例如 2,2,1。")
    if repeat[2] != 1:
        raise InputError("repeat", "表面扩胞的 c 方向必须为 1，例如 2,2,1。")
    config["repeat"] = tuple(repeat)
    kinds = values.get("site_types", ())
    if isinstance(kinds, str):
        kinds = tuple(item for item in re.split(r"[,，\s]+", kinds) if item)
    kinds = tuple(kinds)
    if not kinds or set(kinds) - {"ontop", "bridge", "hollow"}:
        raise InputError("site_types", "至少选择一种吸附位点：ontop、bridge 或 hollow。")
    config["site_types"] = kinds
    for field in ("offline", "optimize", "make_plot"):
        config[field] = bool(values.get(field, DEFAULTS[field]))

    options = {
        "conformers": scalar("conformers", "构象采样数", integer=True, minimum=1),
        "conformer_rmsd": scalar("conformer_rmsd", "构象全原子 RMSD 阈值", minimum=0, strict=True),
        "energy_window": scalar("energy_window", "构象能量窗口", minimum=0),
        "dedup_tol": scalar("dedup_tol", "结构去重容差", minimum=0, strict=True),
        "similarity_tol": _similarity_tolerance(values.get("similarity_tol", DEFAULTS["similarity_tol"])),
        "collision_scale": scalar("collision_scale", "碰撞半径系数", minimum=0, strict=True),
        "max_candidates": scalar("max_candidates", "最大候选数", integer=True, minimum=1),
    }
    for field, choices, label in (("pipeline", PIPELINES, "生成算法"), ("surface_side", SURFACE_SIDES, "吸附面"),
                                  ("search_strategy", SEARCH_STRATEGIES, "采样策略"),
                                  ("novelty_policy", NOVELTY_POLICIES, "新颖性反馈"),
                                  ("novelty_archive", NOVELTY_ARCHIVES, "新颖性档案"),
                                  ("local_search_policy", LOCAL_SEARCH_POLICIES, "局部搜索尺度"),
                                  ("geometry_mode", GEOMETRY_MODES, "表面模式"),
                                  ("chemistry_policy", CHEMISTRY_POLICIES, "化学分析")):
        value = str(values.get(field, DEFAULTS[field])).strip()
        value = {display: key for key, display in choices.items()}.get(value, value)
        if value not in choices:
            raise InputError(field, f"请选择有效的{label}。")
        options[field] = value
    try:
        options["search_strategy"] = resolve_search_strategy(options)
    except ValueError as error:
        raise InputError("search_strategy", str(error)) from error
    scales = _numbers(values.get("distance_scales", DEFAULTS["distance_scales"]), "distance_scales", "接触距离比例", positive=True)
    if len(scales) != len(set(scales)):
        raise InputError("distance_scales", "接触距离比例不能重复。")
    options["distance_scales"] = scales
    try:
        options["distance_policy"] = resolve_distance_policy(values)
    except ValueError as error:
        raise InputError("distance_policy", "请选择有效的距离策略。") from error
    for field, label, minimum in (("free_orientations", "自由取向数", 0), ("off_symmetry", "偏离高对称点采样数", 0), ("max_denticity", "最大结合齿数", 1), ("budget_per_stratum", "每分层起点上限", 1)):
        raw = values.get(field, DEFAULTS[field])
        numbers = _numbers(raw, field, label, integer=True)
        if len(numbers) != 1 or numbers[0] < minimum:
            raise InputError(field, f"{label}应为不小于 {minimum} 的整数。")
        options[field] = numbers[0]
    experimental = bool(values.get("experimental_multidentate", False))
    if options["max_denticity"] > (3 if experimental else 2):
        raise InputError("max_denticity", "最大结合齿数支持 1、2；三齿需要启用实验多齿映射。")
    for field in ("energy_prune",):
        options[field] = bool(values.get(field, DEFAULTS[field]))
    for field, label in (("molecular_charge", "分子净电荷"), ("molecular_multiplicity", "自旋多重度")):
        value = values.get(field)
        if value is None or str(value).strip() == "":
            options[field] = None
            continue
        numbers = _numbers(value, field, label, integer=True)
        if len(numbers) != 1 or (field == "molecular_multiplicity" and numbers[0] < 1):
            raise InputError(field, f"{label}需要{'正' if field == 'molecular_multiplicity' else '一个'}整数；留空沿用来源信息。")
        options[field] = numbers[0]
    if options["collision_scale"] > 1:
        raise InputError("collision_scale", "碰撞半径系数应大于 0 且不大于 1。")
    anchors = str(values.get("anchors", "heavy")).strip().lower()
    if anchors not in {"heavy", "all"}:
        indices = _numbers(anchors, "anchors", "结合原子序号", integer=True, positive=True)
        if len(indices) != len(set(indices)):
            raise InputError("anchors", "结合原子序号不能重复。")
        anchors = ",".join(str(index) for index in indices)
    options["anchors"] = anchors
    for field, label in (("surface_region_indices", "表面选区原子编号"), ("required_anchor_indices", "必须同时结合的分子原子编号")):
        value = values.get(field, ())
        options[field] = tuple(_numbers(value, field, label, integer=True, positive=True)) if value and str(value).strip() else ()
        if len(options[field]) != len(set(options[field])):
            raise InputError(field, f"{label}不能重复。")
    if len(options["required_anchor_indices"]) > (3 if experimental else 2):
        raise InputError("required_anchor_indices", "支持最多两个必需锚点；三个需要启用实验多齿映射。")
    rule = values.get("surface_region_rule", "any")
    options["surface_region_rule"] = {"至少一个中心在选区内": "any", "全部中心都在选区内": "all"}.get(rule, rule)
    if options["surface_region_rule"] not in {"any", "all"}:
        raise InputError("surface_region_rule", "请选择有效的表面选区规则。")
    kinds = values.get("binding_kinds", DEFAULTS["binding_kinds"])
    if isinstance(kinds, str):
        kinds = tuple(item for item in re.split(r"[,，\s]+", kinds) if item)
    if not kinds or set(kinds) - set(BINDING_LABELS):
        raise InputError("binding_kinds", "请至少选择一种结合方式。")
    options["binding_kinds"] = tuple(kinds)
    for field, label in (("azimuths", "方位角"), ("tilts", "倾斜角"), ("rolls", "自转角")):
        angles = _numbers(values.get(field, ""), field, label)
        if len(angles) != len(set(angles)):
            raise InputError(field, f"{label}不能有重复值。")
        if field == "tilts" and any(angle < 0 or angle > 180 for angle in angles):
            raise InputError(field, "倾斜角必须在 0 到 180° 之间。")
        options[field] = angles
    config["options"] = options
    options["workflow_preset"] = values.get("workflow_preset") or None
    options["site_catalog"] = str(values.get("site_catalog") or "").strip() or None
    raw_sites = values.get("selected_site_ids") or ()
    options["selected_site_ids"] = tuple(v for v in re.split(r"[,，\s]+", raw_sites.strip()) if v) if isinstance(raw_sites, str) else tuple(raw_sites)
    options["site_selection_mode"] = values.get("site_selection_mode", DEFAULTS["site_selection_mode"])
    options["site_image_policy"] = values.get("site_image_policy", DEFAULTS["site_image_policy"])
    options["site_sampling_policy"] = values.get("site_sampling_policy", "all")
    raw_direction_budget = values.get("direction_budget_policy", "individual")
    options["direction_budget_policy"] = {label: key for key, label in DIRECTION_BUDGET_POLICIES.items()}.get(
        raw_direction_budget, raw_direction_budget)
    raw_combinations = values.get("site_combinations") or []
    options["site_combinations"] = json.loads(raw_combinations) if isinstance(raw_combinations, str) else raw_combinations
    options["joint_torsions"] = bool(values.get("joint_torsions", False))
    options["experimental_multidentate"] = experimental
    options["torsion_max_evaluations"] = int(values.get("torsion_max_evaluations", 80))
    options["training_perturbations"] = bool(values.get("training_perturbations", False))
    options["conformer_policy"] = {title: key for key, title in CONFORMER_POLICIES.items()}.get(values.get("conformer_policy", DEFAULTS["conformer_policy"]), values.get("conformer_policy", DEFAULTS["conformer_policy"]))
    options["terminal_hydrogen_rotations"] = int(values.get("terminal_hydrogen_rotations", 0))
    options["chemical_exploration_fraction"] = float(values.get("chemical_exploration_fraction", 0.))
    options["constrained_internal_samples"] = int(values.get("constrained_internal_samples", 0))
    raw_limit = values.get("fit_evaluation_budget")
    options["fit_evaluation_budget"] = int(raw_limit) if raw_limit is not None and str(raw_limit).strip() else None
    raw_scales = values.get("perturbation_scales")
    if raw_scales:
        options["perturbation_scales"] = json.loads(raw_scales) if isinstance(raw_scales, str) else raw_scales
    options["local_refinement"] = bool(values.get("local_refinement", False))
    raw_depth = values.get("local_max_depth", DEFAULTS["local_max_depth"])
    depth = _numbers(raw_depth, "local_max_depth", "局部最大代数", integer=True)
    if len(depth) != 1 or not 1 <= depth[0] <= 4:
        raise InputError("local_max_depth", "局部最大代数应为 1–4 的整数。")
    options["local_max_depth"] = depth[0]
    try:
        SamplingOptions.from_dict(options)
    except ValueError as error:
        checked = (*EXPERIMENT_KEYS, "conformer_policy", "terminal_hydrogen_rotations", "chemical_exploration_fraction", "constrained_internal_samples")
        field = next((name for name in checked if name in str(error)), "search_strategy")
        if any(word in str(error) for word in ("site_image_policy", "最近像", "位点库")):
            field = "site_catalog"
        raise InputError(field, str(error)) from error
    try:
        from .workflow_controls import from_values
        backend = from_values(values)
        if backend is not None:
            config["backend"] = backend
    except (ValueError, TypeError, KeyError) as error:
        raise InputError("backend_enabled", f"流程设置：{error}") from error
    return config


def _display(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _displayed_settings(values, field_names, site_types, binding_kinds):
    values = {**values, **(values.get("options") or {})}
    values.pop("options", None)
    if "distance_policy" in values or "distance_scales" in values:
        values["distance_policy"] = resolve_distance_policy(values)
    if "search_strategy" in values:
        values["search_strategy"] = resolve_search_strategy(values)
    from .workflow_controls import fields
    if "backend" in values:
        values = {**fields(values["backend"], enabled=values["backend"] is not None), **values}
    elif values.get("backend_json"):
        values = {**fields(json.loads(values["backend_json"]),
                           enabled=values.get("backend_enabled", False)), **values}
    displayed = {}
    for key, value in values.items():
        if key in field_names:
            if key in CHOICE_FIELDS:
                value = CHOICE_FIELDS[key].get(value, value)
            if key == "site_combinations" and not isinstance(value, str):
                value = json.dumps(value)
            displayed[key] = value if isinstance(value, bool) else _display(value)
    displayed["site_types"] = tuple(key for key in site_types if key in values.get("site_types", DEFAULTS["site_types"]))
    displayed["binding_kinds"] = tuple(key for key in binding_kinds if key in values.get("binding_kinds", DEFAULTS["binding_kinds"]))
    return displayed


def _read_result_rows(result: dict) -> list[dict]:
    root = Path(result["output"])
    if (root / "metadata.json").is_file() and (root / "manifest.csv").is_file():
        loaded, rows, _metadata = load_run(root)
        if "backend" in loaded:
            result.setdefault("backend", loaded.pop("backend"))
        result.update(loaded)
        return rows
    path = result.get("csv")
    if not path:
        path = Path(result["output"]) / "manifest.csv"
    path = Path(path)
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    return [{"file": str(path)} for path in result.get("files", [])]


def _structured(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def _compact(value) -> str:
    value = _structured(value)
    if value is None or value == "":
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(value)


def _pose_label(variant):
    if not variant:
        return ""
    from .pose_versions import POSE_LABELS
    return POSE_LABELS.get(str(variant), "未知版本")


def _pose_measure(value):
    """Retain small resolvable CO turns while suppressing floating-point residue."""
    try:
        number = float(value)
    except (ValueError, TypeError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return "0" if abs(number) < 1e-10 else f"{number:.4g}"


def _pose_detail(pose):
    """Show geometric limits and rejected alternatives alongside selectable rows."""
    env = pose.get("environment") or {}
    lines = [
        f"原构型 #{pose.get('source', {}).get('candidate_id', '—')} · 纯 {env.get('metal', '')} · 中性 CO · C 端朝向表面",
        "中点平移 ≤ 0.25 Å · 轴转角 ≤ 15°",
        "保持 C 近邻及周期镜像 · 仅几何比较",
        f"C 近邻 {env.get('coordination', '—')} 个 · 最近 {_pose_measure(env.get('nearest'))} Å",
        f"金属近邻平均配位数 {_pose_measure(env.get('surface_cn'))}",
        f"原始 C→O 与表面外法向的夹角 {_pose_measure(env.get('tilt'))}°",
    ]
    coverage = pose.get("coordination_review")
    variants = pose.get("variants") or {}
    manual = "；仍可手动比较" if not variants or any(v.get("allowed") for v in variants.values()) else ""
    lines.insert(1, f"{_pose_advice(pose)}{manual}。")
    if coverage and not coverage["within_bounds"]:
        lines.append(f"伙伴配位均值 {_pose_measure(coverage.get('mean'))}，标准差 {_pose_measure(coverage.get('std'))}；"
                     f"同类 C 接触参考 {coverage.get('references', '—')} 例。")
    if env.get("support_count") is not None:
        lines.append(f"同配位近邻样本 {env['support_count']}/12 · 满 12 例才考虑修正建议")
    for action, trial in variants.items():
        state = "通过几何检查" if trial.get("allowed") else "未保留"
        votes = f" · 改善 {trial['votes']} 例" if trial.get("votes") is not None else ""
        reason = trial.get("reason", "")
        if reason == "通过建议条件":
            reason = "最终建议" if action == pose.get("suggestion") else "满足邻例条件，但未被最终推荐"
        lines.append(f"{_pose_label(action)} · {state} · {reason} · "
                     f"{_pose_measure(trial.get('shift'))} Å / {_pose_measure(trial.get('angle'))}°{votes}")
    return "\n".join(lines) + "\n"


def _flags(row) -> list:
    flags = _structured(row.get("flags", ""))
    if isinstance(flags, list):
        return flags
    if isinstance(flags, dict):
        return [key for key, value in flags.items() if value]
    return [value.strip() for value in re.split(r"[;；|]+", str(flags or "")) if value.strip()]


def _contacts(row):
    contacts = _structured(row.get("expected_contacts", ""))
    if isinstance(contacts, dict) and "contacts" in contacts:
        contacts = contacts["contacts"]
    return contacts


def _contact_summary(row) -> str:
    contacts = _contacts(row)
    if not contacts:
        return ""
    if isinstance(contacts, list):
        labels = []
        for contact in contacts:
            if not isinstance(contact, dict) or "molecule_index" not in contact or "surface_index" not in contact:
                return f"{len(contacts)} 条 · {_compact(contacts)}"
            try:
                molecule = int(contact["molecule_index"]) + 1
                surface = int(contact["surface_index"]) + 1
                image = contact.get("image", [0, 0, 0])
                label = f"a{molecule}→s{surface}[{','.join(str(item) for item in image)}]"
                if contact.get("target_distance") is not None:
                    label += f" {float(contact['target_distance']):.2f} Å"
                if contact.get("distance_prior"):
                    label += " · " + prior_text(contact["distance_prior"])
                labels.append(label)
            except (TypeError, ValueError):
                return f"{len(contacts)} 条 · {_compact(contacts)}"
        return "; ".join(labels)
    return _compact(contacts)


def _surface_elements(row):
    atoms = _structured(row.get("surface_atoms", ""))
    return "/".join(sorted({str(atom["element"]) for atom in atoms
                            if isinstance(atom, dict) and atom.get("element")})) if isinstance(atoms, list) else ""


def _nearest_summary(row):
    pair = _structured(row.get("nearest_pair", ""))
    if not isinstance(pair, dict):
        return "未记录"
    molecule = pair.get("molecule_poscar_index", f"a{int(pair.get('molecule_index', 0)) + 1}")
    surface = pair.get("surface_poscar_index", f"s{int(pair.get('surface_index', 0)) + 1}")
    return (f"{pair.get('molecule_element', '')}{molecule}···{pair.get('surface_element', '')}{surface}"
            f"；镜像={pair.get('image')}；{float(pair['distance']):.5f} Å"
            f"；{'预期接触' if pair.get('is_expected') else '额外近邻'}")


class AdsorptionApp:
    """持有界面状态；构造函数不进入事件循环，也不启动计算。"""

    page_size = 200

    def __init__(self, root: tk.Tk, generate_callback: Callable, defaults: dict | None = None, *, resolver_callback=None):
        self.root = root
        self.generate_callback = generate_callback
        self.resolver_callback = resolver_callback
        self._identity_revision = 0
        self._identity_after_id = None
        self._identity_worker = None
        self._identity_ready_key = None
        self._generation_identity = None
        self._identity_error = None
        self.task_store = TaskStore()
        history = self.task_store.load()
        desktop = history.get("desktop")
        self._desktop_session = desktop if defaults is None and isinstance(desktop, dict) else {}
        single = self._desktop_session.get("single_task")
        self._single_task = single if valid_task_item(single, "single") else None
        self._form_scrolls = []
        self._input_contexts = {}
        settings = dict(DEFAULTS)
        if defaults is None:
            settings.update(history.get("defaults", {}))
            if not history.get("defaults"):
                settings["adsorbate"] = ""
                if not Path(settings["poscar"]).is_file():
                    settings["poscar"] = ""
        supplied = dict(defaults or {})
        settings.update(supplied)
        settings.update(supplied.get("options") or {})
        prior_settings = supplied or history.get("defaults", {})
        if prior_settings:
            settings["distance_policy"] = resolve_distance_policy(prior_settings)
            settings["search_strategy"] = resolve_search_strategy(prior_settings)
        from .workflow_controls import fields
        backend = settings.get("backend")
        if defaults is None and backend is None and os.environ.get("ADSORPTION_BACKEND_CONFIG"):
            from .backend_config import load_backend_config
            backend = load_backend_config(os.environ["ADSORPTION_BACKEND_CONFIG"]).as_dict()
        if backend is None and settings.get("backend_json"):
            try:
                backend = json.loads(settings["backend_json"])
            except (TypeError, ValueError):
                pass  # Existing validation reports malformed saved JSON.
        workflow_fields = fields(backend, enabled=backend is not None)
        settings = {**workflow_fields, **settings}
        self._configuration_origin = ("恢复上次保存配置" if defaults is None and history.get("defaults")
                                      else "传入/复用配置" if defaults is not None else "当前推荐配置")
        self.effective_settings = tk.StringVar(root, value="")
        self.effective_settings_short = tk.StringVar(root, value="")
        self.summary_text = tk.StringVar(root, value="")
        self._summary_config_key = self._summary_worker = self._summary_cancel = None
        self.values = {}
        for field, value in settings.items():
            if field in {"options", "site_types", "backend"}:
                continue
            if field in CHOICE_FIELDS:
                value = CHOICE_FIELDS[field].get(value, value)
            if field == "site_combinations" and not isinstance(value, str):
                value = json.dumps(value)
            self.values[field] = tk.BooleanVar(root, value=value) if isinstance(value, bool) else tk.StringVar(root, value=_display(value))
        self.site_values = {kind: tk.BooleanVar(root, value=kind in settings["site_types"]) for kind in ("ontop", "bridge", "hollow")}
        self.events = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker = None
        self.running = False
        self._task_kind = "generate"
        self._active_similarity_tol = 0.0
        self._closing = False
        self._destroyed = False
        # Queue windows are owned by the main app.  Keep their handles so a
        # main-window close can ask running queues to stop and wait for their
        # final queue.json/partial results before destroying Tk.
        self._queue_panels = []
        self._queue_close_wait_id = None
        self._native_process = None
        self._native_request = None
        self._native_pending = None
        self._native_log_path = None
        self._native_poll_id = None
        self._native_stopping = False
        self._native_stop_deadline = None
        self._native_kill_sent = False
        self.result = None
        self._run_settings_snapshot = None
        self._result_rows = []
        self._page = 0
        self._checked_files = set()
        self._checked_sources = {}
        self._current_index = None
        self._browser_save_id = None
        self._preview_after_id = None
        self._expanded_preview = False
        self._selection_busy = False
        self._selection_worker = None
        self._run_metadata = {}
        self._surface_key_cache = {}
        self._notes = {}
        self._reference_index = None
        self._selection_undo = []
        self._selection_redo = []
        self._favorite_files = set()
        self._result_visibility_cache = None
        self._updating_note = False
        self._sort_column = None
        self._sort_reverse = False
        self._column_order = None
        self._custom_columns = None
        self._surface_after_id = None
        self._surface_worker = None
        self._surface_watch_worker = None
        self._surface_watch_next = 0.0
        self._surface_preview_revision = 0
        self._surface_validation = {}
        self._molecule_after_id = None
        self._molecule_worker = None
        self._molecule_preview_revision = 0
        self._input_requested_kind = None
        self._input_display_context = None
        self._input_preview_kind = None
        self._reference_camera_sync = False
        self._reference_window = None
        self._reference_previews = []
        self._comparison_inspector = None
        self.note_text = tk.StringVar(root, value="")
        self.atom_text = tk.StringVar(root, value="点击三维结构中的原子查看编号。")
        self.compare_text = tk.StringVar(root, value="可固定一个参考构型，与当前构型比较接触和取向。")
        self.pose_differences = tk.StringVar(root)
        self.side_filter = tk.StringVar(root, value="全部")
        self.result_view = tk.StringVar(root, value="全部结构")
        self.refinement_filter = tk.StringVar(root, value="所有轮次")
        self.backend_status_text = tk.StringVar(root, value="")
        self.element_filter = tk.StringVar(root, value="")
        self.hypothesis_filter = tk.StringVar(root, value="")
        self.flag_filter = tk.StringVar(root, value="全部")
        self.category_filter = tk.StringVar(root, value="全部类别")
        self.export_layout = tk.StringVar(root, value="独立目录 / POSCAR")
        self.selection_text = tk.StringVar(root, value=selection_counts(0, 0))
        self._entries = {}
        self._editable = []
        self._readonly = []
        self._contact_widgets = []
        self._energy_widgets = []
        self.mode_filter = tk.StringVar(root, value="全部")
        self.environment_filter = tk.StringVar(root, value="全部")
        self.result_detail = tk.StringVar(root, value="选中构型后显示预期接触关系、标记和修复来源。")
        self.status = tk.StringVar(root, value="生成前请核对基底、吸附物和起点预算。")
        self.identity_text = tk.StringVar(root, value="分子身份尚未解析；输入变化后自动解析，确认显示的物种后开始生成。")
        self.input_identity = tk.StringVar(root, value="输入名称、SMILES、CAS 或选择分子文件。")
        self.surface_check_text = tk.StringVar(root, value="请选择表面文件，导入后自动检查。")
        self.file_drop_text = tk.StringVar(root, value="正在启用文件拖放…")
        self.full_columns = tk.BooleanVar(root, value=False)
        self.progress_text = tk.StringVar(root, value="尚未开始")
        self.stats_text = {key: tk.StringVar(root, value="0") for key, _ in STAT_LABELS}
        self.result_text = tk.StringVar(root, value="生成后可在这里查看构型及输出文件。")
        self.page_text = tk.StringVar(root, value="第 0 / 0 页")
        self._build()
        self._settings_baseline = self._settings_snapshot()
        self._applying_settings = False
        self._input_sources = {field: self.values[field].get() for field in ("poscar", "adsorbate")}
        for variable in self.values.values():
            variable.trace_add("write", self._settings_changed)
        for variable in (*self.site_values.values(), *self.binding_values.values()):
            variable.trace_add("write", self._settings_changed)
        self.note_text.trace_add("write", self._note_changed)
        self.values["pipeline"].trace_add("write", lambda *_args: self._update_controls())
        self.values["energy_prune"].trace_add("write", lambda *_args: self._update_controls())
        for field in ("search_strategy", "novelty_policy", "local_refinement"):
            self.values[field].trace_add("write", self._search_choice_changed)
        self._update_controls()
        self._refresh_recent()
        self._settings_changed()
        self._poll_id = root.after(100, self._poll)
        root.protocol("WM_DELETE_WINDOW", self.close)
        if self.resolver_callback is not None:
            for field in ("adsorbate", "offline", "seed", "molecular_charge", "molecular_multiplicity"):
                self.values[field].trace_add("write", self._queue_identity_parse)
            self._queue_identity_parse()
        for field in ("poscar", "repeat", "surface_side", "geometry_mode"):
            self.values[field].trace_add("write", self._queue_surface_preview)
        for field in ("repeat", "surface_side", "geometry_mode", "seed", "off_symmetry", "backend_json",
                      *[f"site_{name}" for name in self._site_panel.backends]):
            self.values[field].trace_add("write", self._invalidate_site_configuration)
        for variable in self.site_values.values():
            variable.trace_add("write", self._invalidate_site_configuration)
        for field in ("poscar", "adsorbate"):
            self.values[field].trace_add("write", lambda *_args, changed=field: self._input_source_changed(changed))
        self._install_file_drop()
        self._queue_surface_preview(show=False)
        if self._desktop_session:
            root.after_idle(self._restore_desktop_session)

    def _build(self):
        from .guided_setup import _wrap, build_generation_sidebars
        from .desktop_workbench import WorkspacePanes, apply_theme
        from .site_panel import SitePanel

        self.root.title("AdsorptionEnumerator · 吸附构型工作台")
        width = min(1240, self.root.winfo_screenwidth() - 40)
        height = min(840, self.root.winfo_screenheight() - 78)
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(min(820, width), min(690, height))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.theme = tk.StringVar(self.root, value=getattr(self, "_desktop_session", {}).get("theme", "system"))
        self.palette = apply_theme(self.root, self.theme.get())
        self.workspaces = {}
        outer = ttk.Frame(self.root, padding=(12, 8))
        self.workbench = outer
        outer.grid(sticky="nsew")
        outer.columnconfigure(0, weight=1)
        self._build_toolbar(outer)
        self.notebook = ttk.Notebook(outer)
        self.notebook.grid(row=1, column=0, sticky="nsew", pady=(5, 0))
        outer.rowconfigure(1, weight=1)
        self.site_tab = ttk.Frame(self.notebook, padding=8)
        self.basic_tab = ttk.Frame(self.notebook, padding=8)
        self.enumeration_tab = ttk.Frame(self.notebook, padding=8)
        self.results_tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.site_tab, text="基底与位点")
        self.notebook.add(self.basic_tab, text="吸附物")
        self.notebook.add(self.enumeration_tab, text="生成与筛选")
        self.notebook.add(self.results_tab, text="结果与导出")
        settings_panes = WorkspacePanes(self.enumeration_tab, widths=(195, 195))
        settings_panes.pack(fill="both", expand=True)
        self.workspaces[str(self.enumeration_tab)] = settings_panes
        self.settings_panes = settings_panes
        self.generation_host = ttk.Frame(settings_panes.center)
        self.generation_host.pack(fill="both", expand=True)
        self.enumeration_form, enumeration_canvas = self._scrollable(self.generation_host, compact=True)
        self._form_canvases = {str(self.enumeration_tab): enumeration_canvas}
        self.root.bind("<MouseWheel>", self._scroll_form, add="+")
        self.root.bind("<Button-4>", self._scroll_form, add="+")
        self.root.bind("<Button-5>", self._scroll_form, add="+")
        self._build_basic()
        self._site_panel = SitePanel(self)
        self._build_enumeration()
        build_generation_sidebars(self, settings_panes.left, settings_panes.right)
        self._build_results()
        self._build_run_log(outer)
        self._refresh_theme()
        for widget in self._editable:
            widget.bind("<FocusIn>", lambda event: self.root.after_idle(self._reveal_widget, event.widget), add="+")
        footer = ttk.Frame(outer, padding=(0, 5, 0, 0))
        footer.grid(row=4, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        self.progress_bar = ttk.Progressbar(footer, mode="determinate", maximum=100)
        self.progress_bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        status_label = ttk.Label(footer, textvariable=self.status, wraplength=600)
        status_label.grid(row=1, column=0, sticky="ew", padx=(0, 12))
        _wrap(status_label, minimum=160)
        actions = ttk.Frame(footer)
        actions.grid(row=1, column=1, sticky="e")
        self.start_button = ttk.Button(actions, text="生成吸附候选", command=self.start, style="Primary.TButton")
        self.start_button.pack(side="left", padx=(0, 8))
        self.cancel_button = ttk.Button(actions, text="停止并保留已有结果", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left")
        ttk.Checkbutton(actions, text="任务日志", variable=self.show_log,
                        command=self._toggle_result_log).pack(side="right", padx=(10, 0))
        self.back_to_setup_button = ttk.Button(actions, text="返回生成设置", command=self._open_generation_settings)
        self.next_substrate_button = ttk.Button(actions, text="吸附物 →", style="Primary.TButton",
                                                command=self._site_panel.continue_to_molecule)
        self._site_panel.refresh_actions()
        self.next_molecule_button = ttk.Button(actions, style="Primary.TButton", command=self._advance_molecule)
        self._update_molecule_action()
        self.notebook.bind("<<NotebookTabChanged>>", self._workflow_page_changed, add="+")
        self._workflow_page_changed()

    def _workflow_page_changed(self, _event=None):
        if not hasattr(self, "back_to_setup_button"):
            return
        selected = self.notebook.select()
        editor = getattr(self, "_molecule_editor", None)
        if editor is not None:
            editor.set_workspace_visible(selected == str(self.basic_tab) and not self.molecule_view_visible)
        if (selected == str(self.enumeration_tab) and getattr(self, "_site_panel", None) is not None
                and self._can_accept_drop()):
            self._apply_pending_site_scope()
        elif selected == str(getattr(self, "results_tab", None)):
            self._update_result_settings_notice(self._settings_snapshot())
        backend_running = getattr(self, "_selection_busy", False) and getattr(self, "_selection_operation", None) == "backend"
        if self.running or backend_running or getattr(self, "_queue_running", False):
            target = self.cancel_button
        elif hasattr(self, "site_tab") and selected == str(self.site_tab):
            target = self.next_substrate_button
        elif hasattr(self, "_queue_host") and self._queue_host.winfo_manager() and selected == str(self.enumeration_tab):
            target = None
        elif selected == str(self.basic_tab):
            target = self.next_molecule_button
        elif selected == str(self.enumeration_tab):
            target = self.start_button
        else:
            target = self.back_to_setup_button
        previous = getattr(self, "_active_workflow_action", None)
        if previous is target:
            return
        if previous is None:
            for widget in (self.start_button, self.cancel_button, self.back_to_setup_button,
                           self.next_substrate_button, self.next_molecule_button):
                widget.pack_forget()
        else:
            previous.pack_forget()
        if target is not None:
            target.pack(side="left")
        self._active_workflow_action = target

    def _molecule_action(self):
        editor = self._molecule_editor
        if editor.saving:
            return "正在生成三维…", None
        if editor.has_draft and not self.molecule_view_visible:
            if editor.busy:
                return "正在处理绘图…", None
            if editor.checked_revision == editor.revision:
                return "生成三维并使用", editor.accept
            return "核对化学身份", editor.check
        if not self.values["adsorbate"].get().strip():
            return "输入吸附物", self._focus_molecule_input
        if self._molecule_issue():
            return "修正吸附物", self._focus_molecule_input
        return "生成设置 →", self._open_generation_settings

    def _update_molecule_action(self):
        if hasattr(self, "next_molecule_button"):
            text, action = self._molecule_action()
            button = self.next_molecule_button
            state = "normal" if action else "disabled"
            if button.cget("text") != text or str(button.cget("state")) != state:
                button.configure(text=text, state=state)

    def _advance_molecule(self):
        _text, action = self._molecule_action()
        if action is not None:
            action()

    def _focus_molecule_input(self):
        panes = self.workspaces[str(self.basic_tab)]
        if str(panes.right) not in panes.panes():
            panes.toggle(panes.right)
        self.root.after_idle(self._entries["adsorbate"].focus_set)

    def _open_generation_settings(self):
        self.notebook.select(self.enumeration_tab)

    def _show_generation_molecule(self):
        self.notebook.select(self.basic_tab)
        if self._molecule_issue():
            self._focus_molecule_input()
        elif self._molecule_editor.has_draft:
            self.show_drawing()

    def _build_toolbar(self, parent):
        from .desktop_workbench import button_row_layout, hint

        bar = ttk.Frame(parent, padding=(0, 1, 0, 3))
        bar.grid(row=0, column=0, sticky="ew")
        commands = ttk.Frame(bar)
        self.toolbar_buttons = {}
        aqua = self.root.tk.call("tk", "windowingsystem") == "aqua"
        modifier = "Command" if aqua else "Control"
        key_name = "⌘" if aqua else "Ctrl+"
        actions = (("new", "新建", "N", self.new_task), ("open", "打开结果", "O", self.open_existing),
                   ("save", "保存设置", "S", self.save_settings), ("undo", "撤销", "Z", self._undo_workspace),
                   ("redo", "重做", "Shift+Z", lambda: self._undo_workspace(redo=True)),
                   ("queue", "任务队列", "", self.open_queue),
                   ("maximize", "最大化视图", "", self._toggle_workspace_panes))
        for icon, label, key, command in actions:
            button = ttk.Button(commands, text=label, style="Tool.TButton", command=command, compound="left")
            self.toolbar_buttons[icon] = button
            hint(button, f"{label}  {key_name + key}" if key else label)
            if key:
                sequence = "Shift-z" if key == "Shift+Z" else key.lower()

                def shortcut(event, callback=command, editing=icon in {"undo", "redo"}):
                    if editing and event.widget.winfo_class() in {"Text", "Entry", "TEntry", "TCombobox", "TSpinbox"}:
                        return None
                    callback()
                    return "break"

                self.root.bind(f"<{modifier}-{sequence}>", shortcut, add="+")
        more = ttk.Menubutton(bar, text="工作台", width=0)
        more.pack(side="right", anchor="n")
        commands.pack(side="left", fill="x", expand=True)
        arrange = button_row_layout(commands, self.toolbar_buttons.values(), gap=4)
        commands.bind("<Configure>", lambda event: arrange(event.width))
        menu = tk.Menu(more, tearoff=False)
        more.configure(menu=menu)
        for label, command in (("载入示例", self.run_example), ("加载设置…", self.load_settings),
                               ("沿用基底换分子", lambda: self.reuse_task("molecule")),
                               ("沿用分子换基底", lambda: self.reuse_task("surface")),
                               ("使用当前推荐设置", self.use_recommended_settings),
                               ("切换左侧面板", lambda: self._toggle_workspace_panes("left")),
                               ("切换右侧面板", lambda: self._toggle_workspace_panes("right"))):
            menu.add_command(label=label, command=command)
        theme_menu = tk.Menu(menu, tearoff=False)
        for value, label in (("system", "跟随系统"), ("light", "浅色"), ("dark", "深色")):
            theme_menu.add_radiobutton(label=label, value=value, variable=self.theme, command=self._refresh_theme)
        menu.add_cascade(label="外观", menu=theme_menu)
        self.preparation_task_menu = menu
        self._editable.extend(self.toolbar_buttons[name] for name in ("new", "save", "queue"))
        self.root.bind("<FocusIn>", self._follow_system_theme, add="+")

    def _desktop_snapshot(self):
        tabs = (self.site_tab, self.basic_tab, self.enumeration_tab, self.results_tab)
        editor = self._molecule_editor
        panel = self._site_panel
        panels = []
        for tab in tabs:
            panes = self.workspaces[str(tab)]
            visible = self._result_panes_for_restore() if tab is self.results_tab else panes.panes()
            panels.append({"widths": panes.widths, "left": str(panes.left) in visible,
                           "right": str(panes.right) in visible})
        queue_panel = getattr(self, "_queue_panel", None)
        has_queue = queue_panel is not None and not queue_panel._closed
        queue_inputs = queue_panel._source() if has_queue else None
        queue_selection = queue_panel.tree.selection() if has_queue else ()
        queue_result = (queue_panel.result or {}) if has_queue else {}
        return {"theme": self.theme.get(), "workspace": self.notebook.index(self.notebook.select()),
                "result": self.result.get("output") if self.result else None,
                "panels": panels,
                "settings_scroll": self._form_canvases[str(self.enumeration_tab)].yview()[0],
                "drawing": editor.drawing,
                "drawing_applied": not editor.has_draft,
                "molecule_3d": self.molecule_view_visible,
                "queue_inputs": queue_inputs,
                "queue_record": queue_result.get("queue_record"),
                "queue_selection": queue_selection[0] if queue_selection else None,
                "queue_visible": bool(queue_inputs and self._queue_host.winfo_manager()),
                "single_task": self._single_task,
                "surface_camera": self.input_preview.get_state(), "molecule_camera": self.molecule_preview.get_state(),
                "site_filter": panel.filter.get(), "site_view": panel.view_mode.get(),
                **panel.desktop_draft(getattr(self, "_site_catalog_to_restore", None))}

    def _restore_desktop_session(self):
        if self._closing:
            return
        saved = self._desktop_session
        tabs = (self.site_tab, self.basic_tab, self.enumeration_tab, self.results_tab)
        page = saved.get("workspace", 0)
        if type(page) is int and 0 <= page < len(tabs):
            self.notebook.select(tabs[page])
        for tab, config in zip(tabs, saved.get("panels") or ()):
            panes = self.workspaces[str(tab)]
            widths = config.get("widths")
            if isinstance(widths, list) and len(widths) == 2 and all(type(value) is int and value >= 0 for value in widths):
                panes.widths[:] = widths
            for side in ("left", "right"):
                if config.get(side) is False:
                    panes.toggle(getattr(panes, side))
        position = saved.get("settings_scroll", 0)
        if type(position) in {int, float} and 0 <= position <= 1:
            self._form_canvases[str(self.enumeration_tab)].yview_moveto(position)
        panel = self._site_panel
        panel.filter.set(saved.get("site_filter", "全部"))
        panel.view_mode.set(saved.get("site_view", "完整位点"))
        if saved.get("site_source") == self.values["poscar"].get():
            catalog = saved.get("site_view_catalog") or self.values["site_catalog"].get()
            if isinstance(catalog, str) and catalog:
                self._site_catalog_to_restore = (self._surface_input_key(), catalog, saved)
        editor = self._molecule_editor
        drawing = saved.get("drawing")
        if isinstance(drawing, dict) and not editor.busy:
            try:
                editor.restore(drawing, applied=saved.get("drawing_applied") is True)
            except (KeyError, TypeError, ValueError, IndexError, tk.TclError):
                editor.clear()
        if isinstance(saved.get("surface_camera"), dict):
            panel.restore_camera_state(saved["surface_camera"])
        if isinstance(saved.get("molecule_camera"), dict):
            self.molecule_preview.restore_state(saved["molecule_camera"])
        if saved.get("molecule_3d"):
            self.preview_molecule_input()
        inputs = saved.get("queue_inputs")
        if isinstance(inputs, list) and len(inputs) == 2 and all(isinstance(value, str) for value in inputs):
            panel = self.open_queue()
            for widget, value in zip((panel.molecules, panel.surfaces), inputs):
                widget.delete("1.0", "end")
                widget.insert("1.0", value)
            panel.prepare()
            record = saved.get("queue_record")
            if isinstance(record, str) and record:
                panel.restore_record(record)
            panel.restore_selection(saved.get("queue_selection"))
            if not saved.get("queue_visible"):
                self._show_generation_settings()
            if type(page) is int and 0 <= page < len(tabs):
                self.notebook.select(tabs[page])
        output = saved.get("result")
        if isinstance(output, str) and Path(output).is_dir():
            self._run_selection_task("restore", lambda: load_run(output))

    def _refresh_theme(self):
        from .desktop_workbench import apply_theme, toolbar_icons

        self.palette = apply_theme(self.root, self.theme.get())
        self.toolbar_images = toolbar_icons(self.root, self.palette["ink"])
        for name, button in self.toolbar_buttons.items():
            button.configure(image=self.toolbar_images.get(name, ""))
        self.root.option_add("*Text.background", self.palette["panel"])
        self.root.option_add("*Text.foreground", self.palette["ink"])
        for name in ("log_text", "detail_text", "generation_review_text"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.configure(background=self.palette["panel"], foreground=self.palette["ink"],
                                 insertbackground=self.palette["ink"])
        editor = getattr(self, "_molecule_editor", None)
        if editor is not None:
            editor.recolor(self.palette)
        for canvas in self._form_scrolls:
            canvas.configure(background=self.palette["background"])

    def _follow_system_theme(self, event):
        if event.widget is self.root and self.theme.get() == "system":
            from .desktop_workbench import system_dark
            if self.palette["dark"] != system_dark():
                self._refresh_theme()

    def _toggle_workspace_panes(self, side=None):
        page = self.notebook.select()
        panes = self.workspaces.get(page)
        if page == str(self.results_tab):
            if side is None or self._expanded_preview:
                self.toggle_preview_size()
            if side is None:
                return
            if side == "right" and self._reference_window is not None:
                self._comparison_inspector = "pinned" if str(panes.right) not in panes.panes() else None
            panes.toggle(getattr(panes, side))
            self._layout_result_comparison()
        elif panes is not None:
            panes.toggle(getattr(panes, side) if side else None)

    def _undo_workspace(self, *, redo=False):
        page = self.notebook.select()
        if page == str(self.basic_tab) and not self.molecule_view_visible:
            self._molecule_editor.redo() if redo else self._molecule_editor.undo()
        elif page == str(self.site_tab):
            self._site_panel.selection_history(redo=redo)
        elif page == str(self.results_tab):
            self.undo_selection(redo=redo)
        else:
            self.undo_input_pick(redo=redo)

    def _scrollable(self, parent, *, compact=False):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        background = ttk.Style(parent).lookup("TFrame", "background") or self.root.cget("background")
        canvas = tk.Canvas(parent, highlightthickness=0, background=background)
        self._form_scrolls.append(canvas)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        def scroll_changed(first, last):
            scrollbar.set(first, last)
            if float(first) == 0 and float(last) == 1:
                scrollbar.grid_remove()
            else:
                scrollbar.grid()

        canvas.configure(yscrollcommand=scroll_changed if compact else scrollbar.set)
        content = ttk.Frame(canvas, padding=0 if compact else (0, 0, 12, 0))
        window = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        return content, canvas

    def _scroll_form(self, event):
        widget = getattr(event, "widget", None)
        canvas = None
        while widget is not None:
            if widget in self._form_scrolls:
                canvas = widget
                break
            widget = getattr(widget, "master", None)
        if canvas is None or canvas.yview() == (0.0, 1.0):
            return
        if getattr(event, "num", None) == 4:
            steps = -1
        elif getattr(event, "num", None) == 5:
            steps = 1
        else:
            delta = getattr(event, "delta", 0)
            if not delta:
                return
            steps = -int(delta / 120) if abs(delta) >= 120 else (-1 if delta > 0 else 1)
        canvas.yview_scroll(steps, "units")
        return "break"

    def _reveal_setting(self, widget):
        parent = getattr(widget, "master", None)
        while parent is not None:
            reveal = getattr(parent, "reveal", None)
            if reveal is not None:
                reveal(True)
            parent = getattr(parent, "master", None)

    def _reveal_widget(self, widget):
        canvas = self._form_canvases.get(self.notebook.select())
        if canvas is None or not widget.winfo_ismapped():
            return
        top = widget.winfo_rooty() - canvas.winfo_rooty()
        bottom = top + widget.winfo_height()
        adjustment = min(0, top - 8) if top < 8 else max(0, bottom - canvas.winfo_height() + 8)
        region = canvas.cget("scrollregion").split()
        if adjustment and len(region) == 4 and float(region[3]) > 0:
            canvas.yview_moveto((canvas.canvasy(0) + adjustment) / float(region[3]))

    def _entry(self, parent, row, field, label, hint="", *, button=None, width=30):
        from .guided_setup import _wrap

        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=5)
        box = ttk.Frame(parent)
        box.grid(row=row, column=1, sticky="ew", pady=5)
        box.columnconfigure(0, weight=1)
        entry = ttk.Entry(box, textvariable=self.values[field], width=width)
        entry.grid(row=0, column=0, sticky="ew")
        self._entries[field] = entry
        self._editable.append(entry)
        if button:
            browse = ttk.Button(box, text=button[0], command=button[1])
            browse.grid(row=0, column=1, padx=(8, 0))
            self._editable.append(browse)
        if hint:
            hint_label = ttk.Label(parent, text=hint, wraplength=720)
            hint_label.grid(row=row + 1, column=1, sticky="ew", pady=(0, 5))
            _wrap(hint_label, minimum=160)
        return entry

    def _choice(self, parent, row, field, label, choices):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=5)
        widget = ttk.Combobox(parent, textvariable=self.values[field], values=tuple(choices.values()), state="readonly")
        widget.grid(row=row, column=1, sticky="ew", pady=5)
        self._entries[field] = widget
        self._editable.append(widget)
        self._readonly.append(widget)
        return widget

    def _build_basic(self):
        from .guided_setup import build_preparation
        build_preparation(self)

    def _build_enumeration(self):
        from .desktop_workbench import disclosure, hint
        from .guided_setup import _wrap, arrange_generation_form
        from .workflow_controls import build

        frame = self.enumeration_form
        frame.columnconfigure(0, weight=1)
        frame.configure(padding=(4, 0, 6, 0))
        common = ttk.LabelFrame(frame, text="常用设置", padding=(12, 8))
        common.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        common.columnconfigure(1, weight=1)
        self.search_scope = tk.StringVar(self.root)
        self.binding_summary = tk.StringVar(self.root)
        ttk.Label(common, text="搜索范围").grid(row=1, column=0, sticky="w")
        ttk.Button(common, textvariable=self.search_scope, command=self.analyze_substrate_sites).grid(
            row=1, column=1, sticky="ew", pady=3)
        ttk.Label(common, text="结合方式").grid(row=2, column=0, sticky="w")
        binding = ttk.Menubutton(common, textvariable=self.binding_summary)
        binding.grid(row=2, column=1, sticky="ew", pady=3)
        binding_menu = tk.Menu(binding, tearoff=False)
        binding.configure(menu=binding_menu)
        self._entries["binding_kinds"] = binding
        self._editable.append(binding)
        selected = self.values["binding_kinds"].get().split(",")
        self.binding_values = {}
        for key, label in BINDING_LABELS.items():
            variable = tk.BooleanVar(self.root, value=key in selected)
            self.binding_values[key] = variable
            binding_menu.add_checkbutton(label=label, variable=variable)
        self._entry(common, 3, "max_denticity", "最大结合齿数", width=8)
        self._choice(common, 4, "conformer_policy", "构象策略", CONFORMER_POLICIES)
        self._entry(common, 5, "max_candidates", "总起点预算", width=12)
        self._entry(common, 9, "output", "结果目录", button=("更改…", self._browse_output), width=12)
        frame = ttk.LabelFrame(frame, text="更多设置", padding=(6, 2))
        frame.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        frame.columnconfigure(0, weight=1)
        self.workflow_controls = build(self, common, frame)

        contact = disclosure(frame, "位点与接触距离", row=2, column=0, sticky="ew", pady=3)
        self._contact_widgets.append(self._entry(contact, 0, "distance_scales", "接触距离比例", width=12))
        hint(self._entries["distance_scales"], "相对元素对接触先验，例如 0.85,1.0,1.15。")
        self._choice(contact, 1, "distance_policy", "初始距离策略", DISTANCE_POLICIES)
        self._entry(contact, 2, "off_symmetry", "偏心采样数", width=10)
        self._entry(contact, 3, "budget_per_stratum", "每分层起点上限", width=10)
        self._choice(contact, 4, "direction_budget_policy", "方向预算", DIRECTION_BUDGET_POLICIES)
        self._entry(contact, 5, "site_catalog", "实际使用的位点库", width=12)
        contact_types = ttk.Frame(contact)
        contact_types.grid(row=6, column=0, columnspan=2, sticky="w")
        for kind, label in (("ontop", "顶位"), ("bridge", "桥位"), ("hollow", "空穴位")):
            button = ttk.Checkbutton(contact_types, text=label, variable=self.site_values[kind])
            button.pack(side="left", padx=(0, 6))
            self._editable.append(button)

        conformers = disclosure(frame, "分子构象与角度", row=3, column=0, sticky="ew", pady=3)
        self._entry(conformers, 0, "conformers", "构象上限", width=10)
        self._entry(conformers, 1, "conformer_rmsd", "构象 RMSD / Å", width=10)
        self.angle_notice = _wrap(ttk.Label(conformers, text=ADAPTIVE_ANGLE_NOTICE, wraplength=250))
        self.angle_notice.grid(row=2, column=0, columnspan=2, sticky="ew", pady=4)
        for row, key, name in ((3, "azimuths", "方位角 / °"), (4, "tilts", "倾斜角 / °"),
                               (5, "rolls", "自转角 / °"), (6, "free_orientations", "自由取向数"),
                               (7, "terminal_hydrogen_rotations", "末端氢朝向份数"),
                               (8, "anchors", "允许锚点"), (9, "required_anchor_indices", "必须同时结合")):
            self._entry(conformers, row, key, name, width=12)
        energy = ttk.Checkbutton(conformers, text="按孤立分子能量窗筛选", variable=self.values["energy_prune"])
        energy.grid(row=10, column=0, columnspan=2, sticky="w", pady=5)
        self._editable.append(energy)
        self._energy_widgets.append(self._entry(conformers, 11, "energy_window", "分子能量窗 / kcal/mol", width=10))

        pruning = disclosure(frame, "碰撞与对称去重", row=4, column=0, sticky="ew", pady=3)
        self._entry(pruning, 0, "collision_scale", "碰撞半径系数", width=10)
        self._entry(pruning, 1, "dedup_tol", "严格等价精度 / Å", width=10)
        self._entry(pruning, 2, "similarity_tol", "近似分组容差 / Å", width=10)

        expert = disclosure(frame, "专家设置", row=5, column=0, sticky="ew", pady=3)
        expert.columnconfigure(0, weight=1)
        fit = disclosure(expert, "内部拟合与资源预算", row=0, column=0, sticky="ew", pady=3)
        for row, key, label in ((0, "constrained_internal_samples", "固定锚点构象数"),
                                (1, "torsion_max_evaluations", "单次拟合评价上限"),
                                (2, "fit_evaluation_budget", "拟合总评价上限"),
                                (3, "seed", "随机种子")):
            self._entry(fit, row, key, label, width=10)
        for row, field, label in ((4, "joint_torsions", "联合拟合多齿接触与非环扭转"),
                                  (5, "experimental_multidentate", "启用实验三齿映射")):
            button = ttk.Checkbutton(fit, text=label, variable=self.values[field])
            button.grid(row=row, column=0, columnspan=2, sticky="w", pady=3)
            self._entries[field] = button
            self._editable.append(button)
            self._contact_widgets.append(button)
        self.experimental_form = disclosure(expert, "实验搜索策略", row=1, column=0, sticky="ew", pady=3)
        self.show_experimental = tk.BooleanVar(self.root, value=False)
        experiment = self.experimental_form
        self._choice(experiment, 0, "search_strategy", "采样策略", SEARCH_STRATEGIES)
        self._entry(experiment, 1, "chemical_exploration_fraction", "弱接触探索份额", width=10)
        self._experiment_widgets = {
            "novelty_policy": self._choice(experiment, 2, "novelty_policy", "新颖性反馈", NOVELTY_POLICIES),
            "novelty_archive": self._choice(experiment, 3, "novelty_archive", "新颖性档案", NOVELTY_ARCHIVES),
            "local_search_policy": self._choice(experiment, 5, "local_search_policy", "局部搜索尺度", LOCAL_SEARCH_POLICIES),
            "local_max_depth": self._entry(experiment, 6, "local_max_depth", "局部最大代数", width=10),
        }
        local = ttk.Checkbutton(experiment, text="启用局部采样（共用起点预算）", variable=self.values["local_refinement"])
        local.grid(row=4, column=0, columnspan=2, sticky="w", pady=3)
        self._editable.append(local)
        self._experiment_widgets["local_refinement"] = local
        from .guided_setup import build_advanced_inputs
        build_advanced_inputs(self, expert, start_row=2)
        arrange_generation_form(common, frame)

    def _update_controls(self):
        periodic = self.values["pipeline"].get() in {"periodic_contact_v3", PIPELINES["periodic_contact_v3"]}
        for widget in self._editable:
            state = "readonly" if widget in self._readonly else "normal"
            if self.running or getattr(self, "_queue_running", False) or self._closing or (not self.values["energy_prune"].get() and widget in self._energy_widgets):
                state = "disabled"
            widget.configure(state=state)
        if hasattr(self, "_experiment_widgets"):
            adaptive = self.values["search_strategy"].get() in {"adaptive", SEARCH_STRATEGIES["adaptive"]}
            if adaptive:
                self.angle_notice.grid()
            else:
                self.angle_notice.grid_remove()
            structural = self.values["novelty_policy"].get() in {"structural", NOVELTY_POLICIES["structural"]}
            local = self.values["local_refinement"].get()
            for field, widget in self._experiment_widgets.items():
                allowed = periodic and adaptive and not self.running and not self._closing
                if field != "novelty_policy":
                    allowed = allowed and structural
                if field in {"local_search_policy", "local_max_depth"}:
                    allowed = allowed and local
                widget.configure(state=("readonly" if widget in self._readonly else "normal") if allowed else "disabled")
        if "research_goal" in self.values:
            from .workflow_controls import update_goal_controls
            update_goal_controls(self)

    def _toggle_experimental(self):
        if self.show_experimental.get():
            self._reveal_setting(self._entries["search_strategy"])
        self.experimental_form.reveal(self.show_experimental.get())

    def _search_choice_changed(self, *_args):
        if self._applying_settings:
            return
        reset = {}
        if self.values["search_strategy"].get() not in {"adaptive", SEARCH_STRATEGIES["adaptive"]}:
            reset = {key: DEFAULTS[key] for key in EXPERIMENT_KEYS}
        elif self.values["novelty_policy"].get() not in {"structural", NOVELTY_POLICIES["structural"]}:
            reset = {"novelty_archive": "bounded", "local_refinement": False, "local_search_policy": "fixed"}
        elif not self.values["local_refinement"].get():
            reset = {"local_search_policy": "fixed"}
        for field, value in reset.items():
            displayed = CHOICE_FIELDS[field].get(value, value) if field in CHOICE_FIELDS else value
            if self.values[field].get() != displayed:
                self.values[field].set(displayed)
        self._update_controls()

    def _build_results(self):
        from .desktop_workbench import WorkspacePanes
        from .guided_setup import _wrap

        frame = self.results_tab
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=0)
        frame.rowconfigure(4, weight=3)
        frame.rowconfigure(6, weight=0)
        progress = ttk.Frame(frame)
        progress.grid(row=0, column=0, sticky="ew")
        progress.columnconfigure(0, weight=1)
        ttk.Label(progress, textvariable=self.progress_text).grid(row=0, column=0, sticky="w")
        self.result_settings_button = ttk.Button(progress, text="结果对应旧配置 · 查看差异", command=self.show_setting_changes)
        self.result_settings_button.grid(row=0, column=1, sticky="e", padx=(6, 0))
        self.result_settings_button.grid_remove()
        stats = ttk.Frame(frame)
        stats.grid(row=2, column=0, sticky="ew", pady=(0, 5))
        self.stats_detail = ttk.Frame(stats)
        self.stats_detail.grid(row=1, column=0, columnspan=6, sticky="ew")
        self.stats_detail.grid_remove()
        for index, (key, label) in enumerate(STAT_LABELS):
            parent = stats if index < 2 else self.stats_detail
            column, row = index % 6, index // 6
            parent.columnconfigure(column, weight=1)
            box = ttk.Frame(parent, padding=(4, 0))
            box.grid(row=row, column=column, sticky="ew", pady=(0, 4))
            ttk.Label(box, text=f"{label}：").pack(side="left")
            ttk.Label(box, textvariable=self.stats_text[key], font=("TkDefaultFont", 11, "bold")).pack(side="left")
        self.show_stats = tk.BooleanVar(self.root, value=False)
        ttk.Checkbutton(stats, text="展开统计（带标记已包含在保留数内）", variable=self.show_stats,
                        command=self._toggle_result_stats).grid(row=0, column=2, columnspan=4, sticky="e")
        result_header = ttk.Frame(frame)
        result_header.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        result_header.columnconfigure(0, weight=1)
        # Output paths can be arbitrarily long. Keep them selectable and
        # horizontally scrollable instead of consuming more browser rows.
        result_label = ttk.Entry(result_header, textvariable=self.result_text, state="readonly")
        result_label.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        self.curate_button = ttk.Button(result_header, text="相似性代表副本…", command=self.start_curation)
        self.pose_button = ttk.Button(result_header, text="CO 位姿对照…", command=self.compare_pose, state="disabled")
        self.pose_button.grid(row=0, column=1, sticky="e")
        self.pose_button.grid_remove()
        self.reopen_button = ttk.Button(result_header, text="打开已有结果…", command=self.open_existing)
        self.reopen_button.grid(row=0, column=2, sticky="e", padx=(8, 0))
        self.recovery_bar = ttk.Frame(result_header)
        self.recovery_bar.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        self.recovery_bar.columnconfigure(0, weight=1)
        self.recovery_text = tk.StringVar(self.root, value="")
        _wrap(ttk.Label(self.recovery_bar, textvariable=self.recovery_text, wraplength=460)).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        self.recovery_button = ttk.Button(self.recovery_bar)
        self.recovery_button.grid(row=0, column=1, sticky="e")
        self.recovery_bar.grid_remove()
        catalog_bar = ttk.Frame(result_header)
        self.catalog_bar = catalog_bar
        catalog_bar.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        ttk.Label(catalog_bar, text="结构视图").pack(side="left")
        self.view_combo = ttk.Combobox(catalog_bar, textvariable=self.result_view, state="readonly",
                                      values=tuple(VIEWS.values()), width=16)
        self.view_combo.pack(side="left", padx=5)
        self.view_combo.bind("<<ComboboxSelected>>", self._filter_changed)
        self.round_combo = ttk.Combobox(catalog_bar, textvariable=self.refinement_filter, state="readonly",
                                       values=("所有轮次",), width=24)
        self.round_combo.pack(side="left", padx=5)
        self.round_combo.bind("<<ComboboxSelected>>", self._refinement_changed)
        self.retry_backend_button = ttk.Button(catalog_bar, text="新一轮后处理", command=self.retry_backend)
        self.retry_backend_button.pack(side="left", padx=5)
        self.reselect_button = ttk.Button(catalog_bar, text="复用分数选样", command=self.reselect_backend)
        self.reselect_button.pack(side="left", padx=5)
        catalog_bar.grid_remove()
        self.browser_area = ttk.Frame(frame)
        self.browser_area.grid(row=4, column=0, sticky="nsew")
        frame.rowconfigure(4, weight=3)
        self.browser_area.columnconfigure(0, weight=1)
        self.browser_area.rowconfigure(0, weight=1)
        self.browser_split = WorkspacePanes(self.browser_area, widths=(310, 195))
        self.browser_split.grid(row=0, column=0, sticky="nsew")
        for sequence in ("<Configure>", "<ButtonRelease-1>"):
            self.browser_split.bind(sequence, self._layout_result_comparison, add="+")
        self.workspaces[str(frame)] = self.browser_split
        table_frame = self.browser_split.left
        table_frame.grid_propagate(False)
        self.table_frame = table_frame
        self.preview_frame = self.browser_split.center
        self.preview_frame.grid_propagate(False)
        self.preview_frame.columnconfigure(0, weight=1)
        self.preview_frame.rowconfigure(1, weight=1)
        preview_title = ttk.Frame(self.preview_frame)
        preview_title.grid(row=0, column=0, sticky="ew", padx=(8, 0))
        preview_title.columnconfigure(0, weight=1)
        self.preview_title = tk.StringVar(self.root, value="三维结构")
        _wrap(ttk.Label(preview_title, textvariable=self.preview_title, justify="left"), minimum=1).grid(
            row=0, column=0, sticky="ew")
        self.compare_button = ttk.Button(preview_title, text="同视角对照", command=self.toggle_reference)
        self.compare_button.grid(row=0, column=1, padx=(6, 0))
        self.expand_button = ttk.Button(preview_title, text="放大查看", command=self.toggle_preview_size)
        self.expand_button.grid(row=0, column=2, padx=(6, 0))
        self.embedded_preview = make_embedded_preview(
            self.preview_frame, on_expand=self.toggle_preview_size,
            on_key=self._browser_key, on_error=self._preview_error,
            on_atom=self._result_atom_picked, on_state=self._preview_state_changed,
            adaptive_controls=True,
        )
        inspector_body, _ = self._scrollable(self.browser_split.right)
        inspector = ttk.Frame(inspector_body, padding=(6, 0, 0, 0))
        inspector.pack(fill="both", expand=True)
        self.result_selection_status = tk.StringVar(self.root, value="选中一项查看属性。")
        _wrap(ttk.Label(inspector, textvariable=self.result_selection_status, wraplength=178, justify="left"), minimum=100).pack(fill="x")
        self.result_favorite = ttk.Button(inspector, text="收藏当前", command=self.toggle_favorite)
        self.result_favorite.pack(fill="x", pady=(7, 3))
        self.favorites_only = tk.BooleanVar(self.root, value=False)
        ttk.Checkbutton(inspector, text="仅看收藏", variable=self.favorites_only,
                        command=self._filter_changed).pack(anchor="w", pady=2)
        self.group_filter = tk.StringVar(self.root, value="")
        self.group_button = ttk.Button(inspector, text="查看同组", command=self.toggle_result_group)
        self.group_button.pack(fill="x", pady=3)
        ttk.Separator(inspector).pack(fill="x", pady=7)
        ttk.Button(inspector, text="固定参考", command=self.pin_reference).pack(fill="x", pady=3)
        ttk.Button(inspector, text="初态 / 终点对照", command=self.compare_parent).pack(fill="x", pady=3)
        ttk.Button(inspector, text="能量分布", command=self.show_energy_distribution).pack(fill="x", pady=3)
        ttk.Button(inspector, text="搜索覆盖", command=self.show_search_coverage).pack(fill="x", pady=3)
        ttk.Label(inspector, text="备注").pack(anchor="w", pady=(9, 1))
        ttk.Entry(inspector, textvariable=self.note_text, width=12).pack(fill="x")
        self.embedded_preview.grid(row=1, column=0, sticky="nsew", padx=(8, 0))
        ttk.Label(self.preview_frame, text="↑↓ 浏览 · 空格勾选").grid(
            row=2, column=0, sticky="ew", padx=(8, 0), pady=(5, 0))
        detail_tabs = ttk.Notebook(self.preview_frame)
        self.preview_detail_tabs = detail_tabs
        detail_tabs.grid(row=3, column=0, sticky="ew", padx=(8, 0), pady=5)
        detail_tabs.grid_remove()
        details = ttk.Frame(detail_tabs, padding=3)
        notes = ttk.Frame(detail_tabs, padding=3)
        comparison = ttk.Frame(detail_tabs, padding=3)
        detail_tabs.add(details, text="接触与原子")
        detail_tabs.add(notes, text="我的备注")
        detail_tabs.add(comparison, text="参考比较")
        details.columnconfigure(1, weight=1)
        ttk.Label(details, textvariable=self.atom_text, wraplength=450).grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(details, text="接触定位").grid(row=1, column=0, sticky="w", pady=3)
        self.contact_combo = ttk.Combobox(details, state="readonly")
        self.contact_combo.grid(row=1, column=1, sticky="ew")
        self.contact_combo.bind("<<ComboboxSelected>>", self._highlight_selected_contact)
        self.atom_combo = ttk.Combobox(details, state="readonly")
        self.atom_combo.grid(row=2, column=1, sticky="ew", pady=3)
        self.atom_combo.bind("<<ComboboxSelected>>", self._highlight_selected_atom)
        ttk.Label(details, text="原子定位").grid(row=2, column=0, sticky="w", pady=3)
        notes.columnconfigure(0, weight=1)
        ttk.Label(notes, text="备注随当前候选保存").grid(row=0, column=0, sticky="w")
        ttk.Entry(notes, textvariable=self.note_text).grid(row=1, column=0, sticky="ew", pady=3)
        comparison.columnconfigure(0, weight=1)
        reference = ttk.Frame(comparison)
        reference.grid(row=0, column=0, sticky="ew")
        ttk.Button(reference, text="固定当前为参考", command=self.pin_reference).pack(side="left")
        ttk.Button(reference, text="清除参考", command=lambda: self.pin_reference(clear=True)).pack(side="left", padx=5)
        ttk.Button(reference, text="同视角对照", command=self.show_reference).pack(side="left")
        ttk.Button(reference, text="以父构型为参考", command=self.pin_parent).pack(side="left", padx=5)
        ttk.Label(comparison, textvariable=self.compare_text, wraplength=450).grid(row=1, column=0, sticky="ew", pady=(3, 0))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(1, weight=1)
        filter_bar = ttk.Frame(table_frame)
        filter_bar.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        filter_bar.columnconfigure(0, weight=1)
        ttk.Label(filter_bar, textvariable=self.selection_text, wraplength=300).grid(row=0, column=0, columnspan=2, sticky="w")
        self.show_filters = tk.BooleanVar(self.root, value=False)
        self.filter_area = ttk.Frame(filter_bar, height=135)
        self.filter_area.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        self.filter_area.grid_propagate(False)
        self.filter_area.grid_remove()
        filters, filter_canvas = self._scrollable(self.filter_area)
        ttk.Checkbutton(filter_bar, text="展开筛选条件", variable=self.show_filters,
                        command=self._toggle_result_filters).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(filter_bar, text="显示完整列", variable=self.full_columns,
                        command=self._table_columns_changed).grid(row=1, column=1, sticky="e")
        filters.columnconfigure(1, weight=1)
        ttk.Label(filters, text="结合方式").grid(row=0, column=0, padx=(0, 7))
        self.mode_combo = ttk.Combobox(filters, textvariable=self.mode_filter, values=("全部",), state="readonly", width=19)
        self.mode_combo.grid(row=0, column=1, sticky="ew")
        ttk.Label(filters, text="局部环境").grid(row=1, column=0, padx=(0, 7))
        self.environment_combo = ttk.Combobox(filters, textvariable=self.environment_filter, values=("全部",), state="readonly", width=19)
        self.environment_combo.grid(row=1, column=1, sticky="ew", pady=(4, 0))
        self.mode_combo.bind("<<ComboboxSelected>>", lambda _event: self._filter_changed())
        self.environment_combo.bind("<<ComboboxSelected>>", lambda _event: self._filter_changed())
        ttk.Label(filters, text="吸附面").grid(row=2, column=0, sticky="w")
        side_combo = ttk.Combobox(filters, textvariable=self.side_filter, values=("全部", "top", "bottom"), state="readonly", width=10)
        side_combo.grid(row=2, column=1, sticky="ew", pady=(4, 0))
        side_combo.bind("<<ComboboxSelected>>", lambda _event: self._filter_changed())
        ttk.Label(filters, text="目标表面元素").grid(row=3, column=0, sticky="w")
        elements = ttk.Entry(filters, textvariable=self.element_filter)
        elements.grid(row=3, column=1, sticky="ew", pady=(4, 0))
        elements.bind("<Return>", lambda _event: self._filter_changed())
        elements.bind("<FocusOut>", lambda _event: self._filter_changed())
        ttk.Label(filters, text="几何标记").grid(row=4, column=0, sticky="w")
        flag_combo = ttk.Combobox(filters, textvariable=self.flag_filter,
                                  values=("全部", "有标记", "无标记", "周期副本短接触", "额外短接触", "经刚体修复"), state="readonly")
        flag_combo.grid(row=4, column=1, sticky="ew", pady=(4, 0))
        flag_combo.bind("<<ComboboxSelected>>", lambda _event: self._filter_changed())
        ttk.Button(filters, text="清除筛选", command=self.clear_filters).grid(row=5, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(filters, text="构型类别").grid(row=6, column=0, sticky="w")
        self.category_combo = ttk.Combobox(filters, textvariable=self.category_filter, values=list(CATEGORIES.values()), state="readonly")
        self.category_combo.grid(row=6, column=1, sticky="ew", pady=(4, 0))
        self.category_combo.bind("<<ComboboxSelected>>", lambda _event: self._filter_changed())
        ttk.Label(filters, text="结合假设").grid(row=7, column=0, sticky="w")
        query = ttk.Entry(filters, textvariable=self.hypothesis_filter)
        query.grid(row=7, column=1, sticky="ew", pady=(4, 0))
        query.bind("<Return>", self._filter_changed)
        query.bind("<FocusOut>", self._filter_changed)
        ttk.Label(filters, text="空格取交集，如 偏心 N1 修复。也可查 #11、桥位5、近C-Cu、自像、实测角 45°（取整）。",
                  wraplength=245).grid(row=8, column=0, columnspan=2, sticky="w")
        def scroll_filters(event):
            steps = -1 if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0 else 1
            filter_canvas.yview_scroll(steps, "units")
            return "break"

        for widget in (filter_canvas, filters, *filters.winfo_children()):
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(sequence, scroll_filters)
        for widget in filters.winfo_children():
            widget.bind("<FocusIn>", lambda event: filter_canvas.yview_moveto(
                max(0, event.widget.winfo_y() - 15) / max(1, filters.winfo_reqheight())), add="+")
        columns = (
            ("file", "构型文件", 230), ("mode", "结合方式", 115),
            ("side", "吸附面", 70), ("anchors", "锚点组", 85), ("contacts", "预期接触关系", 260), ("flags", "标记数", 65),
            ("site", "位点类型", 85), ("site_index", "位点编号", 75), ("anchor", "结合原子", 90),
            ("environment", "局部环境", 170), ("score", "提案拟合残差 / Å", 145), ("repair", "修复来源", 105),
            ("conformer", "构象", 65), ("azimuth", "方位角 / °", 90),
            ("tilt", "提案倾角 / °", 110), ("axis", "实测 1→2 轴角 / °", 145), ("roll", "自转角 / °", 90),
            ("height", "高度 / Å", 85), ("distance", "最近表面距离 / Å", 135),
            ("candidate", "编号", 65), ("surface", "表面元素", 85),
            ("checked", "选", 35), ("pose_variant", "位姿版本", 100),
        )
        self.tree = ttk.Treeview(table_frame, columns=tuple(name for name, _title, _width in columns), show="headings", height=8, selectmode="browse")
        for name, title, width in columns:
            self.tree.heading(name, text=title, command=lambda key=name: self.sort_results(key))
            self.tree.column(name, width=width, minwidth=35 if name == "checked" else 60 if name != "file" else 120, stretch=name == "file", anchor="w" if name in {"file", "site", "anchor", "mode", "side", "anchors", "contacts", "environment", "repair", "surface"} else "e")
        self._set_table_columns()
        self.tree.grid(row=1, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        horizontal_scroll = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        horizontal_scroll.grid(row=2, column=0, sticky="ew")
        self.tree.configure(yscrollcommand=scroll.set, xscrollcommand=horizontal_scroll.set)
        detail_frame = ttk.Frame(table_frame)
        detail_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        detail_frame.columnconfigure(0, weight=1)
        self.detail_text = tk.Text(detail_frame, height=3, wrap="word", state="disabled", font="TkDefaultFont", relief="flat")
        self.detail_text.grid(row=0, column=0, sticky="ew")
        detail_scroll = ttk.Scrollbar(detail_frame, orient="vertical", command=self.detail_text.yview)
        detail_scroll.grid(row=0, column=1, sticky="ns")
        self.detail_text.configure(yscrollcommand=detail_scroll.set)
        self.result_detail.trace_add("write", lambda *_args: self._render_result_detail())
        self._render_result_detail()
        self.tree.bind("<Double-1>", lambda _event: self.toggle_preview_size())
        self.tree.bind("<Return>", lambda _event: self.toggle_preview_size())
        self.tree.bind("<Up>", lambda _event: self._browser_key("Up"))
        self.tree.bind("<Down>", lambda _event: self._browser_key("Down"))
        self.tree.bind("<space>", lambda _event: self._browser_key("space"))
        self.tree.bind("<Escape>", lambda _event: self._browser_key("Escape"))
        self.tree.bind("<Button-1>", self._table_click, add="+")
        self.tree.bind("<<TreeviewSelect>>", self._selection_changed)
        self.tree.bind("<ButtonRelease-1>", self._on_column_release, add="+")
        tools = ttk.Frame(frame)
        tools.grid(row=5, column=0, sticky="ew", pady=8)
        tools.columnconfigure(0, weight=1)
        navigation = ttk.Frame(tools)
        navigation.grid(row=0, column=0, sticky="w")
        # Keep secondary actions in a menu so the result browser retains
        # useful height at the supported minimum window size. The buttons
        # still own their existing enabled state and command callbacks.
        actions = ttk.Frame(tools)
        self.previous_button = ttk.Button(navigation, text="上一页", command=lambda: self._show_page(self._page - 1), state="disabled")
        self.previous_button.pack(side="left")
        ttk.Label(navigation, textvariable=self.page_text).pack(side="left", padx=8)
        self.next_button = ttk.Button(navigation, text="下一页", command=lambda: self._show_page(self._page + 1), state="disabled")
        self.next_button.pack(side="left")
        self.open_output_button = ttk.Button(actions, text="打开输出目录", command=self.open_output, state="disabled")
        self.open_output_button.pack(side="right")
        self.open_manifest_button = ttk.Button(actions, text="打开结果表", command=self.open_manifest, state="disabled")
        self.open_manifest_button.pack(side="right", padx=8)
        self.preview_button = ttk.Button(actions, text="预览构型", command=self.preview_selected, state="disabled")
        self.close_viewer_button = ttk.Button(actions, text="关闭三维窗口", command=self.close_native_preview, state="disabled")
        selection_actions = ttk.Frame(tools)
        selection_actions.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        self.export_selected_button = ttk.Button(selection_actions, text="导出勾选的 POSCAR…", command=self.export_checked,
                                                 state="disabled", style="Primary.TButton")
        self.export_selected_button.pack(side="right")
        ttk.Button(selection_actions, text="导出预览", command=self.preview_export).pack(side="right", padx=5)
        self.retry_excel_button = ttk.Button(selection_actions, text="重试 Excel 导出", command=self.retry_excel, state="disabled")
        ttk.Combobox(selection_actions, textvariable=self.export_layout,
                     values=("集中 .vasp 文件", "独立目录 / POSCAR"), state="readonly", width=20).pack(side="left")
        batch_actions = ttk.Frame(tools)
        self.check_visible_button = ttk.Button(batch_actions, text="勾选当前筛选", command=lambda: self.check_visible(True))
        self.check_visible_button.pack(side="left")
        self.clear_visible_button = ttk.Button(batch_actions, text="清除当前筛选中的勾选", command=lambda: self.check_visible(False))
        self.clear_visible_button.pack(side="left", padx=5)
        undo_selection_button = ttk.Button(batch_actions, text="撤销勾选操作", command=self.undo_selection)
        result_menu_button = ttk.Menubutton(tools, text="批量勾选 / 更多操作")
        result_menu_button.grid(row=0, column=1, sticky="e", padx=8)
        result_menu = tk.Menu(result_menu_button, tearoff=False)
        self.result_actions_menu = result_menu
        menu_actions = (self.check_visible_button, self.clear_visible_button, undo_selection_button,
                        self.open_output_button, self.open_manifest_button, self.retry_excel_button)
        for button in menu_actions:
            result_menu.add_command(label=button.cget("text"), command=button.invoke)
        result_menu.add_command(label="保留勾选，按几何覆盖补选初态…", command=self.supplement_checked)
        result_menu.add_command(label="选择与排列结果列…", command=self.choose_result_columns)
        result_menu.add_command(label="搜索覆盖与未访问区域…", command=self.show_search_coverage)
        result_menu.add_command(label="按相似性另存代表副本…", command=self.start_curation)

        def refresh_result_menu():
            for index, button in enumerate(menu_actions):
                result_menu.entryconfigure(index, label=button.cget("text"), state=button.cget("state"))

        result_menu.configure(postcommand=refresh_result_menu)
        result_menu_button.configure(menu=result_menu)
    def _build_run_log(self, parent):
        self.show_log = tk.BooleanVar(self.root, value=False)
        log_frame = ttk.LabelFrame(parent, text="运行日志", padding=6)
        self.log_frame = log_frame
        log_frame.grid(row=3, column=0, sticky="ew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, height=7, wrap="word", state="disabled", font="TkFixedFont")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        self.log_text.bind("<Map>", self._show_log_tail)
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=log_scroll.set)
        log_frame.grid_remove()

    def _toggle_result_log(self):
        if self.show_log.get():
            compact = self.root.winfo_height() < 800
            if compact:
                self.show_stats.set(False)
                self.stats_detail.grid_remove()
                self.show_filters.set(False)
                self.filter_area.grid_remove()
            self.log_text.configure(height=2 if compact else 7)
            self.log_frame.grid()
        else:
            self.log_frame.grid_remove()

    def _toggle_result_stats(self):
        if self.show_stats.get():
            if self.browser_area.winfo_height() < 330:
                self.show_filters.set(False)
                self.filter_area.grid_remove()
                self.show_log.set(False)
                self.log_frame.grid_remove()
            self.stats_detail.grid()
        else:
            self.stats_detail.grid_remove()

    def _toggle_result_filters(self):
        if self.show_filters.get():
            if self.browser_area.winfo_height() < 330:
                self.show_stats.set(False)
                self.stats_detail.grid_remove()
                self.show_log.set(False)
                self.log_frame.grid_remove()
            # Scroll the auxiliary form rather than squeezing the result
            # table out of view on a short screen.
            self.filter_area.configure(height=max(55, min(135, self.table_frame.winfo_height() - 165)))
            self.filter_area.grid()
        else:
            self.filter_area.grid_remove()

    def _resize_result_browser(self, event):
        if self._expanded_preview or len(self.browser_split.panes()) != 2:
            return
        width = event.width
        if width < 100:
            return
        position = self.browser_split.sashpos(0)
        if not getattr(self, "_browser_sash_initialized", False):
            position = int(width * 0.45)
            self._browser_sash_initialized = True
        # Tk allocates pane requests before weights; the wide result table
        # must not consume nearly all space intended for the 3D preview.
        self.browser_split.sashpos(0, max(min(220, width // 3), min(position, width - min(300, width // 2))))

    def _browse_poscar(self):
        # Native macOS filters treat filename globs as extensions and can
        # disable extensionless POSCAR/CONTCAR files. Leave this dialog
        # unrestricted; the existing structure reader validates the input.
        path = filedialog.askopenfilename(parent=self.root, title="选择表面 POSCAR / CONTCAR / VASP 结构")
        if path:
            self.values["poscar"].set(path)
            if hasattr(self, "site_tab"):
                self.notebook.select(self.site_tab)

    def _browse_molecule(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择分子结构", filetypes=(("分子结构", "*.xyz *.mol *.sdf *.pdb *.cif *.json"), ("所有文件", "*")))
        if path:
            self.values["adsorbate"].set(path)

    def _browse_output(self):
        path = filedialog.askdirectory(parent=self.root, title="选择输出根目录", mustexist=False)
        if path:
            self.values["output"].set(path)

    def _apply_pending_site_scope(self):
        panel = getattr(self, "_site_panel", None)
        if panel is None or not panel.scope_pending:
            return True
        if panel.apply(advance=False):
            return True
        self.status.set(panel.status.get())
        self.search_scope.set(f"待确认 · {len(panel.selected_ids)} 个位点")
        return False

    def collect_config(self) -> dict:
        if not self._apply_pending_site_scope():
            raise InputError("site_catalog", self._site_panel.status.get())
        config = parse_settings(self._settings_snapshot())
        if getattr(self, "_confirmed_molecule_file", None) and self._identity_ready_key == self._identity_key():
            config["confirmed_molecule_file"] = self._confirmed_molecule_file
        check = getattr(self, "_surface_validation", {})
        if check.get("status") == "ready" and check.get("source_file_identity"):
            config["confirmed_surface_file"] = check["source_file_identity"]
        return config

    def _settings_with_site_draft(self, values):
        if self._site_panel.scope_pending:
            return {**values, **self._site_panel.scope_settings(values)}
        return values

    def _settings_for_export(self):
        try:
            return self._settings_with_site_draft(self._settings_snapshot())
        except ValueError as error:
            self.status.set(str(error))
            return None

    def _refresh_recent(self):
        if not hasattr(self, "recent_combo"):
            return
        records = [item for item in self.task_store.load().get("recent_tasks", []) if isinstance(item, dict)]
        self._recent_records = records
        labels = [f"{item.get('name') or Path(item.get('output', '')).name} · {item.get('output', '')}" for item in records]
        self.recent_combo.configure(values=labels)
        self.recent_combo.set("暂无最近任务" if not labels else labels[0])

    def _remember_current_settings(self):
        try:
            self.task_store.save_defaults(self._settings_snapshot())
            if self.result and self.result.get("output"):
                snapshot = self._run_settings_snapshot or self._settings_snapshot()
                self.task_store.remember_run(self.result["output"], snapshot.get("task_name") or None,
                                             snapshot)
            self._refresh_recent()
        except (OSError, ValueError, TypeError) as error:
            self._append_log(f"任务记录未保存：{error}")

    def open_recent(self, _event=None):
        if self.running or self._selection_busy or self._closing:
            return
        index = self.recent_combo.current()
        if not 0 <= index < len(getattr(self, "_recent_records", [])):
            return
        record = self._recent_records[index]
        output = record.get("output")
        if output and Path(output).is_dir():
            self._save_browser_state()
            self._cancel_browser_save()
            self._run_selection_task("open", lambda: load_run(output))
        else:
            self.status.set("最近任务目录不存在；请确认目录仍在原位置，或选择打开已有结果。")

    def copy_cli(self):
        settings = self._settings_for_export()
        if settings is None:
            return
        try:
            command = cli_command(settings, script=Path(__file__).parent.parent / "adsorption-C.py")
        except (OSError, ValueError, TypeError) as error:
            messagebox.showerror("CLI 复制失败", str(error), parent=self.root)
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(command)
        self.status.set("可复现命令已复制到剪贴板。")

    def show_search_coverage(self):
        from .coverage_assessment import coverage_details
        report = coverage_details(self._run_metadata.get("coverage_assessment") or self._run_metadata.get("source_search_coverage"))
        frame = self._result_analysis("搜索覆盖与未访问区域")
        text = tk.Text(frame, wrap="word", padx=8, pady=8, width=30, height=8)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(fill="both", expand=True)
        text.insert("1.0", report)
        text.configure(state="disabled")
        return frame

    def _result_analysis(self, title):
        self.hide_result_analysis()
        if self._reference_window is not None:
            self._close_reference_window()
        self.notebook.select(self.results_tab)
        frame = ttk.Frame(self.preview_frame, padding=6)
        frame.grid(row=1, column=0, sticky="nsew")
        self.embedded_preview.grid_remove()
        self.analysis_frame = frame
        header = ttk.Frame(frame)
        header.pack(fill="x", pady=(0, 7))
        ttk.Label(header, text=title, font=("TkDefaultFont", 11, "bold")).pack(side="left")
        ttk.Button(header, text="返回结构", command=self.hide_result_analysis).pack(side="right")
        return frame

    def hide_result_analysis(self):
        frame = getattr(self, "analysis_frame", None)
        if frame is not None:
            self.analysis_frame = None
            frame.destroy()
            self.embedded_preview.grid()

    def show_energy_distribution(self):
        import numpy as np
        from .result_catalog import energy_series

        active = (self.result or {}).get("active_refinement")
        selected = self.refinement_filter.get()
        series = energy_series(self._result_rows, selected if selected != "所有轮次" else active)
        frame = self._result_analysis("模型能量分布")
        if not series:
            ttk.Label(frame, text="此结果没有可用的模型能量。").pack(anchor="w")
            return frame
        chooser = ttk.Combobox(frame, values=tuple(series), state="readonly", width=20)
        chooser.pack(fill="x", pady=(0, 6))
        ttk.Label(frame, text="每组以自身记录的最低总能为零。单位 eV。").pack(anchor="w", pady=(0, 5))
        table = ttk.Treeview(frame, columns=("range", "count", "distribution"), show="headings", height=10)
        for name, heading, width in (("range", "相对总能区间", 142), ("count", "构型数", 70), ("distribution", "分布", 110)):
            table.heading(name, text=heading)
            table.column(name, width=width, minwidth=45)
        table.pack(fill="both", expand=True)

        def update(_event=None):
            data = np.asarray(series[chooser.get()])
            values = data - min(data)
            table.delete(*table.get_children())
            if np.ptp(values) == 0:
                table.insert("", "end", values=("0", len(values), "▰" * 10))
                return
            counts, edges = np.histogram(values, bins=min(15, max(4, round(len(values) ** .5))))
            for low, high, count in zip(edges, edges[1:], counts):
                table.insert("", "end", values=(f"{low:.4g} – {high:.4g}", int(count), "▰" * round(10 * count / max(counts))))

        chooser.current(0)
        chooser.bind("<<ComboboxSelected>>", update)
        update()
        return frame

    def show_setting_changes(self):
        baseline = self._run_settings_snapshot if self.result else self._settings_baseline
        if baseline is None:
            messagebox.showinfo("设置比较", "此结果缺少生成设置记录。", parent=self.root)
            return
        current = self._settings_for_export()
        if current is None:
            return
        changes = compare_settings(baseline, {key: current.get(key) for key in baseline})
        if not changes:
            messagebox.showinfo("设置比较", "当前设置与上次生成相同。", parent=self.root)
            return
        text = "\n".join(f"{item['field']}：{item['before']} → {item['after']}" for item in changes)
        messagebox.showinfo("设置比较", text, parent=self.root)

    def show_generation_summary(self):
        """Show a quick review immediately and calculate counts off the UI thread."""
        if self.running or self._selection_busy or self._closing:
            return
        self._show_generation_settings()
        self.generation_review.pack(fill="both", expand=True, pady=(8, 0))
        self.generation_review_text.focus_set()
        if not self._apply_pending_site_scope():
            self.summary_text.set(self._site_panel.status.get())
            return
        snapshot = self._settings_snapshot()
        if self._summary_worker is not None and self._summary_worker.is_alive():
            if self._summary_config_key != snapshot:
                _set_text(self.summary_text, "上次预检正在结束。请稍后重新核对当前设置。")
            return
        try:
            config = self.collect_config()
        except InputError as error:
            self.summary_text.set(f"摘要暂不可用：{error}")
            self.return_to_generation_setting(error.field)
            return
        self._summary_config_key = snapshot
        identity = {"formula": getattr(self, "_summary_formula", "")}
        parsed = getattr(self, "_parsed_molecule", None)
        if parsed and self._identity_ready_key == self._identity_key():
            molecule, source = parsed
            molecule = molecule.copy()
            identity = dict(source.get("identity") or {})
            identity["formula"] = molecule.composition.formula.replace(" ", "")
        else:
            molecule, source = None, {}
        self.summary_text.set("正在预检位点与构象…\n" + generation_summary(config, identity=identity))
        events = queue.SimpleQueue()
        cancellation = threading.Event()
        self._summary_cancel = cancellation

        def work():
            try:
                from .surface_input import inspect_surface, read_surface_structure
                from .site_backends import enumerate_joint_sites
                from .backend_config import BackendOptions
                from .conformers import build_conformers
                slab = read_surface_structure(config["poscar"], mode=config["options"]["geometry_mode"])
                inspect_surface(slab, mode=config["options"]["geometry_mode"])
                slab.make_supercell(config["repeat"])
                keywords = dict(side=config["options"]["surface_side"],
                                off_symmetry=config["options"]["off_symmetry"], seed=config["seed"],
                                cancel_event=cancellation)
                backend = BackendOptions.from_dict(config.get("backend"))
                if options_path := config["options"].get("site_catalog"):
                    from .site_catalog import load_catalog
                    sites, _diagnostics = load_catalog(options_path, slab, site_types=config["site_types"],
                        side=keywords["side"], off_symmetry=keywords["off_symmetry"], seed=keywords["seed"])
                else:
                    sites, _diagnostics = enumerate_joint_sites(slab, config["site_types"],
                        backends=backend.site_backends, catkit_python=backend.catkit_python,
                        catkit_path=backend.catkit_path, max_image_extent=backend.max_image_extent, **keywords)
                count = "尚未解析分子"
                options = config["options"]
                if molecule is not None and (options["conformers"] <= 32 or options["conformer_policy"] == "auto_ensemble") and not cancellation.is_set():
                    conformers, _info = build_conformers(
                        molecule, source.get("smiles"), count=options["conformers"], seed=config["seed"],
                        optimize=config["optimize"], rmsd_threshold=options["conformer_rmsd"],
                        energy_window=options["energy_window"],
                        reference_policy=options["conformer_policy"],
                        prune_energy=options["energy_prune"],
                    )
                    count = len(conformers)
                elif molecule is not None:
                    count = "请求超过32，生成时统计"
                events.put(({"sites": len(sites), "conformers": count}, None))
            except Exception as error:
                events.put((None, str(error)))

        self._summary_worker = threading.Thread(target=work, daemon=True, name="adsorption-summary")
        self._summary_worker.start()

        def poll():
            if self._closing or self._destroyed:
                cancellation.set()
                return
            if cancellation.is_set() or cancellation is not self._summary_cancel:
                return
            try:
                counts, error = events.get_nowait()
            except queue.Empty:
                self.root.after(100, poll)
                return
            text = generation_summary(config, identity=identity,
                                      counts=counts or {"sites": "未完成", "conformers": "未完成"})
            if error:
                text += f"\n预检未完成：{error}"
            self.summary_text.set(text)

        self.root.after(100, poll)

    def start_small_trial(self):
        if not self._can_start_generation():
            return
        if hasattr(self, "_surface_validation") and self._surface_generation_state()[0] != "ready":
            self.status.set(self._surface_generation_state()[1])
            self.return_to_generation_setting("poscar")
            self._queue_surface_preview()
            return
        try:
            full_config = self.collect_config()
        except InputError as error:
            self.status.set(str(error))
            self.return_to_generation_setting(error.field)
            return
        if full_config["options"].get("pipeline") != "periodic_contact_v3":
            self.summary_text.set("小规模试跑用于新版周期采样；请先切换生成算法。")
            return
        full_settings = self._settings_snapshot()
        trial = small_trial_config(full_config)
        actual_settings = {**full_settings, **trial["options"]}
        actual_settings["task_name"] = (str(full_settings.get("task_name") or "任务") + " · 小规模试跑")
        self.summary_text.set(generation_summary(trial) + "\n这是小规模试跑；完整设置保留。若分层数超过100，请先缩小表面选区。")
        self._begin_task(trial, submitted_settings=actual_settings, trial_full_settings=full_settings)

    def restore_full_settings(self):
        if self.running or self._selection_busy or self._closing:
            return
        full = getattr(self, "_trial_full_settings", None)
        if not full:
            self.status.set("当前没有可恢复的试跑前完整设置。")
            return
        self._apply_settings(full)
        self._show_generation_settings()
        self.status.set("已恢复试跑前的完整设置。试跑结果可在「结果与导出」中查看。")

    def _show_recovery_actions(self, stats, message="", *, field=None, action=None):
        if stats.get("status") == "no_valid_candidates":
            field, explanation = zero_result_recovery(stats, message)
            assessment = (getattr(self, "result", None) or {}).get("coverage_assessment") or {}
            guidance = assessment.get("site_constraints", {}).get("guidance")
            if guidance:
                field, explanation = "site_catalog", guidance
        elif message:
            explanation = message
        else:
            self.recovery_bar.grid_remove()
            return
        actions = {"poscar": "重新核对基底", "repeat": "检查面内扩胞", "adsorbate": "重新核对吸附物", "surface_region_indices": "检查表面选区",
                   "site_catalog": "核对位点与镜像",
                   "distance_scales": "检查接触距离", "output": "更改输出目录", "model_enabled": "检查模型设置"}
        if action is not None:
            text, command = action
            self.recovery_button.configure(text=text, command=command)
        elif field in actions:
            self.recovery_button.configure(text=actions[field], command=lambda: self.return_to_generation_setting(field))
        else:
            self.recovery_button.configure(text="打开运行日志", command=self._open_run_log)
        self.recovery_text.set(explanation)
        self.recovery_bar.grid()

    def _refinement_changed(self, event=None):
        self._filter_changed(event)
        self._show_result_recovery()

    def _recovery_round(self):
        result = self.result or {}
        rounds = result.get("refinement_runs", [])
        selected = self.refinement_filter.get()
        if selected != "所有轮次":
            return next((item for item in rounds if item["id"] == selected), {})
        return rounds[-1] if rounds else result.get("backend", {})

    def _show_result_recovery(self):
        if not self.result:
            return False
        round_info = self._recovery_round()
        status = round_info.get("status")
        if not round_info.get("resumable") and status not in {
                "cancelled", "failed", "completed_with_errors", "completed_with_model_skips"}:
            self._show_recovery_actions(self.result.get("stats", {}))
            return False
        reason = round_info.get("error") or "后处理未完成，详细记录见运行日志。"
        name = f"轮次 {round_info['id']}。" if round_info.get("id") else ""
        action = (("继续此轮筛选", self.resume_backend) if round_info.get("resumable")
                  else ("重试后处理", self.retry_backend))
        self._show_recovery_actions({}, f"{name}已有几何候选可浏览和导出。{reason}", action=action)
        return True

    def _open_run_log(self):
        self.show_log.set(True)
        self._toggle_result_log()

    def return_to_generation_setting(self, field):
        if self.running or self._closing:
            return
        if field in {"poscar", "surface_side", "surface_region_indices", "surface_region_rule", "site_catalog"}:
            tab = getattr(self, "site_tab", self.basic_tab)
        elif field in {"adsorbate", "molecular_charge", "molecular_multiplicity"}:
            tab = self.basic_tab
        else:
            tab = self.enumeration_tab
        self.notebook.select(tab)
        if field in {"molecular_charge", "molecular_multiplicity"}:
            self.show_molecule_view()
        if field.startswith("surface_region") and hasattr(self, "region_options"):
            from .guided_setup import open_region_options
            open_region_options(self)
        widget = self._entries.get(field) if field != "site_catalog" else None
        if widget is not None:
            self._reveal_setting(widget)
            widget.focus_set()
            try:
                widget.selection_range(0, "end")
            except (AttributeError, tk.TclError):
                pass
            self.root.after_idle(lambda: self._reveal_widget(widget))
        self.status.set("已返回需要检查的设置；其他输入和已有结果保留。")

    def open_queue(self):
        if self._closing or self._destroyed:
            return None
        from .queue_panel import QueuePanel

        panel = getattr(self, "_queue_panel", None)
        if panel is None:
            def open_result_directory(output):
                if self.running or self._selection_busy or self._closing:
                    return
                self._save_browser_state()
                self._cancel_browser_save()
                self._run_selection_task("open", lambda: load_run(output))

            host = ttk.Frame(self.settings_panes.center)
            switch = ttk.Frame(host)
            switch.pack(fill="x")
            ttk.Button(switch, text="返回生成设置", command=self._show_generation_settings).pack(side="right", padx=5)
            panel = QueuePanel(host, self._settings_snapshot(), self._generate_queued,
                               on_open_result=open_result_directory, store=self.task_store, embedded=True,
                               can_start=lambda: self._can_accept_drop() and not self._site_panel.scope_pending,
                               on_running=self._queue_running_changed,
                               settings_provider=self._settings_snapshot)
            panel.pack(fill="both", expand=True)
            panel.show_single(self._single_task)
            self._queue_panel = panel
            self._queue_host = host
            self._queue_panels.append(panel)
        elif not panel._running:
            settings = self._settings_snapshot()
            if panel.settings != settings:
                panel.settings = settings
                panel._prepared_source = None
        self.notebook.select(self.enumeration_tab)
        self.generation_host.pack_forget()
        self._queue_host.pack(fill="both", expand=True)
        self._workflow_page_changed()
        return panel

    def _generate_queued(self, *, cancel_event=None, **settings):
        return self.generate_callback(**parse_settings(settings), cancel_event=cancel_event, progress=None,
                                      log=lambda message: self.events.put(("log", message)))

    def _show_generation_settings(self):
        if hasattr(self, "_queue_host"):
            self._queue_host.pack_forget()
        self.generation_host.pack(fill="both", expand=True)
        self.notebook.select(self.enumeration_tab)
        self._workflow_page_changed()

    def _queue_running_changed(self, running):
        self._queue_running = running
        self._refresh_start_state()
        self._update_controls()
        self._workflow_page_changed()
        self.progress_bar.stop()
        self.progress_bar.configure(mode="indeterminate" if running else "determinate", value=0)
        self.cancel_button.configure(state="normal" if running else "disabled")
        if running:
            self.progress_bar.start(18)
            self.status.set("任务队列运行中，可浏览已有结果。")
        else:
            self.status.set("队列已结束，运行结果可在任务队列中打开。")
            self._refresh_recent()

    def _record_single_task(self, status, *, result=None, error=None):
        settings = getattr(self, "_submitted_settings", None)
        if not settings or self._task_kind != "generate":
            return
        self._single_task = make_task_item("single", settings, status=status)
        self._single_task.update(output=(result or {}).get("output"), error=error)
        panel = getattr(self, "_queue_panel", None)
        if panel is not None and not panel._closed:
            panel.show_single(self._single_task)

    def _install_file_drop(self):
        from .file_drop import register_file_targets

        self._file_drop = None
        targets = [(widget, field) for widget, field in (
            (getattr(self, "surface_input_card", self._entries.get("poscar")), "poscar"),
            (getattr(self, "molecule_input_card", self._entries.get("adsorbate")), "adsorbate"),
        ) if widget is not None]
        try:
            self._file_drop = register_file_targets(
                self.root, targets, self._drop_files, can_accept=self._can_accept_drop,
                on_hover=self._drop_hover,
            )
        except (ImportError, OSError, RuntimeError, tk.TclError) as error:
            self.file_drop_text.set("文件拖放未启用；请点击“选择文件…”")
            self._append_log(f"原生文件拖放未启用：{error}；请安装 requirements.txt 中的 tkinterdnd2。")
        else:
            self._drop_hover("poscar", False)

    def _can_accept_drop(self):
        return not (self.running or getattr(self, "_queue_running", False) or self._selection_busy or self._closing or self._destroyed)

    def _drop_hover(self, field, active):
        if field not in {None, "poscar"} or not hasattr(self, "surface_drop_zone"):
            return
        self.surface_drop_zone.configure(style="ActiveFileDrop.TLabel" if active else "FileDrop.TLabel")
        self.file_drop_text.set("松开即可导入表面结构" if active else "将基底文件拖到这里")

    def _drop_files(self, event, *, field=None):
        if not self._can_accept_drop():
            return "refuse_drop"
        from .file_drop import dropped_file

        try:
            path = dropped_file(self.root.tk, str(getattr(event, "data", "")))
        except ValueError as error:
            self.status.set(str(error))
            return "refuse_drop"
        if field is None:
            field = ("adsorbate" if path.suffix.lower() in {".xyz", ".sdf", ".mol", ".cif", ".pdb", ".mol2"}
                     else "poscar")
        self.values[field].set(str(path))
        self.notebook.select(getattr(self, "site_tab", self.basic_tab) if field == "poscar" else self.basic_tab)
        self.status.set(f"已选择{'表面' if field == 'poscar' else '分子'}文件 {path.name}")
        # Input traces perform the same identity reset and debounced checks
        # as choosing a file. Accept COPY so the source file stays in place.
        return "copy"

    def _queue_surface_preview(self, *_args, show=True):
        if self._closing:
            return
        self._surface_preview_revision += 1
        self._surface_validation = {"key": self._surface_input_key(), "status": "pending",
                                    "summary": "正在检查表面文件、晶胞和真空…"}
        context = getattr(self, "_input_contexts", {}).get("surface", self._input_display_context)
        if (isinstance(context, dict) and context.get("kind") == "surface"
                and context.get("source_key") != self._surface_validation["key"]):
            self._input_preview_request = None
            self._clear_input_preview("表面文件或设置已变化，正在重新检查…", "surface")
        if not self.values["poscar"].get().strip():
            self._clear_input_preview("导入基底后自动分析并在此显示位点。", "surface")
        elif show:
            self._input_requested_kind = "surface"
            self._clear_input_preview("正在更新表面结构…", "surface")
        if self._surface_after_id is not None:
            self.root.after_cancel(self._surface_after_id)
        self._surface_after_id = self.root.after(350, self._launch_surface_preview)
        self._refresh_start_state()

    def undo_input_pick(self, *, redo=False):
        name, other = ("_input_pick_redo", "_input_pick_undo") if redo else ("_input_pick_undo", "_input_pick_redo")
        history = getattr(self, name, None)
        if not history:
            return
        field, value = history.pop()
        setattr(self, other, [*getattr(self, other, ()), (field, self.values[field].get())])
        self.values[field].set(value)
        self._sync_input_selection()

    def clear_input_pick(self, kind=None):
        context = getattr(self, "_input_display_context", None)
        if kind is None:
            kind = context.get("kind") if isinstance(context, dict) else (
                getattr(self, "_input_requested_kind", None) or self._input_preview_kind)
        field = (
            "required_anchor_indices"
            if kind == "molecule" and self.anchor_pick_mode.get() == "必须同时结合"
            else "anchors"
            if kind == "molecule"
            else "surface_region_indices"
        )
        self._input_pick_undo = getattr(self, "_input_pick_undo", []) + [(field, self.values[field].get())]
        self._input_pick_redo = []
        self.values[field].set("heavy" if field == "anchors" else "")
        self._sync_input_selection()

    def _sync_input_selection(self):
        from .input_selection import selection_groups

        context = getattr(self, "_input_display_context", None)
        if hasattr(self, "selection_mode_text"):
            kind = context.get("kind") if isinstance(context, dict) else None
            _set_text(self.selection_mode_text, {
                "surface": "当前点选表面原子；它在面内扩胞中的复制会一起标出。",
                "molecule": "当前点选分子原子；选择“必须同时结合”时最多选两个。",
            }.get(kind, "结构正在更新，显示完成后再点选。"))
        values = {field: self.values[field].get()
                  for field in ("surface_region_indices", "anchors", "required_anchor_indices")}
        editor = getattr(self, "_molecule_editor", None)
        if editor and getattr(editor, "linked_source", None) == self.values["adsorbate"].get():
            from .input_selection import explicit_indices
            editor._ketcher.sync_anchors(explicit_indices(values["anchors"]) or (),
                                        explicit_indices(values["required_anchor_indices"]) or ())
        for kind, preview in (("surface", getattr(self, "input_preview", None)),
                              ("molecule", getattr(self, "molecule_preview", None))):
            set_selection = getattr(preview, "set_selection", None)
            if callable(set_selection):
                displayed = getattr(self, "_input_contexts", {}).get(kind)
                if displayed is None and isinstance(context, dict) and context.get("kind") == kind:
                    displayed = context
                set_selection(selection_groups(displayed, values))

    def _preview_state_changed(self, state):
        if getattr(self, "_reference_window", None) is not None:
            self._reference_state_changed(self.embedded_preview, state)
        self._queue_browser_save()

    def _settings_snapshot(self):
        values = {key: variable.get() for key, variable in self.values.items()}
        values["site_types"] = tuple(key for key, variable in self.site_values.items() if variable.get())
        if hasattr(self, "binding_values"):
            values["binding_kinds"] = tuple(key for key, variable in self.binding_values.items() if variable.get())
        return values

    def _settings_changed(self, *_args):
        from .guided_setup import refresh_input_context
        refresh_input_context(self)
        from .desktop_settings import effective_text
        values = self._settings_snapshot()
        if hasattr(self, "effective_settings"):
            _set_text(self.effective_settings, effective_text(values, self._configuration_origin))
            _set_text(self.effective_settings_short, effective_text(values, self._configuration_origin, compact=True))
        if hasattr(self, "generation_inputs"):
            self._update_generation_summary(values)
        self._update_molecule_action()
        self._sync_input_selection()
        if hasattr(self, "start_button"):
            self._refresh_start_state()
        if self._summary_config_key is not None and self._summary_config_key != values:
            self._summary_config_key = None
            if self._summary_cancel is not None:
                self._summary_cancel.set()
            _set_text(self.summary_text, "设置已修改，请重新核对位点与预算。")
        self._update_result_settings_notice(values)

    def _update_result_settings_notice(self, values):
        baseline = self._run_settings_snapshot or {}
        changed = False
        if self.result is not None and baseline:
            try:
                current = self._settings_with_site_draft(values)
            except ValueError:
                changed = True
            else:
                changed = any(current.get(key) != value for key, value in baseline.items())
        visible = bool(self.result_settings_button.winfo_manager())
        if changed and not visible:
            self.result_settings_button.grid()
        elif visible and not changed:
            self.result_settings_button.grid_remove()

    def _update_generation_inputs(self):
        surface = Path(self.values["poscar"].get()).name or "待导入"
        value = self.values["adsorbate"].get().strip()
        source = Path(value).name if Path(value).is_absolute() else value
        drawing = re.fullmatch(r"drawing-[0-9a-f]{24,64}\.mol", source)
        if drawing:
            source = "来自二维绘图"
        molecule = source or "待输入"
        editor = self._molecule_editor
        label = "查看绘图草稿" if editor.has_draft else "查看吸附物"
        if editor.saving:
            molecule = "正在从绘图生成三维…"
        elif self._molecule_issue():
            molecule += "\n分子身份未确认"
            label = "修正吸附物"
        elif value and self._generation_identity and self._identity_ready_key == self._identity_key():
            identity = self._generation_identity
            formula = identity.get("formula") or identity.get("molecular_formula") or source
            charge = identity.get("molecular_charge", identity.get("charge"))
            spin = identity.get("spin_multiplicity", identity.get("molecular_multiplicity", identity.get("multiplicity")))
            smiles = identity.get("canonical_smiles")
            if drawing and smiles and len(smiles) <= 48:
                source += f"\n{smiles}"
            molecule = (f"{formula} · 已识别\n电荷 {charge if charge is not None else '未知'}"
                        f" · 多重度 {spin if spin is not None else '未知'}\n{source}")
            if identity.get("graph_charge_differs_from_requested_state"):
                molecule += "\n指定电荷与分子图不同，请核对"
        elif value and self.resolver_callback is not None:
            molecule += "\n分子身份待确认"
        if editor.has_draft and not editor.saving:
            molecule += "\n绘图草稿待使用，本次不采用"
        _set_text(self.generation_surface, surface)
        _set_text(self.generation_inputs, molecule)
        button = self.generation_molecule_button
        if button.cget("text") != label:
            button.configure(text=label)

    def _update_generation_summary(self, values):
        from .desktop_settings import screening_flags
        from .workflow_controls import MODEL_MODES

        self._update_generation_inputs()
        ids = [item for item in values["selected_site_ids"].split(",") if item]
        scope = {"pool": "指定中心", "reference": "指定起点", "combination": "指定多齿组合"}
        if self._site_panel.scope_pending:
            scope_text = f"待确认 · {len(self._site_panel.selected_ids)} 个位点"
        elif ids:
            scope_text = f"{scope.get(values['site_selection_mode'], '指定位置')} · {len(ids)} 个"
            if values.get("site_image_policy") == "nearest":
                scope_text += " · 最近像"
        elif values["surface_region_indices"]:
            scope_text = "表面原子选区"
        else:
            scope_text = "完整位点池" if values["site_catalog"] else "所选表面全范围"
        _set_text(self.search_scope, scope_text)
        kinds = values["binding_kinds"]
        label = "自动识别" if set(kinds) == set(DEFAULTS["binding_kinds"]) else f"已选 {len(kinds)} 种方式"
        required = values.get("required_anchor_indices")
        allowed = values.get("anchors")
        if required or allowed not in ("heavy", "all", "", None):
            indices = re.split(r"[，,\s]+", str(required or allowed).strip())
            atoms = "、".join(f"#{index}" for index in indices[:3])
            if len(indices) > 3:
                atoms += "…"
            label += f" · {'必需' if required else '允许'}原子 {atoms}"
        _set_text(self.binding_summary, label)
        _, model_active = screening_flags(values)
        if not model_active:
            mode = "本次跳过模型"
        elif values["research_goal"] == "training_data":
            mode = "训练用途 · 单点评价"
        else:
            mode = MODEL_MODES.get(values["model_mode"], values["model_mode"])
        _set_text(self.model_mode_text, mode)
        self._update_generation_model(values)

    def _update_generation_model(self, values, *, refresh=False):
        from .desktop_settings import screening_flags
        from .workflow_controls import model_choices, model_description

        raw = values["backend_json"]
        if refresh or raw != getattr(self, "_model_described_config", None):
            choices = model_choices(raw)
            self._model_descriptions = [model_description(model) for model in (choices if refresh else choices[:1])]
            self._model_described_config = raw
        models = self._model_descriptions
        if values["model_enabled"] and values["backend_enabled"] and models:
            _set_text(self.model_name_text, models[0].name)
            _, model_active = screening_flags(values)
            detail = models[0].detail
            if not model_active:
                detail = "本次跳过模型\n" + detail
            _set_text(self.generation_model, detail)
        else:
            _set_text(self.model_name_text, "选择模型…")
            _set_text(self.generation_model, "模型未启用")
        return models

    def _invalidate_site_configuration(self, *_args):
        if self._closing or self._applying_settings:
            return
        panel = self._site_panel
        if not panel.result or panel.matches_settings(self._settings_snapshot()):
            return
        panel.invalidate(clear_applied=True)
        self._queue_surface_preview(show=False)
        self.status.set("基底分析设置已变更，正在更新位点。既有结果仍可浏览。")

    def _input_source_changed(self, field):
        value = self.values[field].get()
        previous = self._input_sources.get(field)
        self._input_sources[field] = value
        if value == previous:
            return
        if field == "adsorbate":
            if not getattr(self, "_applying_drawing", False):
                self._molecule_editor.supersede_save()
        invalidated_fields = {"surface_region_indices"} if field == "poscar" else {"anchors", "required_anchor_indices"}
        self._input_pick_undo = [(name, old) for name, old in getattr(self, "_input_pick_undo", [])
                                 if name not in invalidated_fields]
        self._input_pick_redo = [(name, old) for name, old in getattr(self, "_input_pick_redo", [])
                                 if name not in invalidated_fields]
        if self._applying_settings:
            self._sync_input_selection()
            return
        if field == "poscar":
            panel = getattr(self, "_site_panel", None)
            if panel is not None:
                panel.invalidate()
            self.values["surface_region_indices"].set("")
            for name in ("site_catalog", "selected_site_ids", "site_combinations"):
                if name in self.values:
                    self.values[name].set("[]" if name == "site_combinations" else "")
            for name in ("site_selection_mode", "site_image_policy"):
                if name in self.values:
                    self.values[name].set(DEFAULTS[name])
            output_variable = self.values.get("output")
            output = output_variable.get() if output_variable is not None else None
            if output_variable is not None and output in {"adsorption_results", "adsorption_output", getattr(self, "_auto_output_path", None)} and Path(value).expanduser().is_file():
                from .workflow import next_output_directory
                self._auto_output_path = str(next_output_directory(value))
                self.values["output"].set(self._auto_output_path)
            self.status.set("基底已更换，原位点和选区已清除。已有结果仍对应上次基底。"
                            if getattr(self, "result", None) else "正在检查基底及分析位点。")
        else:
            # Atom identities and electronic overrides belong to one input.
            for name, default in (("anchors", "heavy"), ("required_anchor_indices", ""),
                                  ("molecular_charge", ""), ("molecular_multiplicity", "")):
                if self.values[name].get() != default:
                    self.values[name].set(default)
            _set_text(self.status, "分子输入已更换。旧锚点和电子态覆盖已清除。")
            if getattr(self, "molecule_view_visible", False):
                self.preview_molecule_input()
        self._sync_input_selection()

    def use_recommended_settings(self):
        from .desktop_settings import DESKTOP_PRESET, recommended_values
        self._apply_settings(recommended_values(self._settings_snapshot()), preserve_site_draft=True)
        self._configuration_origin = f"显式选择推荐配置 {DESKTOP_PRESET}"
        self._settings_changed()
        self.status.set("已恢复推荐采样算法。保留物种、位点草稿、结合条件、预算和模型配置。")

    def draw_molecule(self):
        if not self._can_accept_drop():
            return
        self.notebook.select(self.basic_tab)
        self.show_drawing()

    def build_molecule_editor(self, host, sidebar):
        from .molecule_editor import MoleculeEditor
        from .task_store import default_store_path
        directory = default_store_path().parent / "drawn_molecules"
        def accepted(value):
            if self._closing or self._destroyed:
                return
            self._molecule_editor.linked_source = value["path"]
            required = tuple(self._molecule_editor.drawing.get("required_anchors", []))
            self._applying_drawing = True
            try:
                self.values["adsorbate"].set(value["path"])
            finally:
                self._applying_drawing = False
            # Input trace first clears previous atom identities, then apply
            # the drawing's own order before newly added explicit H atoms.
            self.values["molecular_charge"].set(str(value["charge"]))
            spin = value["spin_multiplicity"]
            self.values["molecular_multiplicity"].set("" if spin is None else str(spin))
            self.values["anchors"].set(",".join(map(str, value["anchors"])) or "heavy")
            self.values["required_anchor_indices"].set(",".join(str(i + 1) for i in required))
            self.status.set(f"已导入绘制分子 {value['formula']}；请核对三维结构和自旋多重度。")
            if self.notebook.select() == str(self.basic_tab):
                self.preview_molecule_input(show=not value.get("automatic", False))
        self._molecule_editor = MoleculeEditor(self.root, directory, accepted,
            source="" if self._desktop_session.get("drawing") else self.values["adsorbate"].get(),
            seed=lambda: self.values["seed"].get(), host=host, sidebar=sidebar,
            on_state=self._drawing_state_changed)
        self._molecule_editor.source_text = lambda: self.values["adsorbate"].get()
        self._molecule_editor.on_dirty = self._drawing_preview_changed

    def _drawing_preview_changed(self, error=None):
        editor = self._molecule_editor
        if editor._ketcher.epoch != editor._input_epoch:
            return
        self._molecule_preview_revision += 1
        self._molecule_loaded_key = None
        message = f"二维绘图暂不能转为三维：{error}" if error else "二维已修改，正在同步三维结构…"
        self._clear_input_preview(message, "molecule")
        self.molecule_status.set(message)
        self._refresh_start_state()

    def _drawing_state_changed(self, *, saving_changed=False, save_error=None):
        if not hasattr(self, "next_molecule_button"):
            return
        self._update_molecule_action()
        self._update_generation_inputs()
        if not saving_changed:
            return
        self._refresh_start_state()
        if save_error:
            self.status.set(f"绘图转三维失败。请回到吸附物工作区检查绘图。{save_error}")
        elif self._molecule_editor.saving:
            self.status.set("正在从绘图生成三维吸附物…")

    def analyze_substrate_sites(self):
        panel = self._site_panel
        self.notebook.select(panel.window)
        if not panel.result and not panel.busy and self.values["poscar"].get().strip() and self._can_accept_drop():
            panel.analyze()

    def configure_site_sources(self):
        self.notebook.select(self.site_tab)
        self._site_panel.engine_options.reveal(True)

    def new_task(self, recommended=True):
        self._save_browser_state()
        self._cancel_browser_save()
        self.result = None
        self._run_settings_snapshot = None
        self._result_rows = []
        self._checked_files.clear()
        self._checked_sources.clear()
        self._current_index = None
        self._notes.clear()
        self._reference_index = None
        self._run_metadata = {}
        self._apply_settings({**self._settings_snapshot(), "poscar": "", "adsorbate": "", "task_name": "",
                              "site_catalog": None, "selected_site_ids": (), "site_combinations": (),
                              "site_selection_mode": DEFAULTS["site_selection_mode"],
                              "site_image_policy": DEFAULTS["site_image_policy"],
                              "site_sampling_policy": "all",
                              "anchors": "heavy", "required_anchor_indices": (), "surface_region_indices": (),
                              "molecular_charge": None, "molecular_multiplicity": None})
        if recommended:
            self.use_recommended_settings()
        self.embedded_preview.clear("新建任务；请先导入表面与分子。")
        self._refresh_result_filters()
        self._show_page(0)
        self._update_selection_actions()
        self._molecule_editor.clear(reset=True)
        self.notebook.select(self.site_tab)
        self.status.set("新任务已准备；请选择表面文件并输入分子。之前结果保留在原目录。")

    def _apply_settings(self, values, *, preserve_site_draft=False):
        self._input_pick_undo = []
        previous = self._applying_settings
        self._applying_settings = True
        try:
            self._apply_settings_values(values)
        finally:
            self._applying_settings = previous
        current = self._settings_snapshot()
        panel = self._site_panel
        if (panel.result or panel.busy) and not panel.matches_settings(current):
            panel.invalidate(clear_applied=preserve_site_draft)
            self._queue_surface_preview(show=False)
        if not preserve_site_draft:
            panel.restore_scope(current)
            panel.show_page(panel.page)
            panel.sync_sites()
            panel.refresh_actions()
        self._update_controls()

        if hasattr(self, "effective_settings"):
            self._settings_changed()

    def _apply_settings_values(self, values):
        values = _displayed_settings(values, self.values, self.site_values, self.binding_values)
        for key, value in values.items():
            if key in self.values:
                # Tk fires write traces even for equal values. Reusing a
                # substrate must not clear its scene or restart preflight.
                _set_text(self.values[key], value)
        for key, variable in self.site_values.items():
            variable.set(key in values["site_types"])
        for key, variable in self.binding_values.items():
            variable.set(key in values["binding_kinds"])
        if hasattr(self, "show_experimental") and any(key in values for key in EXPERIMENT_KEYS):
            selected = any(self.values[k].get() not in (DEFAULTS[k], CHOICE_FIELDS.get(k, {}).get(DEFAULTS[k], _display(DEFAULTS[k])))
                           for k in EXPERIMENT_KEYS)
            self.show_experimental.set(selected)
            self._toggle_experimental()
        if not self.result:
            self._settings_baseline = self._settings_snapshot()
        if hasattr(self, "_configuration_origin"):
            self._configuration_origin = "加载/复用设置（以实际参数为准）"

    def save_settings(self):
        settings = self._settings_for_export()
        if settings is None:
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="保存可复用设置", defaultextension=".json", filetypes=(("JSON", "*.json"),))
        if path:
            try:
                atomic_json(path, {"schema_version": SETTINGS_VERSION, "settings": settings})
                self.status.set(f"设置已保存：{path}")
            except (OSError, ValueError, TypeError) as error:
                self.status.set(f"设置保存失败：{error}")
                messagebox.showerror("设置保存失败", str(error), parent=self.root)

    def load_settings(self):
        path = filedialog.askopenfilename(parent=self.root, title="加载采样设置", filetypes=(("JSON", "*.json"),))
        if path:
            try:
                value = json.loads(Path(path).read_text(encoding="utf-8"))
                if value.get("schema_version") != SETTINGS_VERSION or not isinstance(value.get("settings"), dict):
                    raise ValueError("设置文件不是当前格式，不执行旧版本迁移。")
                loaded = value["settings"]
                from .workflow_controls import snapshot_goal, snapshot_production, validate_snapshot_keys
                validate_snapshot_keys(loaded)
                self._apply_settings({**loaded, "distance_policy": resolve_distance_policy(loaded),
                                      "search_strategy": resolve_search_strategy(loaded), "research_goal": snapshot_goal(loaded),
                                      **_experiment_settings(loaded), **snapshot_production(loaded)})
                self._molecule_editor.supersede_save()
                self.status.set(f"已载入设置：{Path(path).name}；当前结果仍属于上一轮，可比较改动后重新生成。" if self.result
                                else f"已载入设置：{Path(path).name}；请核对基底与分子身份。")
            except (OSError, ValueError, AttributeError, TypeError) as error:
                messagebox.showerror("设置读取失败", str(error), parent=self.root)

    def reuse_task(self, change):
        from .task_store import reuse_settings
        if change == "molecule":
            self._molecule_editor.supersede_save()
        self._apply_settings(reuse_settings(self._settings_snapshot(), change=change),
                             preserve_site_draft=change == "molecule")
        self.notebook.select(self.basic_tab if change == "molecule" else self.site_tab)
        if change == "molecule":
            self._focus_molecule_input()
        self.status.set("已沿用基底；请填写新分子并重新选择分子锚点。" if change == "molecule" else "已沿用分子；请选择新基底并重新指定表面区域。")

    def run_example(self):
        example = Path(__file__).parent / "examples" / "POSCAR_Cu111"
        if not example.is_file():
            messagebox.showerror("示例缺失", str(example), parent=self.root)
            return
        self._apply_settings({**DEFAULTS, "poscar": str(example), "adsorbate": "name:CO2", "offline": True,
                              "task_name": "离线示例_Cu111_CO2", "conformers": 1,
                              "budget_per_stratum": 2, "off_symmetry": 0, "free_orientations": 1,
                              "distance_scales": [1.0], "max_denticity": 1})
        self._molecule_editor.supersede_save()
        self.status.set("示例已载入。核对位点和吸附物后，进入生成设置。")
        self.notebook.select(self.site_tab)
        self.preview_surface_input()

    def _choose_component(self, _event=None):
        index = self.component_combo.current()
        if index >= 0 and getattr(self, "_component_options", None):
            component = self._component_options[index]
            if component["finite"]:
                self.values["adsorbate"].set(f"{self._component_path}::component={component['component']}")

    def _input_atom_picked(self, atom, kind=None):
        panel = getattr(self, "_site_panel", None)
        if (kind != "molecule" and panel is not None and not panel.closed and self.notebook.select() == str(panel.window)
                and panel.manual_mode.get()):
            panel.collect_atom(atom)
            return
        from .input_selection import explicit_indices, mapped_input_index

        if not isinstance(atom, dict):
            return
        context = getattr(self, "_input_contexts", {}).get(kind) if kind else getattr(self, "_input_display_context", None)
        status = self.molecule_status if kind == "molecule" else self.input_status
        if (isinstance(context, dict) and "source_key" in context
                and context["source_key"] != self._surface_input_key()):
            status.set("表面文件或设置已变化；请等待重新检查和显示。")
            return
        number = mapped_input_index(context, atom)
        if number is None:
            status.set("结构正在更新；请等待当前结构显示后再点选。")
            return
        kind = context["kind"]
        if kind == "surface" and hasattr(self, "region_options_open") and not self.region_options_open.get():
            status.set(f"基底原子 #{number}。开启“点选表面原子限定区域”后可以增删选区。")
            return
        field = "required_anchor_indices" if kind == "molecule" and self.anchor_pick_mode.get() == "必须同时结合" else ("anchors" if kind == "molecule" else "surface_region_indices")
        current = self.values[field].get()
        parsed = explicit_indices(current)
        if parsed is None:
            status.set("当前编号尚未填写完整；请修正编号或清空当前选择。")
            return
        indices = set(parsed)
        if number in indices:
            indices.remove(number)
        else:
            experiment = self.values.get("experimental_multidentate")
            limit = 3 if experiment is not None and experiment.get() else 2
            if field == "required_anchor_indices" and len(indices) >= limit:
                status.set(f"当前可同时指定 {limit} 个锚点。再次点击已选原子可取消。")
                return
            indices.add(number)
        self._input_pick_undo = getattr(self, "_input_pick_undo", []) + [(field, current)]
        self._input_pick_redo = []
        self.values[field].set(",".join(map(str, sorted(indices))))
        self._sync_input_selection()
        status.set(f"{'必须同时结合' if field == 'required_anchor_indices' else '允许锚点' if field == 'anchors' else '表面选区'}  {self.values[field].get() or '已清空'}")

    def _preview_workspace(self):
        if not hasattr(self, "_input_workspace"):
            self._input_workspace = tempfile.TemporaryDirectory(prefix="adsorption-inputs-")
        return Path(self._input_workspace.name)

    def _clear_input_preview(self, message, kind=None):
        kind = kind or getattr(self, "_input_requested_kind", None) or "surface"
        getattr(self, "_input_contexts", {}).pop(kind, None)
        if self._input_preview_kind == kind:
            self._input_display_context = None
            self._input_preview_kind = None
        preview = self.molecule_preview if kind == "molecule" else self.input_preview
        preview.clear(message)
        self._sync_input_selection()

    def _surface_input_key(self):
        from .input_preflight import surface_request_key
        mode = self.values["geometry_mode"].get()
        mode = {label: key for key, label in GEOMETRY_MODES.items()}.get(mode, mode)
        return surface_request_key(self.values["poscar"].get(), self.values["repeat"].get(), mode)

    def _queue_surface_watch(self):
        """Observe shared-disk metadata without doing filesystem I/O in Tk."""
        now = time.monotonic()
        worker = self._surface_watch_worker
        if self._closing or now < self._surface_watch_next or (worker is not None and worker.is_alive()):
            return
        self._surface_watch_next = now + 1.0
        request = tuple(self.values[field].get() for field in ("poscar", "repeat", "geometry_mode"))
        revision = self._surface_preview_revision
        events = self.events

        def inspect_file():
            from .input_preflight import surface_request_key
            path, repeat, mode = request
            mode = {label: key for key, label in GEOMETRY_MODES.items()}.get(mode, mode)
            key = surface_request_key(path, repeat, mode)
            events.put(("surface_file_identity", (revision, request, key)))

        self._surface_watch_worker = threading.Thread(target=inspect_file, daemon=True, name="surface-file-watch")
        self._surface_watch_worker.start()

    def _surface_generation_state(self):
        if not self.values["poscar"].get().strip():
            return "missing", "选择或拖入基底文件，导入后自动检查。"
        try:
            exists = Path(self.values["poscar"].get()).expanduser().is_file()
        except (OSError, ValueError):
            exists = False
        if not exists:
            return "missing", "请选择有效的表面文件。"
        check = self._surface_validation
        if check.get("key") != self._surface_input_key():
            return "pending", "表面文件或设置已变化，正在等待重新检查。"
        return check.get("status", "pending"), check.get("summary", "正在检查表面…")

    def _accept_surface_check(self, revision, key, check):
        if (self._closing or revision != self._surface_preview_revision
                or key != self._surface_input_key()):
            return
        self._surface_validation = {
            **check, "key": key, "status": "ready" if check.get("ok") else "error",
        }
        self._refresh_start_state()
        if check.get("ok") and getattr(self, "resolver_callback", None) is not None:
            self.root.after_idle(self._automatic_site_analysis)

    def _automatic_site_analysis(self):
        if self._closing or self.running:
            return
        if self._surface_generation_state()[0] != "ready":
            return
        source_key = self._surface_input_key()
        panel = self._site_panel
        if panel.result and panel.source_key == source_key and panel.matches_settings(self._settings_snapshot()):
            self._site_catalog_to_restore = None
            return
        if panel.busy:
            self.root.after(200, self._automatic_site_analysis)
            return
        restored = getattr(self, "_site_catalog_to_restore", None)
        self._site_catalog_to_restore = None
        if restored is not None and restored[0] == source_key:
            panel.open_catalog(restored[1], desktop=restored[2])
        else:
            if panel.result and panel.source_key != source_key:
                panel.invalidate(clear_applied=True)
            panel.analyze()

    def show_surface_diagnostics(self):
        details = self._surface_validation.get("details") or self._surface_generation_state()[1]
        messagebox.showinfo("表面检查依据", details, parent=self.root)

    def preview_surface_input(self):
        if self._closing:
            return
        self._input_requested_kind = "surface"
        self._queue_surface_preview(show=True)
        if self._surface_after_id is not None:
            self.root.after_cancel(self._surface_after_id)
            self._surface_after_id = None
        self._launch_surface_preview()

    def _launch_surface_preview(self):
        self._surface_after_id = None
        if self._closing:
            return
        if self._surface_worker is not None and self._surface_worker.is_alive():
            self._surface_after_id = self.root.after(100, self._launch_surface_preview)
            return
        path = self.values["poscar"].get()
        key = self._surface_input_key()
        revision = self._surface_preview_revision
        repeat = self.values["repeat"].get()
        mode = key[-1]
        side = {label: key for key, label in SURFACE_SIDES.items()}.get(
            self.values["surface_side"].get(), self.values["surface_side"].get())
        try:
            exists = bool(path.strip()) and Path(path).expanduser().is_file()
        except (OSError, ValueError):
            exists = False
        if not exists:
            self._accept_surface_check(revision, key, {"ok": False, "summary": "请选择有效的表面文件。"})
            return
        self._input_preview_request_surface = ("surface", revision)
        output, events = self._preview_workspace(), self.events

        def work():
            try:
                from .input_preflight import prepare_surface_preview
                counts = _numbers(repeat, "repeat", "扩胞", integer=True, positive=True)
                if len(counts) != 3 or counts[2] != 1:
                    raise ValueError("表面扩胞需为 a,b,1。")
                result = prepare_surface_preview(path, counts, mode, side, output, revision)
                events.put(("surface_check", (revision, key, result["check"])))
                context = {**result["context"], "source_key": key}
                events.put(("input_preview", (
                    "surface", revision, result["path"], result["metadata"],
                    result["status"], result["input_count"], result["copies"], context)))
            except Exception as error:
                message = str(error)
                events.put(("surface_check", (revision, key, {
                    "ok": False, "summary": "表面读取或检查失败；请查看检查依据。", "details": message})))
                events.put(("input_preview_error", ("surface", revision, message)))

        self._surface_worker = threading.Thread(target=work, daemon=True, name="adsorption-surface-preview")
        self._surface_worker.start()

    def _show_missing_molecule(self):
        if self._molecule_issue():
            self.molecule_status.set("分子身份未确认。")
            self._clear_input_preview("请先核对左侧的吸附物输入。", "molecule")
        else:
            self.molecule_status.set("输入分子后可在三维结构上点选锚点。")
            self._clear_input_preview("输入或绘制分子后，在这里核对三维结构和锚点。", "molecule")

    def preview_molecule_input(self, *, show=True):
        if self._closing:
            return
        if show:
            self.show_molecule_view()
        editor = self._molecule_editor
        if (editor._ketcher.enabled and editor._ketcher.epoch == editor._input_epoch
                and (editor.has_draft or editor.saving)):
            if show:
                self._clear_input_preview("正在把当前二维绘图同步到三维…", "molecule")
                editor._ketcher.request_3d()
            return
        if self._molecule_issue() or not self.values["adsorbate"].get().strip():
            self._show_missing_molecule()
            return
        if getattr(self, "_molecule_loaded_key", None) == self._identity_key() and self._input_contexts.get("molecule"):
            if show:
                self._input_preview_kind = self._input_requested_kind = "molecule"
                self._input_display_context = self._input_contexts["molecule"]
                self._sync_input_selection()
            return
        self._input_requested_kind = "molecule"
        self._input_preview_request = None
        self._molecule_preview_revision += 1
        self._clear_input_preview("正在准备当前分子的三维结构…", "molecule")
        if self._molecule_after_id is not None:
            self.root.after_cancel(self._molecule_after_id)
            self._molecule_after_id = None
        self._launch_molecule_preview()

    def _launch_molecule_preview(self):
        self._molecule_after_id = None
        if self._closing:
            return
        parsed = getattr(self, "_parsed_molecule", None)
        if parsed is None or self._identity_ready_key != self._identity_key():
            self.molecule_status.set("正在识别分子。请检查右侧身份提示。")
            return
        if self._molecule_worker is not None and self._molecule_worker.is_alive():
            self._molecule_after_id = self.root.after(100, self._launch_molecule_preview)
            return
        molecule, source = parsed
        revision = self._molecule_preview_revision
        self._input_preview_request = ("molecule", revision)
        output, events = self._preview_workspace(), self.events

        def work():
            try:
                import numpy as np
                from pymatgen.core import Lattice, Structure
                from pymatgen.io.vasp.inputs import Poscar
                from .conformers import build_conformers
                conformers, info = build_conformers(molecule, source.get("smiles"), count=1,
                                                     optimize=False, reference_policy="reference_only")
                reference = conformers[0]
                coords = reference.cart_coords
                lengths = np.ptp(coords, axis=0) + 12
                structure = Structure(Lattice(np.diag(lengths)), reference.species,
                                       coords - coords.min(axis=0) + 6, coords_are_cartesian=True)
                path = output / f"molecule-{revision}.vasp"
                Poscar(structure, sort_structure=False).write_file(path)
                metadata_path = output / f"molecule-{revision}.json"
                metadata_path.write_text(json.dumps({
                    "adsorbate_poscar_indices": list(range(1, len(reference) + 1)),
                    "adsorbate_bonds": [{"i": edge["i"] + 1, "j": edge["j"] + 1, "order": edge["order"]}
                                        for edge in reference.properties.get("molecular_bonds", [])],
                    "adsorbate_bond_source": info.get("graph_status")}, ensure_ascii=False), encoding="utf-8")
                context = {"kind": "molecule", "input_indices": tuple(range(1, len(reference) + 1))}
                guidance = ("无法从坐标核实分子连接。请检查断连、键长和电荷，必要时提供带键的 SDF。"
                            if info.get("graph_status") == "inference_failed" else "点击原子以设置锚点。")
                events.put(("input_preview", (
                    "molecule", revision, str(path), str(metadata_path),
                    guidance, 0, 1, context)))
            except Exception as error:
                events.put(("input_preview_error", ("molecule", revision, str(error))))
        self._molecule_worker = threading.Thread(target=work, daemon=True, name="adsorption-molecule-preview")
        self._molecule_worker.start()

    def _set_running(self, running):
        self.running = running
        state = "disabled" if running else "normal"
        self.start_button.configure(state="disabled" if self._closing else state)
        self.curate_button.configure(state="disabled" if self._closing else state)
        self.reopen_button.configure(state="disabled" if self._closing or self._selection_busy else state)
        stoppable = running or self._selection_busy and getattr(self, "_selection_operation", None) == "backend"
        self.cancel_button.configure(state="normal" if stoppable else "disabled")
        self._update_controls()
        self._refresh_start_state()
        self._update_selection_actions()
        self._workflow_page_changed()

    def _identity_key(self):
        return tuple(self.values[field].get() for field in
                     ("adsorbate", "offline", "seed", "molecular_charge", "molecular_multiplicity"))

    def _molecule_issue(self):
        return AMBIGUOUS_INPUTS.get(self.values["adsorbate"].get().strip().casefold(), self._identity_error)

    def _refresh_start_state(self):
        ready = self.resolver_callback is None or self._identity_ready_key == self._identity_key()
        state, message = self._surface_generation_state()
        surface_ready = state == "ready"
        _set_text(self.surface_check_text, message)
        if hasattr(self, "surface_check_label"):
            self.surface_check_label.configure(foreground="#B42318" if state == "error" else "")
        molecule = self.values["adsorbate"].get().strip()
        can_start = ready and surface_ready and molecule and not self._molecule_issue() and not self._molecule_editor.saving
        editor = self._molecule_editor
        if editor._ketcher.epoch == editor._input_epoch and editor._ketcher.unreviewed:
            can_start = False
        self.start_button.configure(state="normal" if can_start and self._can_accept_drop() else "disabled")

    def _queue_identity_parse(self, *_args):
        if self._closing:
            return
        self._identity_revision += 1
        self._identity_ready_key = None
        self._generation_identity = None
        self._confirmed_molecule_file = None
        self._identity_error = None
        self._parsed_molecule = None
        self._input_requested_kind = "molecule"
        self._input_preview_request = None
        self._molecule_preview_revision += 1
        if self._molecule_after_id is not None:
            self.root.after_cancel(self._molecule_after_id)
            self._molecule_after_id = None
        from .guided_setup import refresh_input_context
        refresh_input_context(self)
        if self._identity_after_id is not None:
            self.root.after_cancel(self._identity_after_id)
            self._identity_after_id = None
        issue = self._molecule_issue()
        if issue or not self.values["adsorbate"].get().strip():
            self._show_missing_molecule()
            _set_text(self.identity_text, issue or "等待输入或绘制分子。")
            label = self.values["adsorbate"].get().strip().upper()
            _set_text(self.input_identity, f"{label} 有两种解释，请在下方选择本次物种。" if issue
                      else "输入名称、SMILES、CAS 或选择分子文件。")
        else:
            self._clear_input_preview("正在核对分子身份…", "molecule")
            _set_text(self.identity_text, "输入已变化，正在核对分子身份…")
            _set_text(self.input_identity, "正在识别当前分子…")
            self._identity_after_id = self.root.after(350, self._launch_identity_parse)
        self._update_generation_inputs()
        self._refresh_start_state()

    def _launch_identity_parse(self):
        self._identity_after_id = None
        if self._closing or self.resolver_callback is None:
            return
        # At most one resolver runs; rapid edits replace the pending request.
        if self._identity_worker is not None and self._identity_worker.is_alive():
            self._identity_after_id = self.root.after(150, self._launch_identity_parse)
            return
        revision, key = self._identity_revision, self._identity_key()
        events, resolver = self.events, self.resolver_callback

        def resolve_identity():
            try:
                from .identity import with_identity
                value, offline, seed, charge, multiplicity = key
                cif_path = Path(str(value).strip())
                if cif_path.suffix.lower() == ".cif" and cif_path.is_file():
                    from .molecule_io import inspect_molecular_cif
                    components = inspect_molecular_cif(cif_path)
                    if len(components) > 1:
                        events.put(("components", (revision, key, str(cif_path), components)))
                        return
                with tempfile.TemporaryDirectory(prefix="adsorption-identity-") as directory:
                    molecule, source = resolver(
                        str(value).strip(), Path(directory) / "cache.json", bool(offline), int(seed), False,
                    )
                    molecule, source = with_identity(
                        molecule, source, charge=int(charge) if str(charge).strip() else None,
                        multiplicity=int(multiplicity) if str(multiplicity).strip() else None,
                    )
                counts = Counter(site.specie.symbol for site in molecule)
                order = ([element for element in ("C", "H") if element in counts]
                         + sorted(set(counts) - {"C", "H"})) if "C" in counts else sorted(counts)
                formula = "".join(element + (str(counts[element]) if counts[element] != 1 else "") for element in order)
                identity = {**source["identity"], "formula": formula,
                            "source_file_identity": source.get("source_file_identity")}
                events.put(("parsed_molecule", (revision, key, molecule, source)))
                try:
                    from .drawing_chemistry import drawing_from_resolved
                    drawing = drawing_from_resolved(molecule, source)
                    events.put(("source_drawing", (revision, key, drawing)))
                except ValueError as drawing_error:
                    events.put(("source_drawing", (revision, key, str(drawing_error))))
                events.put(("identity_preview", (revision, key, identity, None)))
            except Exception as error:
                events.put(("identity_preview", (revision, key, None, str(error))))

        self._identity_worker = threading.Thread(target=resolve_identity, daemon=True, name="adsorption-identity")
        self._identity_worker.start()

    def _accept_identity_preview(self, revision, key, identity, error):
        if revision != self._identity_revision or key != self._identity_key() or self._closing:
            return
        self._identity_ready_key = key if error is None else None
        self._generation_identity = None if error else identity
        self._identity_error = error
        self._confirmed_molecule_file = identity.get("source_file_identity") if identity else None
        if error:
            self.identity_text.set(f"分子身份解析失败：{error}")
            self.input_identity.set(f"未能识别：{error}")
            self._show_missing_molecule()
        else:
            if identity.get("sdf_anchors") and self.values["anchors"].get() == "heavy":
                self.values["anchors"].set(",".join(map(str, identity["sdf_anchors"])))
            self._update_identity(identity, input_preview=True)
            self.preview_molecule_input(show=False)
        self._update_molecule_action()
        self._update_generation_inputs()
        self._refresh_start_state()

    def _can_start_generation(self):
        if not self._can_accept_drop():
            return False
        if self._molecule_editor.saving:
            self.status.set("正在从绘图生成三维吸附物，请等待完成。")
            return False
        editor = self._molecule_editor
        if editor._ketcher.epoch == editor._input_epoch and editor._ketcher.unreviewed:
            self.show_drawing()
            self.status.set("当前二维绘图尚未同步。请修正绘图，等待三维更新后再生成。")
            return False
        issue = self._molecule_issue()
        if issue or not self.values["adsorbate"].get().strip():
            self._show_generation_molecule()
            self.status.set(issue or "请先输入吸附物或使用绘图生成三维分子。")
            return False
        if self.resolver_callback is not None and self._identity_ready_key != self._identity_key():
            self.status.set("请等待当前输入的分子身份解析完成，再核对物种后开始。")
            return False
        return True

    def start(self):
        if not self._can_start_generation():
            return
        try:
            config = self.collect_config()
        except InputError as exc:
            self.status.set(str(exc))
            widget = self._entries.get(exc.field)
            if widget:
                self.return_to_generation_setting(exc.field)
                self.status.set(str(exc))
            return
        state, message = self._surface_generation_state()
        if state != "ready":
            self.notebook.select(getattr(self, "site_tab", self.basic_tab))
            self.status.set(message)
            if state == "pending":
                self._queue_surface_preview(show=False)
            return
        try:
            from .workflow import validate_runtime
            validate_runtime(config)
        except ValueError as error:
            self.status.set(str(error))
            self.return_to_generation_setting("backend_enabled")
            messagebox.showerror("流程组件未准备好", str(error), parent=self.root)
            return
        self._begin_task(config)

    def start_curation(self):
        if getattr(self, "_queue_running", False):
            return
        """精简源目录中的已有构型；不读取或改写基础设置的 POSCAR。"""
        if self.running or self._selection_busy or self._closing:
            return
        source = filedialog.askdirectory(parent=self.root, title="选择已有结果目录（含 metadata.json）", mustexist=True)
        if not source:
            return
        source = Path(source).expanduser().resolve()
        if not (source / "metadata.json").is_file():
            messagebox.showerror("结果目录不完整", "请选择包含 metadata.json 的结果目录。", parent=self.root)
            return
        try:
            tolerance = _similarity_tolerance(self.values["similarity_tol"].get())
            if tolerance == 0:
                raise InputError("similarity_tol", "精简已有结果需要大于 0 的近似精简容差，例如 0.20 Å。")
        except InputError as exc:
            self.status.set(str(exc))
            self.notebook.select(self.enumeration_tab)
            self._entries["similarity_tol"].focus_set()
            self._entries["similarity_tol"].selection_range(0, "end")
            messagebox.showerror("请检查输入", str(exc), parent=self.root)
            return
        self._begin_task({"source": str(source), "tolerance": tolerance}, curation=True)

    def open_existing(self):
        if self.running or self._selection_busy or self._closing:
            return
        directory = filedialog.askdirectory(parent=self.root, title="打开已有结果目录（含 metadata.json 与 manifest.csv）", mustexist=True)
        if directory:
            self._save_browser_state()
            self._cancel_browser_save()
            self._run_selection_task("open", lambda: load_run(directory))

    def compare_pose(self, *, source_directory=None):
        if not self.result or not self._can_accept_drop():
            return
        previous = self.result
        pose = self._run_metadata.get("pose_comparison")
        selection = None
        if pose:
            from .pose_versions import load_pose_source
            source = pose["source"]

            def work():
                return load_pose_source(source, source_directory)

            kind = "pose_source"
        else:
            if self._current_index is None:
                self.status.set("请先选中纯金属表面上的单 CO 初态。")
                return
            root = self.result["output"]
            # Use the displayed round's research goal, even if a newer round exists.
            filename = self._result_rows[self._current_index]["file"]
            row = dict(self._visible_result_records[filename])
            selection = (filename, self.refinement_filter.get())
            folder = filedialog.askdirectory(
                parent=self.root, mustexist=True,
                title=f"为 #{row.get('candidate_id', '')} 新建对照目录 · 纯金属上中性 CO 的 C 端吸附（实验）")
            if not folder or previous is not self.result or not self._can_accept_drop():
                return
            destination = Path(folder) / f"CO_pose_{uuid.uuid4().hex[:12]}"

            def work():
                from .pose_versions import create_pose_comparison
                return create_pose_comparison(root, row, destination)

            kind = "pose"
        self._pose_request = (previous, selection)
        self._run_selection_task(kind, work)

    def _run_selection_task(self, kind, callback):
        self._selection_busy = True
        self._selection_operation = kind
        self._refresh_start_state()
        self._update_selection_actions()
        self.reopen_button.configure(state="disabled")
        self.curate_button.configure(state="disabled")
        if kind == "backend":
            self.cancel_button.configure(state="normal")
            self._workflow_page_changed()
        output = self.result["output"] if kind == "backend" else None
        self.status.set({"open": "正在读取已有结果…", "restore": "正在恢复上次浏览的结果…",
                         "pose": "正在检查 CO 局部环境与位姿…", "pose_source": "正在核对原结果…",
                         "export": "正在导出勾选的 POSCAR…", "excel": "正在重试 Excel 导出；核心结果可继续浏览。",
                         "supplement": "正在从当前筛选补选几何初态…",
                         "backend": "正在后处理。已有几何候选可继续浏览与勾选。"}[kind])

        def run():
            try:
                value = callback()
                if output is not None:
                    value = load_run(output)
                self.events.put(("selection_task", (kind, value, None)))
            except Exception as error:
                self.events.put(("selection_task", (kind, None, str(error))))
        self._selection_worker = threading.Thread(target=run, daemon=True, name=f"adsorption-results-{kind}")
        self._selection_worker.start()

    def _selection_task_done(self, kind, value, error):
        self._selection_busy = False
        self._set_running(self.running)
        switching_pose = kind in {"pose", "pose_source"}
        if switching_pose:
            previous, selection = self._pose_request
            self._pose_request = None
            if kind == "pose_source" and value is None and not error:
                if self._closing:
                    self._maybe_finish_close()
                elif previous is self.result and self._can_accept_drop():
                    self.status.set("原任务目录不在原位置。可选择新位置核验，或取消并继续使用当前位姿对照。")
                    directory = filedialog.askdirectory(
                        parent=self.root, mustexist=True, title="找不到原任务 · 请选择移动后的原生成结果目录，取消可继续浏览")
                    if directory and previous is self.result and self._can_accept_drop():
                        self.compare_pose(source_directory=directory)
                return
            current = None if self._current_index is None else (
                self._result_rows[self._current_index]["file"], self.refinement_filter.get())
            if not error and (previous is not self.result or selection and selection != current):
                message = f"当前浏览对象已变化，保留当前视图。可单独打开 {value[0]['output']}"
                self.status.set(message)
                self._append_log(message)
                if self._closing:
                    self._maybe_finish_close()
                return
            if not error:
                self._cancel_browser_save()
                if not self._save_browser_state():
                    error = f"未能保存当前勾选和备注，已保留当前视图。可单独打开 {value[0]['output']}"
        if error:
            self.status.set(f"结果操作失败：{error}")
            self._append_log(f"{kind}: {error}")
            if not self._closing and kind == "backend":
                self._show_recovery_actions({}, f"已有几何候选可浏览和导出。{error}")
            elif not self._closing and kind != "restore":
                messagebox.showerror("结果操作失败", error, parent=self.root)
        elif kind in {"open", "restore", "pose", "pose_source"}:
            result, rows, metadata = value
            pose = metadata.get("pose_comparison")
            self._task_kind = "pose" if kind == "pose" else "reopen" if kind == "open" else "restore"
            self._run_metadata = metadata
            if metadata.get("identity") and kind == "open" and not pose:
                self._update_identity(metadata["identity"])
            self._finished(result, rows, False, browser_saved=switching_pose)
            if kind != "restore":
                self.notebook.select(self.results_tab)
            missing = result.get("missing_files", [])
            self.status.set(f"已打开结果：{len(rows):,} 个构型，{len(missing):,} 个文件缺失。" if missing else f"已打开结果：{len(rows):,} 个构型。")
            if pose and not missing:
                if metadata.get("exported_selection"):
                    self.status.set(f"已打开导出的位姿子集，共 {len(rows)} 份。原对照的判据见左下方。")
                elif self._reference_window is not None:
                    self.status.set("拖动任一视图同步比较，空格勾选要导出的版本。")
                elif len(rows) == 1:
                    self.status.set(f"当前对照仅含「{_pose_label(rows[0].get('pose_variant'))}」。各项原因见左下方。")
            if metadata.get("report_error"):
                self._append_log(f"Excel 导出未完成：{metadata['report_error']}；可点击重试 Excel 导出。")
        elif kind == "export":
            self.status.set(f"已导出 {value['count']:,} 个 POSCAR：{value['output']}")
            self._append_log(f"勾选导出：{value['output']}；文件及哈希见 selection.json。")
        elif kind == "supplement":
            self._finish_supplement(*value)
        elif kind == "excel":
            if self.result:
                self.result.update(value)
            self.open_manifest_button.configure(state="normal")
            if value.get("xlsx"):
                self.status.set("Excel 导出完成。")
            else:
                self.status.set("Excel 导出未完成，CSV 与核心元数据已保存；具体原因见日志。")
                try:
                    metadata = json.loads(Path(value["metadata"]).read_text(encoding="utf-8"))
                    self._append_log(metadata.get("report_error", "未提供导出错误"))
                except (OSError, ValueError):
                    pass
        elif kind == "backend":
            self._cancel_browser_save()
            self._save_browser_state()
            result, rows, metadata = value
            self._run_metadata = metadata
            self._task_kind = "refresh"
            self._finished(result, rows, False)
        self._update_selection_actions()
        if self._closing:
            self._maybe_finish_close()

    def _export_rows(self):
        return checked_rows(self._result_rows, self.result, self._checked_files, self._checked_sources, self._notes)

    def _supplement_scope(self):
        visible = self._visible_rows()
        return (self.result["output"], self._result_visibility_cache[0], frozenset(self._checked_files),
                self._checked_sources.copy(), tuple(self._result_rows[i]["file"] for i in visible))

    def supplement_checked(self, limit=None):
        if not self.result or self.running or self._selection_busy or self._closing:
            return
        if limit is None:
            from tkinter.simpledialog import askinteger
            n = len(self._checked_files)
            limit = askinteger("按几何覆盖补选初态", f"总名额（含已勾选的 {n} 个，含隐藏项）\n"
                               "只从当前筛选的初态中补选，不足留空。可撤销，未使用模型能量。",
                               parent=self.root, minvalue=max(1, n), initialvalue=max(3, n))
            if limit is None:
                return
        try:
            locked = self._export_rows()
        except ValueError as error:
            self.status.set(str(error))
            return
        scope = self._supplement_scope()
        visible = [self._visible_result_records[name] for name in scope[-1]]
        missing = tuple(self.result.get("missing_files", ()))

        def work():
            from .selection_groups import supplement_initial
            return scope, limit, supplement_initial(visible, locked, limit, missing=missing)

        self._run_selection_task("supplement", work)

    def _finish_supplement(self, scope, limit, added):
        if self._closing or not self.result:
            return
        if scope != self._supplement_scope():
            self.status.set("筛选或勾选已变化，已忽略本次补选。")
            return
        if added:
            self._remember_selection()
            files = {r["file"] for r in added}
            self._check_result_files(files)
            if not files <= self._checked_files:
                return
            self._show_page(self._page)
            self._queue_browser_save()
        names = " ".join(f"#{r['candidate_id']}" for r in added[:10])
        count = len(self._checked_files)
        self.status.set(f"按几何覆盖补选 {len(added)} 个 {names}，合计 {count}/{limit}，空缺 {limit-count}。")

    def preview_export(self):
        if not self.result or self.running or self._selection_busy:
            return
        try:
            preview = export_preview(self.result["output"], self._export_rows())
        except (OSError, ValueError) as error:
            self.status.set(str(error))
            return
        frame = self._result_analysis("POSCAR 导出预览")
        from tkinter import font
        from .guided_setup import _wrap
        verification = (f"未登记散列 {preview['unregistered_digest_count']} 个。"
                        if preview["unregistered_digest_count"] else "已核对源文件散列。")
        summary = (f"{self.selection_text.get()}。含非平衡扰动 {preview['non_equilibrium_count']} 个。"
                   f"周期副本短接触 {preview['self_image_warning_count']} 个。{verification}{preview['conflict']}")
        if "pose_advice" in preview:
            summary += "\n" + preview["pose_advice"]
        _wrap(ttk.Label(frame, text=summary, wraplength=260)).pack(fill="x", pady=(0, 6))
        table_font = font.nametofont("TkDefaultFont", root=self.root)
        rounds = {row["selection_refinement_id"] or "生成任务" for row in preview["candidates"][:100]}
        width = max(100, max(map(table_font.measure, rounds), default=0) + 24)
        columns = (("id", "编号", 50), ("state", "结构状态", 100), ("task", "交接用途", 90),
                   ("image", "最近自像", 170), ("round", "勾选轮次", width),
                   ("note", "备注", 160), ("file", "源文件（预览前100项）", 210))
        listing = ttk.Treeview(frame, columns=tuple(key for key, _, _ in columns), show="headings", height=8)
        for key, title, width in columns:
            listing.heading(key, text=title)
            listing.column(key, width=width, minwidth=width)
        for row in preview["candidates"][:100]:
            use = "训练单点" if row["research_goal"] == "training_data" else "结构优化"
            image = row["closest_self_image"]
            distance = f"{float(image['distance']):.4f} Å" if image else "未记录"
            if "periodic_image_close_contact" in (row["flags"] or []):
                distance += " · 短接触"
            listing.insert("", "end", values=(row["candidate_id"], _pose_label(row.get("pose_variant")) or status_label(row["structure_state"]), use,
                                             distance, row["selection_refinement_id"] or "生成任务",
                                             row["user_note"], row["source_file"]))
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=listing.xview)
        horizontal.pack(side="bottom", fill="x")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=listing.yview)
        vertical.pack(side="right", fill="y")
        listing.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        listing.pack(fill="both", expand=True)

    def export_checked(self):
        if not self.result or self.running or self._selection_busy:
            return
        try:
            rows = self._export_rows()
        except ValueError as error:
            self.status.set(str(error))
            return
        if not rows:
            return
        if conflict := selection_conflict(rows):
            self.status.set(conflict)
            return
        use = "训练单点" if rows[0]["research_goal"] == "training_data" else "结构优化"
        destination = filedialog.askdirectory(parent=self.root, title=f"选择导出根目录（{len(rows)} 个 POSCAR，{use}）", mustexist=True)
        if destination:
            output = self.result["output"]
            self._save_browser_state()
            layout = "directories" if self.export_layout.get() == "独立目录 / POSCAR" else "flat"
            self._run_selection_task("export", lambda: export_selected(output, rows, destination, layout=layout))

    def retry_excel(self):
        if not self.result or self.running or self._selection_busy:
            return
        from .reporting import retry_xlsx_export
        output = self.result["output"]
        self._run_selection_task("excel", lambda: retry_xlsx_export(output))

    def retry_backend(self):
        if not self.result or self.running or self._selection_busy:
            return
        try:
            from .workflow_controls import from_values
            backend = from_values(self._settings_snapshot())
            if backend is None or not backend.get("postprocess", True):
                raise ValueError("请在流程设置中启用 SOAP 后处理，并按需加载本地模型配置。")
            self._save_browser_state()
            output = self.result["output"]
            from .refinement import refine_result
            def work():
                return refine_result(output, backend, cancel_event=self.cancel_event,
                                     log=lambda text: self.events.put(("log", text)))
            self.cancel_event.clear()
            self._run_selection_task("backend", work)
        except (OSError, ValueError) as error:
            self.return_to_generation_setting("model_enabled")
            self.status.set(str(error))

    def resume_backend(self):
        if not self.result or self.running or self._selection_busy:
            return
        round_info = self._recovery_round()
        if not round_info.get("resumable"):
            return
        from .staged_screening import resume_result
        self._save_browser_state()
        output = self.result["output"]
        self.cancel_event.clear()
        def work():
            return resume_result(output, source_round=round_info["manifest"], cancel_event=self.cancel_event,
                                 log=lambda text: self.events.put(("log", text)))
        self._run_selection_task("backend", work)

    def reselect_backend(self):
        if not self.result or self.running or self._selection_busy:
            return
        from .single_point import reselect_result
        self._save_browser_state()
        output = self.result["output"]
        selected = self.refinement_filter.get()
        source = None if selected == "所有轮次" else selected
        self.cancel_event.clear()
        def work():
            return reselect_result(output, source_round=source, cancel_event=self.cancel_event,
                                   log=lambda text:self.events.put(("log",text)))
        self._run_selection_task("backend", work)

    def _update_selection_actions(self):
        count = len(self._checked_files)
        visible = self._visible_rows()
        checked_visible = sum(str(self._result_rows[index].get("file")) in self._checked_files for index in visible)
        self.selection_text.set(selection_counts(count, checked_visible))
        self.check_visible_button.configure(text=f"勾选当前筛选的 {len(visible):,} 个")
        available = bool(self.result) and not self.running and not self._selection_busy and not self._closing
        pose = self._run_metadata.get("pose_comparison")
        if pose or self._run_metadata.get("formula") == "CO":
            self.pose_button.configure(text="返回原结果" if pose else "CO 位姿对照…",
                                       state="normal" if available else "disabled")
            self.pose_button.grid()
        else:
            self.pose_button.grid_remove()
        self.reselect_button.configure(state="normal" if available else "disabled")
        self.retry_backend_button.configure(state="normal" if available else "disabled")
        self.recovery_button.configure(state="disabled" if self.running or self._selection_busy else "normal")
        self.export_selected_button.configure(state="normal" if available and count else "disabled")
        self.export_selected_button.configure(text=f"导出已勾选的 {count:,} 个")
        self.retry_excel_button.configure(state="normal" if available and not (self.result or {}).get("xlsx") else "disabled")

    def _cancel_browser_save(self):
        if self._browser_save_id is not None:
            self.root.after_cancel(self._browser_save_id)
            self._browser_save_id = None

    def _queue_browser_save(self):
        if self._closing:
            return
        self._cancel_browser_save()
        self._browser_save_id = self.root.after(300, self._save_browser_state)

    def _save_browser_state(self):
        self._browser_save_id = None
        if not self.result:
            return
        current = self._result_rows[self._current_index]["file"] if self._current_index is not None and self._current_index < len(self._result_rows) else None
        table_state = self._table_state()
        try:
            save_browser_state(self.result["output"], self._checked_files, current,
                               checked_sources=self._checked_sources,
                               page=self._page, mode_filter=self.mode_filter.get(),
                               environment_filter=self.environment_filter.get(),
                               side_filter=self.side_filter.get(), element_filter=self.element_filter.get(),
                               hypothesis_filter=self.hypothesis_filter.get(),
                               flag_filter=self.flag_filter.get(), notes=self._notes,
                               favorite_files=sorted(self._favorite_files), favorites_only=self.favorites_only.get(),
                               group_filter=self.group_filter.get(), comparison_open=self._reference_window is not None,
                               category_filter=self.category_filter.get(),
                               result_view=next((key for key, label in VIEWS.items() if label == self.result_view.get()), "all"),
                               refinement_filter=None if self.refinement_filter.get() == "所有轮次" else self.refinement_filter.get(),
                               preview_state=self.embedded_preview.get_state(),
                               reference_file=self._result_rows[self._reference_index]["file"] if self._reference_index is not None else None,
                               scroll_fraction=self.tree.yview()[0], **table_state)
            return True
        except (OSError, ValueError) as error:
            self._append_log(f"浏览状态未保存：{error}")
            return False

    def _table_state(self):
        """Return the result-table choices in a JSON-safe form.

        Tk's ``displaycolumns`` can be ``#all`` or a Tcl list depending on
        the current configuration.  Normalize both forms so browser state is
        portable across Tk versions and copied result directories.
        """
        columns = tuple(str(name) for name in self.tree.cget("columns"))
        order = self._valid_column_order(self._column_order) or list(columns)
        widths = {}
        for name in columns:
            try:
                widths[name] = int(self.tree.column(name, "width"))
            except (TypeError, tk.TclError, ValueError):
                continue
        return {
            "column_order": order,
            "column_widths": widths,
            "full_columns": bool(self.full_columns.get()),
            "custom_columns": self._custom_columns,
            "sort_column": self._sort_column,
            "sort_reverse": bool(self._sort_reverse),
        }

    def _begin_task(self, config, *, curation=False, submitted_settings=None, trial_full_settings=None):
        self._save_browser_state()
        self._cancel_browser_save()
        self.recovery_bar.grid_remove()
        if not curation:
            self._submitted_settings = dict(submitted_settings or self._settings_snapshot())
            self._submitted_config = dict(config)
            for key in ("confirmed_surface_file", "confirmed_molecule_file"):
                self._submitted_config.pop(key, None)
            self._trial_full_settings = deepcopy(trial_full_settings)
        # Keep the last explicitly submitted settings available on the next
        # launch, even when generation is cancelled or produces no valid
        # candidates.  The run itself is recorded after a result directory
        # exists in ``_finished``.
        if not curation:
            try:
                self.task_store.save_defaults(self._settings_snapshot())
            except (OSError, ValueError, TypeError) as error:
                self._append_log(f"默认设置未保存：{error}")
        if self._expanded_preview:
            self.toggle_preview_size()
        self._task_kind = "curation" if curation else "generate"
        self._record_single_task("running")
        self._active_similarity_tol = config["tolerance"] if curation else config["options"].get("similarity_tol", 0)
        self.cancel_event = threading.Event()
        if not curation and self.resolver_callback is None:
            self.identity_text.set("正在解析分子身份；解析完成后先显示分子式、结构标识、电荷及自旋来源。")
        has_previous_results = bool(self.result)
        if not has_previous_results:
            self._run_metadata = {}
            self.embedded_preview.clear("正在生成构型。")
        self._set_running(True)
        self.notebook.select(self.results_tab)
        self.status.set("正在精简已有结果；可随时取消。" if curation else "正在生成；可随时取消。")
        if not has_previous_results:
            self.result_text.set("正在归组近似构型…" if curation else "正在枚举和筛选构型…")
        self.progress_text.set("正在读取已有构型…" if curation else "正在准备分子与吸附位点…")
        self.progress_bar.configure(mode="indeterminate")
        self.progress_bar.start(12)
        if not has_previous_results:
            for variable in self.stats_text.values():
                variable.set("0")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        target = self._work_curation if curation else self._work
        self.worker = threading.Thread(target=target, args=(config, self.cancel_event), daemon=True, name="adsorption-curation" if curation else "adsorption-generator")
        self.worker.start()

    def _work_curation(self, config, cancel_event):
        try:
            from .curation import curate_run
        except Exception as exc:
            self.events.put(("error", (str(exc), traceback.format_exc(), cancel_event.is_set())))
            return
        self._work(config, cancel_event, callback=curate_run)

    def _work(self, config, cancel_event, *, callback=None):
        last_progress = 0.0

        def progress(done, total, stats=None):
            nonlocal last_progress
            now = time.monotonic()
            if now - last_progress >= 0.1 or done == total:
                self.events.put(("progress", (done, total, dict(stats or {}))))
                last_progress = now

        def log(message):
            self.events.put(("log", str(message)))

        try:
            result = (callback or self.generate_callback)(**config, log=log, cancel_event=cancel_event, progress=progress)
            rows = _read_result_rows(result)
            if result.get("metadata"):
                try:
                    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
                    result["camera_surface"] = metadata.get("poscar")
                    result["camera_repeat"] = metadata.get("repeat")
                    self.events.put(("run_metadata", metadata))
                    if metadata.get("identity"):
                        self.events.put(("identity", metadata["identity"]))
                except (OSError, TypeError, ValueError):
                    pass
            self.events.put(("done", (result, rows, cancel_event.is_set())))
        except Exception as exc:
            field = "adsorbate" if isinstance(exc, MoleculeFileChanged) else None
            if isinstance(exc, SurfaceFileChanged):
                field = "poscar"
            message = str(exc)
            if isinstance(exc, OSError) and isinstance(exc.filename, (str, bytes)) and config.get("output"):
                failed = Path(os.path.realpath(os.fsdecode(exc.filename)))
                output = Path(os.path.realpath(Path(config["output"]).expanduser()))
                if failed.is_relative_to(output) or output.is_relative_to(failed):
                    field = "output"
                    if isinstance(exc, (FileExistsError, NotADirectoryError)) and output.is_relative_to(failed):
                        message = "输出路径被已有文件占用，请另选文件夹。"
            self.events.put(("error", (message, traceback.format_exc(), cancel_event.is_set(), field)))

    def _poll(self):
        latest_progress = None
        messages = []
        deadline = time.monotonic() + .008
        # Bound main-thread work and write a log burst in one Tk operation.
        for _ in range(200):
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind not in {"log", "progress"} and messages:
                self._append_logs(messages)
                messages = []
            if kind == "progress":
                latest_progress = payload
            elif kind == "log":
                messages.append(payload)
            elif kind == "surface_file_identity":
                revision, request, key = payload
                current = tuple(self.values[field].get() for field in ("poscar", "repeat", "geometry_mode"))
                if (not self._closing and revision == self._surface_preview_revision
                        and request == current and key != self._surface_validation.get("key")):
                    self._queue_surface_preview(show=False)
            elif kind == "identity":
                self._update_identity(payload)
            elif kind == "run_metadata":
                self._run_metadata = payload
            elif kind == "identity_preview":
                self._accept_identity_preview(*payload)
            elif kind == "parsed_molecule":
                revision, key, molecule, source = payload
                if revision == self._identity_revision and key == self._identity_key():
                    self._parsed_molecule = (molecule, source)
            elif kind == "source_drawing":
                revision, key, drawing = payload
                editor = self._molecule_editor
                if (revision == self._identity_revision and key == self._identity_key()
                        and key[0] != getattr(editor, "linked_source", None)):
                    if isinstance(drawing, dict):
                        editor._ketcher.sync_source(drawing)
                    else:
                        editor.status.set(f"当前三维输入无法无损转换为二维：{drawing}")
            elif kind == "components":
                revision, key, path, components = payload
                if revision == self._identity_revision and key == self._identity_key():
                    self._component_options = components
                    self._component_path = path
                    self.component_combo.configure(values=[f"{item['component']} · {item['formula']} · {item['atom_count']} 原子 · {'有限分子' if item['finite'] else '周期网络，不能选择'}" for item in components])
                    self.component_combo.set("请选择一个有限分子组分")
                    self.identity_text.set("CIF 含多个组分；请在基础设置的组分列表中选择。")
                    self.input_identity.set("文件含多个组分；请选择本次使用的有限分子。")
                    from .guided_setup import refresh_input_context
                    refresh_input_context(self)
            elif kind == "surface_check":
                self._accept_surface_check(*payload)
            elif kind == "input_preview":
                preview_kind, revision, path, metadata, status, count, copies, context = payload
                current = self._molecule_preview_revision if preview_kind == "molecule" else self._surface_preview_revision
                request_field = "_input_preview_request_surface" if preview_kind == "surface" else "_input_preview_request"
                request = getattr(self, request_field, None)
                if revision == current and request == (preview_kind, revision):
                    self._input_preview_kind = preview_kind
                    self._input_display_context = context
                    self._input_contexts[preview_kind] = context
                    self._input_surface_count, self._input_repeat_count = count, copies
                    self._sync_input_selection()
                    if preview_kind == "surface":
                        self.input_status.set(status)
                        panel = self._site_panel
                        if panel.result and panel.source_key == context.get("source_key"):
                            panel.mount_preview()
                        else:
                            self.input_preview.load(path, metadata_path=metadata, camera_key=f"surface|{context.get('source_key')}")
                    else:
                        self.molecule_status.set(status)
                        self._molecule_loaded_key = self._identity_key()
                        self.molecule_preview.load(path, metadata_path=metadata, camera_key="molecule|linked")
            elif kind == "input_preview_error":
                preview_kind, revision, message = payload
                request_field = "_input_preview_request_surface" if preview_kind == "surface" else "_input_preview_request"
                current = self._molecule_preview_revision if preview_kind == "molecule" else self._surface_preview_revision
                requested = (getattr(self, request_field, None) == (preview_kind, revision) or
                             (getattr(self, "_input_requested_kind", None) == preview_kind and
                              getattr(self, "_input_preview_request", None) == (preview_kind, revision)))
                if requested and current == revision:
                    target = getattr(self, "molecule_status", self.input_status) if preview_kind == "molecule" else self.input_status
                    target.set(message)
                    self._preview_error(message)
            elif kind == "selection_task":
                self._selection_task_done(*payload)
                if self._closing:
                    return
            elif kind == "done":
                if latest_progress is not None:
                    self._update_progress(*latest_progress)
                    latest_progress = None
                self._finished(*payload)
                if self._closing:
                    return
            elif kind == "error":
                latest_progress = None
                self._failed(*payload)
                if self._closing:
                    return
            if time.monotonic() >= deadline:
                break
        if messages:
            self._append_logs(messages)
        if latest_progress is not None:
            self._update_progress(*latest_progress)
        if not self._closing and hasattr(self, "_surface_validation"):
            self._queue_surface_watch()
        self._poll_id = self.root.after(100, self._poll)

    def _append_log(self, message):
        self._append_logs([message])

    def _append_logs(self, messages):
        for message in reversed(messages):
            if message.startswith(("分子身份：", "分子解析：")):
                self.identity_text.set(message.strip())
                break
        self.log_text.configure(state="normal")
        self.log_text.insert("end", "".join(message.rstrip() + "\n" for message in messages))
        # 界面保留最近日志以控制内存；运行参数和筛选统计由 metadata 记录。
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > 3000:
            self.log_text.delete("1.0", f"{lines - 3000}.0")
        self.log_text.configure(state="disabled")
        self._log_tail_pending = True
        if self.log_text.winfo_ismapped():
            self._show_log_tail()

    def _show_log_tail(self, _event=None):
        if getattr(self, "_log_tail_pending", False) and not self._closing:
            self.log_text.see("end")
            self._log_tail_pending = False

    def _update_identity(self, identity, *, input_preview=False):
        # History and worker events belong to a result. Only the current
        # resolver response may update the identity beside the editable input.
        update_input = input_preview or self.resolver_callback is None
        if not isinstance(identity, dict):
            self.identity_text.set(str(identity))
            if update_input:
                self.input_identity.set(str(identity))
            return

        def first(*keys):
            return next((identity[key] for key in keys if identity.get(key) is not None), None)

        formula = first("formula", "molecular_formula") or "未记录"
        structure = first("canonical_smiles", "smiles", "inchi", "structure_identifier") or "未记录"
        charge = first("molecular_charge", "charge")
        multiplicity = first("molecular_multiplicity", "multiplicity", "spin_multiplicity")
        source = first("multiplicity_source", "spin_source", "source") or "未记录"
        hydrogen = first("hydrogen_count")
        anchors = f"\nSDF 锚点 {identity['sdf_anchors']}" if identity.get("sdf_anchors") else ""
        warning = "\n指定电荷与分子图形式电荷不同，请核对电子态。" if identity.get("graph_charge_differs_from_requested_state") else ""
        if update_input:
            self.input_identity.set(f"已识别：{formula}\n电荷 {charge if charge is not None else '未知'} · 多重度 {multiplicity if multiplicity is not None else '未知'} · 氢数 {hydrogen if hydrogen is not None else '未知'}{anchors}{warning}")
        self.identity_text.set(f"分子身份：{formula}；结构={structure}；氢数={hydrogen if hydrogen is not None else '未知'}；电荷={charge if charge is not None else '未知'}；多重度={multiplicity if multiplicity is not None else '未知'}；来源={source}")

    def _update_progress(self, done, total, stats):
        if stats.get("identity"):
            self._update_identity(stats["identity"])
        # The counters describe the catalog still open in the results workspace.
        if not self.running or not self.result:
            for key, _label in STAT_LABELS:
                if key in stats or not self.running:
                    self.stats_text[key].set(f"{int(stats.get(key, 0)):,}")
        stage = stats.get("stage")
        prefix = f"{stage} · " if stage else ""
        if total and total > 0:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="determinate", maximum=total, value=min(done, total))
            self.progress_text.set(f"{prefix}已采样 {int(done):,} / {int(total):,} 个原始起点（{min(done / total, 1):.1%}）")
        else:
            self.progress_text.set(f"{prefix}{stats.get('stage_detail') or f'已处理 {int(done):,} 个起点'}")

    def _finished(self, result, rows, cancelled, *, browser_saved=False):
        if not browser_saved and self.result and self.result.get("output") != result.get("output"):
            self._cancel_browser_save()
            self._save_browser_state()
        self._close_reference_window(preserve_camera=False)
        self.hide_result_analysis()
        self.progress_bar.stop()
        self.progress_bar.configure(mode="determinate")
        self._set_running(False)
        self.result = result
        self._result_rows = rows
        if not getattr(self, "_run_metadata", None) and result.get("metadata"):
            try:
                self._run_metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._run_metadata = {}
        pose = self._run_metadata.get("pose_comparison")
        if pose:
            # Comparison runs describe a parent and its alternatives, not new input settings.
            self._run_settings_snapshot = None
        elif self._task_kind in {"reopen", "restore", "curation"}:
            restored = self._load_run_settings(result, self._run_metadata)
            if restored is None:
                self._run_settings_snapshot = None
            elif self._task_kind == "reopen":
                self._molecule_editor.supersede_save()
                self._apply_settings(restored)
                self._run_settings_snapshot = self._settings_snapshot()
                self._settings_baseline = dict(self._run_settings_snapshot)
            else:
                self._run_settings_snapshot = _displayed_settings(restored, self.values, self.site_values, self.binding_values)
        elif self._task_kind == "generate":
            self._run_settings_snapshot = dict(getattr(self, "_submitted_settings", self._settings_snapshot()))
            self._settings_baseline = dict(self._run_settings_snapshot)
            try:
                atomic_json(Path(result["output"]) / "task_settings.json", {
                    "schema_version": TASK_SETTINGS_VERSION,
                    "settings": self._run_settings_snapshot,
                    "effective_config": getattr(self, "_submitted_config", {}),
                    "trial_full_settings": getattr(self, "_trial_full_settings", None),
                })
            except (OSError, ValueError, TypeError) as error:
                self._append_log(f"任务设置未保存：{error}；核心结果仍可浏览。")
        self._update_result_settings_notice(self._settings_snapshot())
        # A new comparison must not inherit choices from an identical read-only run.
        state = {} if self._task_kind == "pose" else load_browser_state(result["output"])
        if pose and not state.get("saved_utc"):
            original = next((row["file"] for row in rows if row.get("pose_variant") == "original"), None)
            alternative = next((row["file"] for row in rows if row.get("pose_variant") and row["file"] != original), None)
            if original and alternative:
                state.update(reference_file=original, current_file=alternative, comparison_open=True)
        if state.get("state_storage"):
            self._append_log(f"浏览状态保存在个人目录：{state['state_storage']}")
        self._checked_files = set(state.get("checked_files", []))
        self._checked_sources = dict(state.get("checked_sources", {}))
        self._favorite_files = set(state.get("favorite_files", []))
        self.favorites_only.set(bool(state.get("favorites_only")))
        self.group_filter.set(state.get("group_filter", ""))
        self._notes = browser_notes(rows, state, self._run_metadata)
        self._selection_undo.clear()
        self._selection_redo.clear()
        self.full_columns.set(bool(state.get("full_columns", False)))
        self._sort_column = state.get("sort_column") if state.get("sort_column") in self.tree.cget("columns") else None
        self._sort_reverse = bool(state.get("sort_reverse", False))
        self._column_order = self._valid_column_order(state.get("column_order"))
        custom = state.get("custom_columns")
        self._custom_columns = [name for name in custom if name in self.tree.cget("columns")] if isinstance(custom, list) else None
        self._restore_table_state(state)
        # ``browse_state.json`` stores the user's last table ordering, not
        # merely the heading indicator.  Reapply it before rebuilding the
        # visible page so reopening a result directory presents the same row
        # order that was visible when it was closed.  Keep the persisted
        # direction unchanged; calling ``sort_results`` would toggle it.
        if self._sort_column:
            self._sort_result_rows(self._sort_column, reverse=self._sort_reverse)
        # Use the now-sorted list so the reference index continues to point
        # at the same candidate after restoring a saved table ordering.
        self._reference_index = next((index for index, row in enumerate(self._result_rows)
                                      if row.get("file") == state.get("reference_file")), None)
        if state.get("preview_state"):
            self.embedded_preview.restore_state(state["preview_state"])
        self._current_index = None
        saved_view = state.get("result_view", result.get("default_view", "all"))
        self.result_view.set(VIEWS.get(saved_view, VIEWS["all"]))
        rounds = result.get("refinement_runs", [])
        choices = ("所有轮次", *(r["id"] for r in rounds))
        self.round_combo.configure(values=choices)
        chosen = state.get("refinement_filter")
        self.refinement_filter.set(chosen if chosen in choices else "所有轮次")
        active = next((r for r in rounds if r["id"] == result.get("active_refinement")), None)
        self.backend_status_text.set("\n".join([*screening_summary(result, rows), *result.get("catalog_warnings", [])]))
        if rounds:
            self.catalog_bar.grid()
        else:
            self.catalog_bar.grid_remove()
        if self.backend_status_text.get():
            self._append_log(self.backend_status_text.get())
        self._refresh_result_filters()
        for variable, field, widget in ((self.mode_filter, "mode_filter", self.mode_combo),
                                         (self.environment_filter, "environment_filter", self.environment_combo)):
            if state.get(field) in widget.cget("values"):
                variable.set(state[field])
        for variable, field in ((self.side_filter, "side_filter"), (self.element_filter, "element_filter"), (self.flag_filter, "flag_filter")):
            variable.set(state.get(field, "" if field == "element_filter" else "全部"))
        self.category_filter.set(state.get("category_filter", "全部类别"))
        self.hypothesis_filter.set(state.get("hypothesis_filter", ""))
        stats = result.get("stats") or {}
        self._update_progress(stats.get("attempted", 0), stats.get("estimated_total", 0), stats)
        task_status = task_result_status(result, cancelled=cancelled)
        cancelled = task_status == "cancelled"
        self._record_single_task(task_status, result=result)
        count = len(result.get("files", []))
        if cancelled:
            self.status.set(f"已取消，保留 {count:,} 个构型。")
            self.progress_text.set(f"已取消 · 保留 {count:,} 个构型")
        elif stats.get("status") == "fit_budget_exhausted":
            self.status.set(f"内部拟合预算已用完；保留 {count:,} 个有效构型，可浏览、导出或调整预算重跑。")
            self.progress_text.set(f"内部拟合预算用尽 · 保留 {count:,} 个构型")
        elif stats.get("status") == "no_valid_candidates":
            reasons = [(label, int(stats.get(key, 0))) for key, label in STAT_LABELS
                       if key in {"collision", "periodic_collision", "below_surface", "outside_cell", "invalid"}
                       and int(stats.get(key, 0))]
            reason_text = "、".join(f"{label} {count:,}" for label, count in reasons) or "未记录筛选原因"
            self.status.set(f"无通过筛选的构型（{reason_text}）；可调整结合方式、接触距离或采样设置后重试。")
            self.progress_text.set(f"筛选结束 · 无通过筛选的构型 · {reason_text}")
        elif self._task_kind == "curation":
            grouped = int(stats.get("similarity", 0))
            self.status.set(f"精简完成，保留 {count:,} 个代表构型（近似归组 {grouped:,} 个）。")
            self.progress_text.set(f"精简完成 · {count:,} 个代表构型 · 近似归组 {grouped:,} 个")
        elif self._active_similarity_tol > 0:
            self.status.set(f"生成完成，保留 {count:,} 个构型；近似归组记录保留在结果中。")
            self.progress_text.set(f"已完成 · 保留 {count:,} 个构型 · 近似仅归组")
        else:
            self.status.set(f"生成完成，保留 {count:,} 个构型。")
            self.progress_text.set(f"已完成 · 保留 {count:,} 个构型")
        if active and not cancelled and active.get("recommended_count"):
            self.progress_text.set(f"推荐 {active['recommended_count']} 个 · 候选库 {stats.get('accepted', count):,} 个")
        if pose:
            # A manual subset can omit the original without changing the advice.
            exported = self._run_metadata.get("exported_selection")
            context = f"已导出 {count} 份 · 原对照：" if exported else ""
            manual = "" if exported else " · 请手动勾选"
            self.progress_text.set(f"CO 位姿实验 · {context}{_pose_advice(pose)}{manual} · 能量与力待标注")
        if not cancelled:
            self.progress_bar.configure(maximum=100, value=100)
        self.result_text.set(f"输出目录：{result.get('output', '')}")
        self.open_output_button.configure(state="normal")
        self.open_manifest_button.configure(state="normal" if result.get("xlsx") or result.get("csv") else "disabled")
        current_file = state.get("current_file")
        current = next((index for index, row in enumerate(rows) if row.get("file") == current_file), None)
        self._show_page(int(state.get("page", 0)), preferred_index=current)
        if (not self._closing and state.get("comparison_open") and self._reference_index is not None
                and self._current_index is not None):
            if pose and self._preview_after_id is not None:
                # Bind both views to this surface, not the previous run's pending camera.
                self.root.after_cancel(self._preview_after_id)
                self._load_selected_preview()
            self.show_reference()
        if state.get("scroll_fraction") is not None:
            self.tree.yview_moveto(float(state["scroll_fraction"]))
        self._update_selection_actions()
        if self._task_kind == "generate" and result.get("output"):
            # A normal run is only added to recent history once its core
            # result has been written.  Reopening an old run must not reorder
            # history or overwrite the settings that produced it.
            self._remember_current_settings()
            if getattr(self, "_trial_full_settings", None):
                self.status.set(self.status.get() + " 本次为小规模试跑；可恢复完整设置再生成。")
        if active:
            self.status.set(f"推荐 {active.get('recommended_count', 0)} 个；候选库 {stats.get('accepted', 0):,} 个。" + screening_summary(result, rows)[1])
        if self._show_result_recovery():
            self.status.set("后处理未完成。已有几何候选可浏览和导出。")
            self.progress_text.set(f"后处理未完成 · 已保留 {stats.get('accepted', count):,} 个几何候选")
        if self._closing:
            self._maybe_finish_close()

    def _load_run_settings(self, result, metadata):
        """Restore a run's own inputs without borrowing another task's atom ids."""
        self._trial_full_settings = None
        local = Path(result["output"]) / "task_settings.json"
        recorded = None
        if local.is_file():
            try:
                value = json.loads(local.read_text(encoding="utf-8"))
                if (isinstance(value, dict) and value.get("schema_version") == TASK_SETTINGS_VERSION
                        and isinstance(value.get("settings"), dict)):
                    recorded = value["settings"]
                    full = value.get("trial_full_settings")
                    self._trial_full_settings = ({**full, **_experiment_settings(full), "distance_policy": resolve_distance_policy(full),
                                                  "search_strategy": resolve_search_strategy(full)}
                                                 if isinstance(full, dict) else None)
                else:
                    raise ValueError("task_settings.json 缺少 settings 字典")
            except (OSError, ValueError, TypeError) as error:
                self._append_log(f"任务设置读取失败：{error}；尝试使用核心元数据。")
        if recorded is None:
            effective = metadata.get("effective_config")
            if isinstance(effective, dict) and effective:
                recorded = dict(effective)
        if not recorded:
            self._append_log("任务缺少当前 effective_config，无法恢复设置。")
            return None
        restored = {**DEFAULTS, **recorded}
        from .workflow_controls import snapshot_goal
        restored["research_goal"] = snapshot_goal(recorded)
        from .workflow_controls import snapshot_production
        restored.update(snapshot_production(recorded))
        if "backend" not in recorded and "backend_enabled" not in recorded:
            restored["backend"] = None
        options = recorded.get("options")
        if isinstance(options, dict):
            restored.update(options)
        restored["distance_policy"] = resolve_distance_policy(recorded)
        restored["search_strategy"] = resolve_search_strategy(recorded)
        restored.pop("options", None)
        return restored

    def _failed(self, message, detail, cancelled, field=None):
        self._record_single_task("cancelled" if cancelled else "failed", error=message)
        self.progress_bar.stop()
        self.progress_bar.configure(mode="determinate", maximum=100, value=0)
        self._set_running(False)
        if field == "adsorbate" and not self._closing:
            self._input_sources.pop("adsorbate", None)
            self._input_source_changed("adsorbate")
            self._queue_identity_parse()
        if field == "poscar" and not self._closing:
            self._input_sources.pop("poscar", None)
            self._input_source_changed("poscar")
            self._queue_surface_preview()
        self._append_log(detail)
        self._show_recovery_actions({}, "" if cancelled else message, field=field)
        retained = " · 正在查看已有结果" if self.result else ""
        if cancelled:
            self.status.set("任务已取消。")
            self.progress_text.set(f"已取消{retained}")
            if not self.result:
                self.result_text.set("任务已停止；详细记录见运行日志。")
        else:
            self.status.set("生成失败，详细信息见任务日志。" if field == "output" else f"生成失败：{message}")
            self.progress_text.set(f"生成失败{retained}")
            if not self.result:
                self.result_text.set("请修正设置后重新生成。")
        if self._closing:
            self._maybe_finish_close()

    def _refresh_result_filters(self):
        modes = sorted({str(row.get("binding_mode", "") or "未标记") for row in self._result_rows})
        environments = sorted({_compact(row.get("local_environment", "")) or "未标记" for row in self._result_rows})
        self.mode_combo.configure(values=("全部", *modes))
        self.environment_combo.configure(values=("全部", *environments))
        self.mode_filter.set("全部")
        self.environment_filter.set("全部")

    def _render_result_detail(self):
        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", "end")
        self.detail_text.insert("1.0", self.result_detail.get())
        self.detail_text.configure(state="disabled")

    def _set_table_columns(self):
        columns = tuple(self.tree.cget("columns"))
        pose = self._run_metadata.get("pose_comparison")
        self.tree.heading("axis", text="实测 C→O 倾角 / °" if pose else "实测 1→2 轴角 / °")
        order = self._valid_column_order(self._column_order) or list(columns)
        if self.full_columns.get():
            displayed = tuple(order)
        elif self._custom_columns:
            displayed = tuple(name for name in self._custom_columns if name in columns)
        elif pose:
            displayed = ("checked", "candidate", "pose_variant", "distance", "mode", "axis")
        else:
            compact = ("mode", "surface", "distance", "flags")
            displayed = ("checked", "candidate", *(name for name in order if name in compact))
        if not pose:
            displayed = tuple(name for name in displayed if name != "pose_variant")
        self.tree.configure(displaycolumns=displayed)

    def _valid_column_order(self, order):
        columns = tuple(self.tree.cget("columns")) if hasattr(self, "tree") else ()
        if not isinstance(order, (list, tuple)):
            return None
        result = []
        for name in order:
            name = str(name)
            if name in columns and name not in result:
                result.append(name)
        result.extend(name for name in columns if name not in result)
        return result

    def _restore_table_state(self, state):
        widths = state.get("column_widths", {})
        if isinstance(widths, dict):
            for name, width in widths.items():
                if name not in self.tree.cget("columns"):
                    continue
                try:
                    width = int(width)
                except (TypeError, ValueError):
                    continue
                if 35 <= width <= 2000:
                    self.tree.column(name, width=width)
        self._column_order = self._valid_column_order(state.get("column_order"))
        self._set_table_columns()

    def _table_columns_changed(self):
        self._set_table_columns()
        self._queue_browser_save()

    def choose_result_columns(self):
        from .guided_setup import _wrap

        frame = getattr(self, "analysis_frame", None)
        if frame is not None and hasattr(frame, "column_listing"):
            self.notebook.select(self.results_tab)
            frame.column_listing.focus_set()
            return frame
        frame = self._result_analysis("选择与排列结果列")
        order = self._valid_column_order(self._column_order) or list(self.tree.cget("columns"))
        if not self._run_metadata.get("pose_comparison"):
            order.remove("pose_variant")
        displayed = tuple(self.tree.cget("displaycolumns"))
        if displayed == ("#all",):
            displayed = tuple(order)
        if not self.full_columns.get() and not self._custom_columns:
            order = list(displayed) + [name for name in order if name not in displayed]
        _wrap(ttk.Label(frame, text="选中要显示的列，可多选并调整顺序。", wraplength=260)).pack(fill="x", pady=(0, 4))
        tools = ttk.Frame(frame)
        tools.pack(side="bottom", fill="x", pady=(5, 0))
        listing = frame.column_listing = ttk.Treeview(frame, show="tree", selectmode="extended", height=6)
        listing.column("#0", width=150)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=listing.yview)
        scroll.pack(side="right", fill="y")
        listing.configure(yscrollcommand=scroll.set)
        listing.pack(fill="both", expand=True)
        for name in order:
            listing.insert("", "end", iid=name, text=self.tree.heading(name, "text"))
        listing.selection_set(displayed)

        def move(delta):
            selected = set(listing.selection())
            indices = [index for index, name in enumerate(order) if name in selected]
            for index in indices if delta < 0 else reversed(indices):
                other = index + delta
                if 0 <= other < len(order) and order[other] not in selected:
                    order[index], order[other] = order[other], order[index]
            listing.set_children("", *order)
            if indices:
                listing.see(next(name for name in order if name in selected))

        def save_columns(column_order, custom):
            self._column_order = column_order
            self._custom_columns = custom
            self.full_columns.set(False)
            self._table_columns_changed()
            self.hide_result_analysis()

        def apply():
            selected = set(listing.selection())
            if selected:
                save_columns(order, [name for name in order if name in selected])

        ttk.Button(tools, text="上移", command=lambda: move(-1)).pack(side="left")
        ttk.Button(tools, text="下移", command=lambda: move(1)).pack(side="left", padx=4)
        ttk.Button(tools, text="常用列", command=lambda: save_columns(None, None)).pack(side="left")
        ttk.Button(tools, text="应用", command=apply).pack(side="right")
        listing.focus_set()
        return frame

    def _sort_result_rows(self, column, *, reverse):
        """Sort manifest rows using the same visible semantics as the table."""
        fields = {
            "file": "file", "mode": "binding_mode", "side": "surface_side",
            "anchors": "anchor_indices", "contacts": "expected_contacts", "site": "site_type",
            "site_index": "site_index", "anchor": "anchor_index", "environment": "local_environment",
            "repair": "repair_of", "conformer": "conformer_id", "surface": "surface_elements",
        }
        numeric = {
            "flags": lambda row: len(_flags(row)), "score": "placement_score",
            "azimuth": "azimuth", "tilt": "tilt", "axis": visible_axis_tilt, "roll": "roll", "height": "height",
            "distance": "min_surface_distance", "candidate": "candidate_id",
        }

        def key(row):
            if column in numeric:
                value = numeric[column](row) if callable(numeric[column]) else row.get(numeric[column])
                try:
                    number = float(value)
                    if math.isfinite(number):
                        return (0, number)
                except (TypeError, ValueError):
                    pass
                return (1, "")
            value = row.get(fields.get(column, column), "")
            return (1 if value in (None, "") else 0, _compact(value).casefold())

        self._result_rows.sort(key=key, reverse=reverse)
        self._result_visibility_cache = None

    def sort_results(self, column):
        """Sort candidates by a result-table heading without losing selection."""
        if column not in self.tree.cget("columns") or not self._result_rows:
            return
        current_file = (self._result_rows[self._current_index].get("file")
                        if self._current_index is not None and self._current_index < len(self._result_rows) else None)
        reference_file = (self._result_rows[self._reference_index].get("file")
                          if self._reference_index is not None and self._reference_index < len(self._result_rows) else None)
        self._sort_reverse = not self._sort_reverse if self._sort_column == column else False
        self._sort_column = column
        self._sort_result_rows(column, reverse=self._sort_reverse)
        self._reference_index = next((index for index, row in enumerate(self._result_rows)
                                      if row.get("file") == reference_file), None)
        current = next((index for index, row in enumerate(self._result_rows)
                        if row.get("file") == current_file), None)
        self._show_page(self._page, preferred_index=current)
        self._queue_browser_save()

    def _on_column_release(self, _event=None):
        self._queue_browser_save()

    def _visible_rows(self):
        view = next((key for key, label in VIEWS.items() if label == self.result_view.get()), "all")
        refinement = self.refinement_filter.get()
        group = self.group_filter.get() if hasattr(self, "group_filter") else ""
        favorites = getattr(self, "favorites_only", None)
        favorites_only = bool(favorites and favorites.get())
        mode = self.mode_filter.get()
        environment = self.environment_filter.get()
        side = self.side_filter.get()
        element_filter = self.element_filter.get()
        flag = self.flag_filter.get()
        flag = {"周期副本短接触":"periodic_image_close_contact", "额外短接触":"additional_close_contact",
                "经刚体修复":"rigid_repair"}.get(flag, flag)
        query = self.hypothesis_filter.get().strip()
        category = self.category_filter.get() if hasattr(self, "category_filter") else "all"
        key = (id(self._result_rows), view, refinement, group, favorites_only,
               mode, environment, side, element_filter, flag, category, query)
        cached = getattr(self, "_result_visibility_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        actual_view = "all" if group and view == "groups" else view
        active = (self.result or {}).get("active_refinement")
        round_id = None if refinement == "所有轮次" else refinement
        allowed = {row["file"]: row for row in view_rows(self._result_rows, actual_view, round_id, active,
                                                         rounds=(self.result or {}).get("refinement_runs", []))}
        if group:
            allowed = {path: row for path, row in allowed.items() if self._group_id(row) == group}
        elements = set(re.findall(r"[A-Z][a-z]?", element_filter))
        indices = [index for index, row in enumerate(self._result_rows)
                   if row.get("file") in allowed
                   and (not favorites_only or row.get("file") in self._favorite_files)
                   and in_category(allowed[row["file"]], category)
                   and (not query or matches_hypothesis(allowed[row["file"]], query))
                   and (mode == "全部" or str(row.get("binding_mode", "") or "未标记") == mode)
                   and (environment == "全部" or (_compact(row.get("local_environment", "")) or "未标记") == environment)
                   and (side == "全部" or row.get("surface_side") == side)
                   and (not elements or elements.issubset(set(re.findall(r"[A-Z][a-z]?", _surface_elements(row)))))
                   and (flag == "全部" or (flag == "有标记" and bool(_flags(row))) or
                        (flag == "无标记" and not _flags(row)) or flag in _compact(_flags(row)))]
        self._result_visibility_cache = (key, indices)
        self._visible_result_records = allowed
        return indices

    @staticmethod
    def _group_id(row):
        return str(row.get("similarity_group_id") or row.get("approximate_representative") or "")

    def toggle_result_group(self):
        group = self.group_filter.get()
        if not group and self._current_index is not None:
            row = self._result_rows[self._current_index]
            group = self._group_id(getattr(self, "_visible_result_records", {}).get(row["file"], row))
            if not group:
                self.status.set("当前构型没有已记录的相似组。")
                return
            self.group_filter.set(group)
        else:
            self.group_filter.set("")
        self._filter_changed()

    def toggle_favorite(self):
        if self._current_index is None:
            return
        file = self._result_rows[self._current_index]["file"]
        self._favorite_files.symmetric_difference_update({file})
        self._result_visibility_cache = None
        if self.favorites_only.get():
            self._filter_changed()
        self._show_result_inspector()
        self._queue_browser_save()

    def _show_result_inspector(self, row=None):
        if row is None and self._current_index is not None:
            row = self._result_rows[self._current_index]
        self.group_button.configure(text="退出组筛选" if self.group_filter.get() else "查看同组")
        self.result_favorite.configure(text="取消收藏" if row and row["file"] in self._favorite_files else "收藏当前")
        if row is None:
            self.result_selection_status.set("当前筛选没有构型。")
            return
        row = getattr(self, "_visible_result_records", {}).get(row["file"], row)
        active = (self.result or {}).get("active_refinement")
        selected = self.refinement_filter.get()
        selected = active if selected == "所有轮次" else selected
        recommended = any(rec.get("refinement_id") == selected for rec in row.get("recommendations", []))
        group = row.get("similarity_group_label") or self._group_id(row) or "未归组"
        source = self._checked_sources.get(row["file"])
        checked = "已勾选" if row["file"] in self._checked_files else "未勾选"
        if source and source.get("selection_refinement_id") != selected:
            checked += (f" · 来自 {source.get('selection_refinement_id') or '生成任务'}"
                        f"\n{status_label(source.get('vasp_task'))}。如需改用本轮，请取消后重新勾选。")
        if row.get("pose_variant"):
            self.result_selection_status.set(
                f"正在查看  #{row.get('candidate_id')} · {_pose_label(row['pose_variant'])}\n"
                f"导出勾选  {checked}\n最近接触  {_nearest_summary(row)}\n"
                + "\n".join([*geometry_evidence_lines(row), _contact_summary(row)]))
            return
        self.result_selection_status.set(f"正在查看  #{row.get('display_id', row.get('candidate_id', ''))}\n"
            f"导出勾选  {checked}\n"
            f"自动推荐  {'已推荐' if recommended else '未推荐'}\n相似组  {group}\n"
            f"最近接触  {_nearest_summary(row)}\n"
            + "\n".join([*geometry_evidence_lines(row), _contact_summary(row)]))

    def clear_filters(self):
        self.category_filter.set("全部类别")
        self.hypothesis_filter.set("")
        for variable in (self.mode_filter, self.environment_filter, self.side_filter, self.flag_filter):
            variable.set("全部")
        self.element_filter.set("")
        self.group_filter.set("")
        self.favorites_only.set(False)
        self._filter_changed()

    def _filter_changed(self, _event=None):
        self._show_page(0)
        self._update_selection_actions()
        self._queue_browser_save()

    def _show_page(self, page, *, preferred_index=None):
        visible = self._visible_rows()
        pages = math.ceil(len(visible) / self.page_size)
        if preferred_index is None and self._current_index in visible:
            candidate_page = visible.index(self._current_index) // self.page_size
            if candidate_page == page:
                preferred_index = self._current_index
        if preferred_index in visible:
            page = visible.index(preferred_index) // self.page_size
        self._page = max(0, min(page, max(0, pages - 1)))
        self.tree.delete(*self.tree.get_children())
        first = self._page * self.page_size

        def number(row, field, precision=1):
            value = field(row) if callable(field) else row.get(field, "")
            if value is None or value == "":
                return ""
            try:
                numeric = float(value)
                return f"{numeric:.{precision}f}" if math.isfinite(numeric) else ""
            except (TypeError, ValueError):
                return str(value)

        for index in visible[first:first + self.page_size]:
            row = self._result_rows[index]
            filename = str(row.get("file", ""))
            anchor = str(row.get("anchor_index", ""))
            if row.get("anchor_element"):
                anchor = f"{anchor} ({row['anchor_element']})"
            self.tree.insert("", "end", iid=str(index), values=(
                Path(filename).name, row.get("binding_mode", ""), row.get("surface_side", ""), _compact(row.get("anchor_indices", "")), _contact_summary(row),
                str(len(_flags(row))), row.get("site_type", ""), row.get("site_index", ""), anchor,
                _compact(row.get("local_environment", "")), number(row, "placement_score", 3), row.get("repair_of", ""),
                row.get("conformer_id", ""), number(row, "azimuth"), number(row, "tilt"),
                number(row, visible_axis_tilt, 6 if row.get("pose_variant") else 2), number(row, "roll"),
                number(row, "height", 2), number(row, "min_surface_distance", 3),
                row.get("display_id", row.get("candidate_id", index + 1)), _surface_elements(row),
                "☑" if str(row.get("file")) in self._checked_files else "☐",
                _pose_label(row.get("pose_variant")),
            ))
        self.page_text.set(f"第 {self._page + 1 if pages else 0} / {pages} 页 · 显示 {len(visible):,} / {len(self._result_rows):,} 个")
        self.previous_button.configure(state="normal" if self._page > 0 else "disabled")
        self.next_button.configure(state="normal" if self._page + 1 < pages else "disabled")
        self.preview_button.configure(state="disabled")
        self.result_detail.set("选中构型后显示预期接触关系、标记和修复来源。")
        shown = visible[first:first + self.page_size]
        if shown and self.result:
            index = preferred_index if preferred_index in shown else shown[0]
            self.tree.selection_set(str(index))
            self.tree.focus(str(index))
            self.tree.see(str(index))
            self._selection_changed()
        elif not shown:
            self._current_index = None
            self._update_comparison()
            self.embedded_preview.clear("当前筛选没有构型。")
            self._show_result_inspector()

    def _browser_key(self, keysym):
        if keysym == "Escape":
            if self._expanded_preview:
                self.toggle_preview_size()
            return "break"
        if keysym == "space":
            self.toggle_checked()
            return "break"
        if keysym not in {"Up", "Down"}:
            return None
        visible = self._visible_rows()
        if visible:
            position = visible.index(self._current_index) if self._current_index in visible else 0
            position = max(0, min(len(visible) - 1, position + (1 if keysym == "Down" else -1)))
            index = visible[position]
            page = position // self.page_size
            if page != self._page:
                self._show_page(page, preferred_index=index)
            else:
                self.tree.selection_set(str(index))
                self.tree.focus(str(index))
                self.tree.see(str(index))
                self._selection_changed()
        return "break"

    def _table_click(self, event):
        column = self.tree.identify_column(event.x)
        displayed = tuple(self.tree.cget("displaycolumns"))
        if displayed == ("#all",):
            displayed = tuple(self.tree.cget("columns"))
        if not column or not column[1:].isdigit() or int(column[1:]) > len(displayed):
            return
        if displayed[int(column[1:]) - 1] != "checked":
            return
        item = self.tree.identify_row(event.y)
        if item:
            self.tree.selection_set(item)
            self.tree.focus(item)
            self._selection_changed()
            self.toggle_checked()
            return "break"

    def toggle_checked(self):
        if self._current_index is None or not self.result:
            return
        filename = str(self._result_rows[self._current_index]["file"])
        self._remember_selection()
        if filename in self._checked_files:
            self._checked_files.remove(filename)
            self._checked_sources.pop(filename, None)
        else:
            self._check_result_files({filename})
        item = str(self._current_index)
        if self.tree.exists(item):
            self.tree.set(item, "checked", "☑" if filename in self._checked_files else "☐")
        self._update_selection_actions()
        self._show_result_inspector()
        self._queue_browser_save()

    def _check_result_files(self, files):
        additions = set(files) - self._checked_files
        if not additions:
            return
        self._visible_rows()
        visible = self._visible_result_records
        if additions - visible.keys():
            visible = {row["file"]: row for row in self._result_rows} | visible
        selected = self.refinement_filter.get()
        rid = self.result.get("active_refinement") if selected == "所有轮次" else selected
        try:
            sources = {file: selection_source(visible[file], self.result, rid) for file in additions}
        except (ValueError, KeyError) as error:
            self.status.set(f"勾选失败，请核对结果轮次。{error}")
            return
        self._checked_sources.update(sources)
        self._checked_files.update(additions)

    def _remember_selection(self):
        self._selection_undo.append((set(self._checked_files), self._checked_sources.copy()))
        self._selection_redo.clear()
        del self._selection_undo[:-20]

    def check_visible(self, checked):
        if not self.result:
            return
        self._remember_selection()
        files = {str(self._result_rows[index]["file"]) for index in self._visible_rows()}
        if checked:
            self._check_result_files(files)
        else:
            self._checked_files.difference_update(files)
            for file in files:
                self._checked_sources.pop(file, None)
        self._show_page(self._page)
        self._update_selection_actions()
        self._queue_browser_save()

    def undo_selection(self, *, redo=False):
        before, after = (self._selection_redo, self._selection_undo) if redo else (self._selection_undo, self._selection_redo)
        if before:
            after.append((self._checked_files, self._checked_sources))
            self._checked_files, self._checked_sources = before.pop()
            self._show_page(self._page)
            self._update_selection_actions()
            self._queue_browser_save()

    def _note_changed(self, *_args):
        if not self._updating_note and self._current_index is not None:
            self._notes[str(self._result_rows[self._current_index]["file"])] = self.note_text.get()
            self._queue_browser_save()

    def _result_atom_picked(self, atom):
        self.atom_text.set(f"POSCAR #{atom.get('poscar_index', '未记录')} · 分子内 #{atom.get('molecule_index') or '—'} · {atom.get('role', '')} · 镜像 {atom.get('image', [0, 0, 0])}")
        label = f"POSCAR #{atom.get('poscar_index')} · 分子内 #{atom.get('molecule_index') or '—'} · {atom.get('role', '')} · 镜像={list(atom.get('image', (0, 0, 0)))}"
        choices = list(self.atom_combo.cget("values"))
        if label not in choices:
            choices.append(label)
            self.atom_combo.configure(values=choices)
        self.atom_combo.set(label)

    @staticmethod
    def _atom_options(row):
        """Return stable atom choices, using only recorded POSCAR mappings."""
        choices = []
        seen = set()

        def add(index, label, image=(0, 0, 0)):
            try:
                index = int(index)
                image = tuple(int(component) for component in image)
            except (TypeError, ValueError):
                return
            if index < 1 or len(image) != 3 or (index, image) in seen:
                return
            seen.add((index, image))
            suffix = "" if image == (0, 0, 0) else f" · 镜像={list(image)}"
            choices.append(f"POSCAR #{index} · {label}{suffix}")

        anchors = _structured(row.get("anchor_poscar_indices", ""))
        if anchors in (None, ""):
            anchors = row.get("anchor_poscar_index", "")
        if not isinstance(anchors, (list, tuple)):
            anchors = [anchors]
        for index in anchors:
            add(index, "分子锚点")
        contacts = _contacts(row)
        if isinstance(contacts, list):
            for contact in contacts:
                if not isinstance(contact, dict):
                    continue
                add(contact.get("molecule_poscar_index"), "分子接触端点")
                add(contact.get("surface_poscar_index"), "表面接触端点", contact.get("image", (0, 0, 0)))
        nearest = _structured(row.get("nearest_pair", ""))
        if isinstance(nearest, dict):
            add(nearest.get("molecule_poscar_index"), "全局最近分子原子")
            add(nearest.get("surface_poscar_index"), "全局最近表面原子", nearest.get("image", (0, 0, 0)))
        copy = _structured(row.get("closest_self_image"))
        if isinstance(copy, dict) and copy.get("poscar_pair"):
            i, j = copy["poscar_pair"]
            add(i, "周期近邻原子")
            add(j, "周期副本原子", copy["image"])
        return choices

    def _highlight_selected_atom(self, _event=None):
        """Highlight the POSCAR atom selected in the details combobox.

        Validate the current human-readable POSCAR atom selection before
        passing an atom index and optional periodic image to the renderer.
        """
        if self._current_index is None or not self.result or not hasattr(self, "atom_combo"):
            return
        value = self.atom_combo.get().strip()
        if not value:
            return
        match = re.search(r"(?:POSCAR\s*#|^\s*)(\d+)", value, re.IGNORECASE)
        if match is None:
            return
        try:
            poscar_index = int(match.group(1))
        except (TypeError, ValueError):
            return
        if poscar_index < 1:
            return
        image = (0, 0, 0)
        image_match = re.search(r"镜像\s*[=:]\s*\[?\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)", value)
        if image_match:
            image = tuple(int(component) for component in image_match.groups())
        self.embedded_preview.highlight_atom(poscar_index, image=image)

    def _highlight_selected_contact(self, _event=None):
        index = self.contact_combo.current()
        if self._current_index is not None and index >= 0:
            contacts = _contacts(self._result_rows[self._current_index])
            if index < len(contacts):
                self.embedded_preview.highlight_contact(contacts[index])

    def pin_reference(self, *, clear=False):
        self._reference_index = None if clear else self._current_index
        self._update_comparison()
        if self._reference_window is not None:
            if clear:
                self._close_reference_window()
            else:
                self.show_reference()
        self._queue_browser_save()

    def pin_parent(self):
        if self._current_index is None:
            return
        current = self._result_rows[self._current_index]
        proposal = decoded(current.get("internal_proposal"), {}) or decoded(current.get("training_proposal"), {}) or decoded(current.get("local_proposal"), {})
        cid = str(proposal.get("parent_candidate_id", current.get("candidate_id")))
        index = next((i for i, row in enumerate(self._result_rows) if i != self._current_index and
            (row.get("structure_id") == current.get("parent_structure_id") or
             row.get("structure_state", "original") == "original" and str(row.get("candidate_id")) == cid)), None)
        if index is None:
            self.status.set("当前构型没有可用的父构型记录。")
            return
        self._reference_index = index
        self._update_comparison()
        self._queue_browser_save()
        return True

    def _update_comparison(self):
        self.pose_differences.set("")
        if self._reference_index is None or self._current_index is None:
            self.compare_text.set("可固定参考构型，逐行比较接触、距离和取向。")
            return
        reference = self._result_rows[self._reference_index]
        current = self._result_rows[self._current_index]
        pose = self._run_metadata.get("pose_comparison")
        if pose and reference.get("pose_variant") and current.get("pose_variant"):
            environment = pose.get("environment") or {}
            lines = pose_difference_lines(reference, current, environment.get("metal", "金属"))
            heading = "参考 → 当前 · 倾角相对朝外采样方向 · 方括号为源胞镜像"
            self.compare_text.set("\n".join([heading, *lines]))
            if len(lines) > 3:
                lines = [*lines[:3], "更多实测差值见「放大对照 → 参考比较」。"]
            self.pose_differences.set("\n".join(lines))
            return
        self.compare_text.set(f"参考 #{reference.get('candidate_id', self._reference_index + 1)}：{_contact_summary(reference)}；最近 {_nearest_summary(reference)}\n当前：{_contact_summary(current)}；最近 {_nearest_summary(current)}\n取向差异：{'相同记录' if reference.get('orientation') == current.get('orientation') else '不同（完整记录见详情）'}")

    def _comparison_controls_changed(self):
        comparing = self._reference_window is not None
        self.compare_button.configure(text="关闭对照" if comparing else "同视角对照")
        title = "放大对照" if comparing else "放大查看"
        self.expand_button.configure(text="返回列表 · Esc" if self._expanded_preview else title)

    def _result_panes_for_restore(self):
        if self._expanded_preview:
            return self._visible_result_panes
        visible = self.browser_split.panes()
        if self._comparison_inspector == "collapsed":
            return (*visible, str(self.browser_split.right))
        return visible

    def _layout_result_comparison(self, _event=None):
        if self._reference_window is None or self._expanded_preview or self._comparison_inspector == "pinned":
            return
        panes = self.browser_split
        visible = self._result_panes_for_restore()
        if str(panes.right) not in visible:
            return
        left_width = panes.widths[0] if str(panes.left) in visible else 0
        # Allow about 220 logical pixels per structure before showing the inspector.
        collapse = panes.winfo_width() - left_width - panes.widths[1] < 440
        if collapse != (self._comparison_inspector == "collapsed"):
            self._comparison_inspector = "collapsed" if collapse else None
            panes.toggle(panes.right)

    def _close_reference_window(self, *, preserve_camera=True):
        """Return the current viewport to its original grid cell."""
        previews = tuple(self._reference_previews)
        window = self._reference_window
        if not previews and window is None:
            return
        if preserve_camera and previews and previews[-1] is not self.embedded_preview:
            try:
                state = previews[-1].get_state()
                if isinstance(state, dict):
                    self.embedded_preview.restore_state(state)
            except (AttributeError, RuntimeError, tk.TclError):
                pass
        self._reference_previews = []
        self._reference_window = None
        if window is not None and self.embedded_preview in previews:
            self.embedded_preview.grid(in_=self.preview_frame, row=1, column=0, sticky="nsew")
            self.embedded_preview.set_comparing(False)
            if self._comparison_inspector == "collapsed":
                self.browser_split.toggle(self.browser_split.right)
            self._comparison_inspector = None
            self._comparison_controls_changed()
        for preview in previews:
            if preview is self.embedded_preview:
                continue
            try:
                preview.close()
            except (AttributeError, RuntimeError, tk.TclError):
                continue
        if window is not None:
            try:
                if window.winfo_exists():
                    window.destroy()
            except (AttributeError, RuntimeError, tk.TclError):
                pass

    def _reference_state_changed(self, source, state):
        """Mirror camera/display changes between the two comparison panes."""
        if self._reference_camera_sync or not isinstance(state, dict):
            return
        previews = tuple(self._reference_previews)
        if source not in previews:
            return
        display = state.get("display", {})
        camera = state.get("cameras", {}).get(state.get("camera_key"))
        self._reference_camera_sync = True
        try:
            for preview in previews:
                if preview is source:
                    continue
                try:
                    peer = preview.get_state()
                    if display != peer.get("display", {}):
                        preview.restore_state({"display": display})
                    peer_camera = peer.get("cameras", {}).get(peer.get("camera_key"))
                    if camera and camera != peer_camera:
                        preview.set_camera(camera, notify=False)
                except (AttributeError, RuntimeError, tk.TclError):
                    continue
        finally:
            self._reference_camera_sync = False

    def toggle_reference(self):
        if self._reference_window is not None:
            self._close_reference_window()
            self._queue_browser_save()
            self.status.set("已关闭对照。")
        elif self._reference_index is None and self._current_index is not None:
            self.pin_reference()
            self.status.set("已固定当前为参考。选择另一构型，再点按「同视角对照」。")
        elif self.show_reference() is not None:
            self.status.set("拖动或缩放任一视口，可同步两个视角。")

    def compare_parent(self):
        if self.pin_parent():
            self.show_reference()

    def show_reference(self):
        if self._reference_index is None or self._current_index is None or not self.result:
            self.status.set("先固定参考构型，再选择另一个构型。")
            return None
        if not (0 <= self._reference_index < len(self._result_rows)
                and 0 <= self._current_index < len(self._result_rows)):
            return None
        self.hide_result_analysis()
        if self._reference_window is None:
            host = ttk.Frame(self.preview_frame)
            host.grid(row=1, column=0, sticky="nsew")
            host.columnconfigure((0, 1), weight=1, uniform="compare")
            host.rowconfigure(1, weight=1)
            self.reference_label = ttk.Label(host)
            self.reference_label.grid(row=0, column=0, sticky="w", padx=5)
            pose = self._run_metadata.get("pose_comparison")
            ttk.Label(host, text="当前 · [ ] 为源胞镜像" if pose else "当前").grid(row=0, column=1, sticky="w", padx=5)
            if pose:
                from .guided_setup import _wrap
                delta = ttk.Label(host, textvariable=self.pose_differences, justify="left", wraplength=400)
                _wrap(delta, minimum=1).grid(row=2, column=0, columnspan=2, sticky="ew", padx=5, pady=(4, 0))
            preview = make_embedded_preview(
                host, on_key=self._browser_key, on_error=self._preview_error, adaptive_controls=True,
                on_state=lambda state: self._reference_state_changed(preview, state))
            preview.grid(row=1, column=0, sticky="nsew", padx=(0, 4))
            self.embedded_preview.grid(in_=host, row=1, column=1, sticky="nsew", pady=0)
            # grid(in_=...) changes the geometry container, not the viewport's Tk parent.
            self.embedded_preview.lift(host)
            preview.set_comparing(True)
            self.embedded_preview.set_comparing(True)
            self._reference_window = host
            self._reference_previews = [preview, self.embedded_preview]
            self._comparison_controls_changed()
            self._layout_result_comparison()
        reference = self._result_rows[self._reference_index]
        reference_title = f"参考 #{reference.get('display_id', reference.get('candidate_id', ''))}"
        if reference.get("pose_variant"):
            reference_title += f" · {_pose_label(reference['pose_variant'])}"
        self.reference_label.configure(text=reference_title)
        preview = self._reference_previews[0]
        state = self.embedded_preview.get_state()
        try:
            path = safe_candidate_path(self.result["output"], reference["file"])
            preview.restore_state(state)
            preview.load(path, metadata_path=self.result.get("metadata"), camera_key=state.get("camera_key"), candidate=reference)
        except (OSError, KeyError, ValueError) as error:
            preview.clear(str(error))
        self._queue_browser_save()
        return self._reference_window

    def toggle_preview_size(self):
        visible = self._result_panes_for_restore()
        self._expanded_preview = not self._expanded_preview
        if self._expanded_preview:
            self.preview_detail_tabs.grid()
            self.browser_split._remember_widths()
            self._visible_result_panes = visible
            if self._comparison_inspector == "collapsed":
                self._comparison_inspector = None
            for side in (self.browser_split.left, self.browser_split.right):
                if str(side) in self.browser_split.panes():
                    self.browser_split.forget(side)
            self._escape_binding = self.root.bind("<Escape>", lambda _event: self._browser_key("Escape"), add="+")
            self._hidden_result_widgets = [widget for widget in self.results_tab.winfo_children()
                                           if widget is not self.browser_area and widget.winfo_manager() == "grid"]
            for widget in self._hidden_result_widgets:
                widget.grid_remove()
            self.browser_area.grid_configure(row=0, rowspan=7)
            self.results_tab.rowconfigure(0, weight=1)
            self.results_tab.rowconfigure(4, weight=0)
            self.results_tab.rowconfigure(6, weight=0)
        else:
            self.preview_detail_tabs.grid_remove()
            if getattr(self, "_escape_binding", None):
                self.root.unbind("<Escape>", self._escape_binding)
                self._escape_binding = None
            for side in (self.browser_split.left, self.browser_split.right):
                if str(side) in self._visible_result_panes:
                    self.browser_split.toggle(side)
            self.browser_area.grid_configure(row=4, rowspan=1)
            self.results_tab.rowconfigure(0, weight=0)
            self.results_tab.rowconfigure(4, weight=3)
            self.results_tab.rowconfigure(6, weight=0)
            for widget in self._hidden_result_widgets:
                widget.grid()
            self._layout_result_comparison()
            selected = self.tree.selection()
            if selected:
                self.tree.see(selected[0])
            self.tree.focus_set()
        self._comparison_controls_changed()
        self.embedded_preview.set_expanded(self._expanded_preview)

    def _preview_error(self, message):
        self._append_log(f"三维预览：{message}")

    def cancel(self):
        if getattr(self, "_queue_running", False):
            self._queue_panel.stop()
            return
        if self.running or self._selection_busy and getattr(self, "_selection_operation", None) == "backend":
            self.cancel_event.set()
            self.cancel_button.configure(state="disabled")
            self.status.set("正在取消；等待当前步骤结束并保存记录…")

    def close(self):
        if self._closing or self._destroyed:
            return
        editor = getattr(self, "_molecule_editor", None)
        if editor is not None and not editor._ketcher.prepare_close(self.close):
            return
        self._closing = True
        summary_cancel = getattr(self, "_summary_cancel", None)
        if summary_cancel is not None:
            summary_cancel.set()
        self._closing_desktop = self._desktop_snapshot()
        self._cancel_browser_save()
        self._save_browser_state()
        if self._preview_after_id is not None:
            self.root.after_cancel(self._preview_after_id)
            self._preview_after_id = None
        self.embedded_preview.close()
        self.input_preview.close()
        if hasattr(self, "molecule_preview"):
            self.molecule_preview.close()
        editor = getattr(self, "_molecule_editor", None)
        if editor is not None:
            editor.close()
        panel = getattr(self, "_site_panel", None)
        if panel is not None:
            panel.close()
        self._close_reference_window(preserve_camera=False)
        self._identity_revision += 1
        if self._surface_after_id is not None:
            self.root.after_cancel(self._surface_after_id)
            self._surface_after_id = None
        if self._molecule_after_id is not None:
            self.root.after_cancel(self._molecule_after_id)
            self._molecule_after_id = None
        if self._identity_after_id is not None:
            self.root.after_cancel(self._identity_after_id)
            self._identity_after_id = None
        self.close_native_preview()
        self.start_button.configure(state="disabled")
        self.curate_button.configure(state="disabled")
        self.reopen_button.configure(state="disabled")
        self._update_selection_actions()
        self.preview_button.configure(state="disabled")
        for panel in tuple(self._queue_panels):
            try:
                panel.close()
            except (tk.TclError, AttributeError):
                # A queue window may have been closed by its own protocol
                # handler between snapshots; it is already safe to forget.
                continue
        if self.running or self._selection_busy and getattr(self, "_selection_operation", None) == "backend":
            self.cancel()
            self.status.set("正在取消；任务停止后关闭窗口。")
        else:
            self.status.set("正在关闭三维窗口…")
        self._maybe_finish_close()

    def _maybe_finish_close(self):
        if not self._closing or self._destroyed or self.running or self._selection_busy or self._native_process is not None:
            return
        active_queues = [panel for panel in self._queue_panels if not getattr(panel, "_closed", False)]
        if active_queues:
            # QueuePanel owns its worker and keeps partial results until its
            # next UI poll observes completion.  Do not block Tk; poll the
            # handles while allowing that final event to be processed.
            if self._queue_close_wait_id is None:
                self._queue_close_wait_id = self.root.after(50, self._queue_close_tick)
            return
        if self._queue_close_wait_id is not None:
            try:
                self.root.after_cancel(self._queue_close_wait_id)
            except tk.TclError:
                pass
            self._queue_close_wait_id = None
        desktop = getattr(self, "_closing_desktop", None)
        if desktop is not None:
            desktop["single_task"] = self._single_task
            output = self.result.get("output") if self.result else None
            if output != desktop["result"]:
                desktop["result"] = output
                self._cancel_browser_save()
                self._save_browser_state()
            queue_result = getattr(getattr(self, "_queue_panel", None), "result", None)
            if queue_result:
                desktop["queue_record"] = queue_result.get("queue_record")
            try:
                self.task_store.save_defaults(self._settings_snapshot(), desktop=desktop)
            except (OSError, ValueError, TypeError) as error:
                self._append_log(f"默认设置未保存：{error}")
        self._destroyed = True
        self._cancel_native_poll()
        try:
            self.root.after_cancel(self._poll_id)
        except tk.TclError:
            pass
        self.root.destroy()

    def _queue_close_tick(self):
        self._queue_close_wait_id = None
        self._maybe_finish_close()

    def _open_path(self, path):
        path = Path(path).expanduser().resolve()
        if not path.exists():
            messagebox.showerror("文件不存在", str(path), parent=self.root)
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
        except OSError as exc:
            messagebox.showerror("无法打开文件", str(exc), parent=self.root)

    def open_output(self):
        if self.result:
            self._open_path(self.result["output"])

    def open_manifest(self):
        if self.result:
            path = self.result.get("xlsx") or self.result.get("csv")
            if path:
                self._open_path(path)

    def _selected_path(self):
        selected = self.tree.selection()
        if not selected or not self.result:
            return None
        row = self._result_rows[int(selected[0])]
        return safe_candidate_path(self.result["output"], row["file"])

    def _selection_changed(self, _event=None):
        self.preview_button.configure(state="normal" if self.tree.selection() and self.result else "disabled")
        selected = self.tree.selection()
        if selected:
            index = int(selected[0])
            row = self._result_rows[index]
            self._show_result_inspector(row)
            row = getattr(self, "_visible_result_records", {}).get(row["file"], row)
            pose = self._run_metadata.get("pose_comparison")
            description = _pose_detail(pose) if pose else ""
            self.result_detail.set(
                f"{description}构型 {row.get('candidate_id', int(selected[0]) + 1)}：{row.get('file', '')}；全部锚点（分子内编号）：{row.get('anchor_indices', '')}\n"
                f"构型组：{row.get('similarity_group_label') or '尚未分组'}；本轮描述符池内成员 {row.get('group_member_count', '未记录')}\n"
                f"保留依据：{row.get('selection_explanation') or '未记录'}\n"
                f"预期接触：{_compact(row.get('expected_contacts', '')) or '未记录'}\n"
                f"全局最近原子对：{_nearest_summary(row)}\n"
                f"额外短近邻：{_compact(row.get('additional_close_contacts', '')) or '未记录'}\n"
                f"标记：{flags_text(_flags(row))}；修复来源：{row.get('repair_of') or '无'}\n"
                f"初始提案拟合残差（Å）：{row.get('placement_score', '未记录')}，修复后请查实际接触距离\n"
                f"实测接触距离（Å）：{_compact(row.get('contact_distances')) or '未记录'}\n"
                f"实际旋转记录：{_compact(row.get('orientation', '')) or '未记录'}\n"
                f"局部环境：{_compact(row.get('local_environment', '')) or '未记录'}"
                f"\n结构状态：{row.get('structure_state', 'original')}；身份：{row.get('structure_id', '未记录')}"
                f"\n后处理轮次：{row.get('refinement_id') or '无'}；推荐原因：{row.get('selection_reason') or '未记录'}"
                f"\n模型状态：{row.get('model_status', '未计算')}；数值收敛：{row.get('numerical_converged', '未记录')}"
                f"\n同轮同模型复合体系相对能：{row.get('relative_model_energy_eV', '未记录')} eV（非吸附能）"
                f"\n轨迹事件：{_compact(row.get('events')) or '未记录'}"
                + "\n" + "\n".join(endpoint_evidence_lines(row))
            )
            if index != self._current_index:
                self._current_index = index
                self._updating_note = True
                self.note_text.set(self._notes.get(str(row.get("file")), ""))
                self._updating_note = False
                contacts = _contacts(row)
                self.contact_combo.configure(values=[_compact(contact) for contact in contacts])
                self.contact_combo.set("选择接触记录，定位两个端点" if contacts else "未记录预期接触")
                atom_values = self._atom_options(row)
                self.atom_combo.configure(values=atom_values)
                self.atom_combo.set("选择原子以定位" if atom_values else "未记录可定位原子")
                self.atom_text.set("点击结构原子查看 POSCAR 编号和分子内编号。")
                self._update_comparison()
                if row.get("pose_variant"):
                    self.preview_title.set(f"#{row.get('candidate_id')} · {_pose_label(row['pose_variant'])} · "
                                           f"{_pose_measure(row.get('pose_shift'))} Å · {_pose_measure(row.get('pose_angle'))}°")
                else:
                    self.preview_title.set(f"#{row.get('display_id', index + 1)} · {row.get('structure_state', 'original')} · {row.get('surface_side', '')}")
                if not self._closing:
                    if self._preview_after_id is not None:
                        self.root.after_cancel(self._preview_after_id)
                    self._preview_after_id = self.root.after(80, self._load_selected_preview)
                self._queue_browser_save()

    def _load_selected_preview(self):
        self._preview_after_id = None
        if self._closing or self._current_index is None or not self.result:
            return
        row = self._result_rows[self._current_index]
        try:
            path = safe_candidate_path(self.result["output"], row["file"])
            surface = self._run_metadata.get("poscar") or self.result.get("camera_surface") or self.result["output"]
            repeat = self._run_metadata.get("repeat") or self.result.get("camera_repeat")
            surface_path = Path(surface).expanduser()
            recorded_digest = self._run_metadata.get("input_files", {}).get("poscar", {}).get("sha256")
            if recorded_digest:
                surface_key = f"sha256:{recorded_digest}|repeat:{repeat}"
            elif surface_path.is_file():
                stat = surface_path.stat()
                cache_key = str(surface_path.resolve())
                signature = (stat.st_size, stat.st_mtime_ns)
                cached = self._surface_key_cache.get(cache_key)
                if cached is None or cached[0] != signature:
                    cached = (signature, hashlib.sha256(surface_path.read_bytes()).hexdigest())
                    self._surface_key_cache[cache_key] = cached
                digest = cached[1]
                surface_key = f"sha256:{digest}|repeat:{repeat}"
            else:
                surface_key = f"source:{surface}|repeat:{repeat}"
            camera_key = f"{surface_key}|side:{row.get('surface_side') or 'top'}"
            self.embedded_preview.load(path, metadata_path=self.result.get("metadata"),
                                       camera_key=camera_key, candidate=row)
        except (OSError, ValueError) as error:
            self.embedded_preview.clear(str(error))
            self._preview_error(str(error))

    def preview_selected(self):
        """Open the program's native ball-and-stick window, with a light fallback."""
        path = self._selected_path()
        if path is None:
            return
        try:
            from .native_launcher import viewer_runtime
            python, _ = viewer_runtime()
            native = (python != sys.executable or (importlib.util.find_spec("PySide6") is not None
                      and importlib.util.find_spec("vtkmodules") is not None)
                      )
            if native:
                self.open_native_preview(path)
            else:
                self._append_log("当前环境没有 PySide6/VTK，使用简化预览；安装 requirements 后可使用原生球棍视图。")
                self.open_preview(path)
        except Exception as exc:
            messagebox.showerror("无法预览构型", str(exc), parent=self.root)

    def open_native_preview(self, path):
        """Keep at most one owned Qt viewer alive; replace it without waiting."""
        if self._closing or self._destroyed:
            return None
        path = Path(path).resolve()
        from .native_launcher import viewer_runtime
        python, _ = viewer_runtime()
        command = [python, "-m", "adsorption_support.viewer", "--poscar", str(path)]
        if self.result and self.result.get("metadata"):
            command.extend(["--metadata", str(Path(self.result["metadata"]).resolve())])
        selected = self.tree.selection()
        if selected:
            row = self._result_rows[int(selected[0])]
            if row.get("anchor_poscar_index"):
                command.extend(["--anchor", str(row["anchor_poscar_index"])])
        request = {"path": path, "command": command}
        if self._native_process is not None:
            if self._native_process.poll() is None:
                if not self._native_stopping and self._native_request["command"] == command:
                    self.status.set("球棍视图已打开；切换构型时会替换此窗口。")
                    return self._native_process
                self._native_pending = request
                self._stop_native_process()
                self.status.set("正在切换球棍视图，等待旧窗口关闭…")
                return None
            self._native_pending = request
            return self._monitor_native_process()
        return self._start_native_request(request)

    def _start_native_request(self, request):
        path, command = request["path"], request["command"]
        log_path = path.parent / f"viewer-{uuid.uuid4().hex[:10]}.log"
        from .native_launcher import viewer_runtime
        _, child_env = viewer_runtime()
        child_env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VTK_SMP_MAX_THREADS="2")
        with log_path.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(command, cwd=Path(__file__).resolve().parent.parent,
                                       stdout=handle, stderr=subprocess.STDOUT, env=child_env)
        self._native_process = process
        self._native_request = request
        self._native_log_path = log_path
        self._native_pending = None
        self._native_stopping = False
        self._native_stop_deadline = None
        self._native_kill_sent = False
        self.close_viewer_button.configure(state="normal")
        self.status.set("正在打开球棍视图：分子键独立显示，表面接触线默认关闭。")
        self._schedule_native_poll(500)
        return process

    def _cancel_native_poll(self):
        if self._native_poll_id is not None:
            try:
                self.root.after_cancel(self._native_poll_id)
            except tk.TclError:
                pass
            self._native_poll_id = None

    def _schedule_native_poll(self, milliseconds):
        self._cancel_native_poll()
        if not self._destroyed:
            self._native_poll_id = self.root.after(milliseconds, self._monitor_native_process)

    def _stop_native_process(self):
        process = self._native_process
        if process is None:
            return
        if not self._native_stopping:
            self._native_stopping = True
            self._native_stop_deadline = time.monotonic() + 2.0
            if process.poll() is None:
                try:
                    process.terminate()
                except OSError as exc:
                    self._append_log(f"三维窗口关闭请求：{exc}")
        self._schedule_native_poll(100)

    def close_native_preview(self):
        """Close only this GUI instance's viewer, including a stalled renderer."""
        self._native_pending = None
        if self._native_process is not None:
            self._stop_native_process()
            self.status.set("正在关闭三维窗口…")

    def _monitor_native_process(self):
        self._cancel_native_poll()
        if self._destroyed:
            return None
        process = self._native_process
        if process is None:
            self._maybe_finish_close()
            return None
        code = process.poll()
        if code is None:
            if self._native_stopping and not self._native_kill_sent and time.monotonic() >= self._native_stop_deadline:
                self._native_kill_sent = True
                try:
                    process.kill()
                except OSError as exc:
                    self._append_log(f"三维窗口结束请求：{exc}")
            self._schedule_native_poll(100 if self._native_stopping else 500)
            return None
        expected_exit = self._native_stopping or self._closing
        log_path = self._native_log_path
        pending = self._native_pending
        self._native_process = self._native_request = self._native_pending = None
        self._native_log_path = None
        self._native_stopping = False
        self._native_stop_deadline = None
        self._native_kill_sent = False
        self.close_viewer_button.configure(state="disabled")
        if code != 0 and not expected_exit:
            self._append_log(f"球棍窗口退出码 {code}；详细信息：{log_path}")
            messagebox.showerror("球棍预览未能启动", f"退出码：{code}\n详细信息：{log_path}", parent=self.root)
        if pending is not None and not self._closing:
            try:
                return self._start_native_request(pending)
            except OSError as exc:
                self._append_log(f"球棍窗口启动失败：{exc}")
                messagebox.showerror("球棍预览未能启动", str(exc), parent=self.root)
        elif expected_exit and not self._closing:
            self.status.set("三维窗口已关闭。")
        self._maybe_finish_close()
        return None

    def open_preview(self, path):
        """返回预览 Toplevel，方便非交互构建与关闭验证。"""
        import numpy as np
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator, NullLocator
        from pymatgen.core import Structure

        from .geometry import surface_frame

        structure = Structure.from_file(path)
        if self.result and self.result.get("metadata"):
            from .cell_representation import centered_structure
            with Path(self.result["metadata"]).open(encoding="utf-8") as handle:
                preview_metadata = json.load(handle)
            structure, _, _ = centered_structure(structure, preview_metadata)
        _normal, display_frame = surface_frame(structure)
        window = tk.Toplevel(self.root)
        window.title(f"构型预览 — {Path(path).name}")
        window.geometry("860x740")
        window.minsize(640, 520)
        window.columnconfigure(0, weight=1)
        window.rowconfigure(1, weight=1)
        header = ttk.Frame(window, padding=(12, 10))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text=Path(path).name, font=("TkDefaultFont", 12, "bold")).grid(row=0, column=0, sticky="w")
        frame = ttk.Frame(window)
        frame.grid(row=1, column=0, sticky="nsew")
        figure = Figure(figsize=(7.5, 6), dpi=100)
        axes = figure.add_subplot(111, projection="3d")
        # 以表面法向为显示 z 轴；只改变查看坐标，不修改原始结构。
        coords = np.asarray(structure.cart_coords) @ display_frame
        symbols = [site.specie.symbol for site in structure]
        element_colors = {
            "H": "#D9DDE3", "C": "#343B46", "N": "#3B65C6", "O": "#D84949",
            "F": "#59B58F", "Cl": "#39964E", "Br": "#AC573C", "I": "#8857B8",
            "S": "#D3AA25", "P": "#DF882C", "Cu": "#B77950", "Ni": "#5E9A84",
            "Fe": "#B96535", "Co": "#8F75A5", "Pt": "#A5ACB7", "Pd": "#788D9C",
        }
        fallback = ("#6C87AC", "#9A7C6B", "#8C9C63", "#AA718B", "#6C9E9C")
        for symbol in dict.fromkeys(symbols):
            indices = [index for index, element in enumerate(symbols) if element == symbol]
            positions = coords[indices]
            color = element_colors.get(symbol, fallback[sum(map(ord, symbol)) % len(fallback)])
            axes.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=65 if symbol == "H" else 115, color=color, edgecolors="#4F5660", linewidths=0.4, depthshade=True, label=f"{symbol} ({len(indices)})")
        if self.result and self.result.get("metadata"):
            try:
                metadata = json.loads(Path(self.result["metadata"]).read_text(encoding="utf-8"))
                indices = [int(index) - 1 for index in metadata.get("adsorbate_poscar_indices", [])]
                indices = [index for index in indices if 0 <= index < len(coords)]
                if indices:
                    positions = coords[indices]
                    axes.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=210, facecolors="none", edgecolors="#D99210", linewidths=1.7, depthshade=False, label="Adsorbate")
            except (OSError, TypeError, ValueError):
                pass
        selected = self.tree.selection()
        if selected:
            row = self._result_rows[int(selected[0])]
            try:
                anchor_index = int(row["anchor_poscar_index"]) - 1
                if 0 <= anchor_index < len(coords):
                    anchor = coords[anchor_index]
                    axes.scatter([anchor[0]], [anchor[1]], [anchor[2]], s=250, facecolors="none", edgecolors="#1C66B2", linewidths=1.8, marker="s", depthshade=False, label="Binding atom")
            except (KeyError, TypeError, ValueError):
                pass
        corners = np.asarray([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        vertices = corners @ np.asarray(structure.lattice.matrix) @ display_frame
        cell_edges = []
        for first in range(8):
            for second in range(first + 1, 8):
                if np.count_nonzero(corners[first] != corners[second]) == 1:
                    edge = vertices[[first, second]]
                    cell_edges.extend(axes.plot(edge[:, 0], edge[:, 1], edge[:, 2], color="#718096", linewidth=0.8, alpha=0.7, visible=False))
        axes.set_xlabel("surface x / Å")
        axes.set_ylabel("surface y / Å")
        axes.set_zlabel("normal / Å")
        axes.view_init(elev=22, azim=-55)
        axes.legend(loc="upper left", bbox_to_anchor=(1.01, 0.98), borderaxespad=0, fontsize=9, frameon=False)
        figure.subplots_adjust(left=0.02, right=0.78, bottom=0.02, top=0.98)
        canvas = FigureCanvasTkAgg(figure, master=frame)
        preview_options = {key: tk.BooleanVar(window, value=False) for key in ("grid", "cell", "ticks", "full_cell")}

        def set_view():
            extent = np.vstack((coords, vertices)) if preview_options["full_cell"].get() else coords
            lower, upper = extent.min(axis=0), extent.max(axis=0)
            spans = np.maximum(upper - lower, 1.0)
            margin = np.maximum(spans * 0.08, 0.6)
            center = (lower + upper) / 2
            half_span = spans / 2 + margin
            axes.set_xlim(center[0] - half_span[0], center[0] + half_span[0])
            axes.set_ylim(center[1] - half_span[1], center[1] + half_span[1])
            axes.set_zlim(center[2] - half_span[2], center[2] + half_span[2])
            axes.set_box_aspect(2 * half_span)
            show_grid = preview_options["grid"].get()
            show_ticks = preview_options["ticks"].get()
            axes.grid(show_grid)
            for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
                axis.pane.set_visible(False)
                axis.line.set_visible(show_ticks)
                axis.label.set_visible(show_ticks)
                axis.set_major_locator(MaxNLocator(nbins=3) if show_grid or show_ticks else NullLocator())
                axis.set_tick_params(bottom=show_ticks, top=False, labelbottom=show_ticks, labeltop=False, length=3 if show_ticks else 0, labelsize=8)
            for edge in cell_edges:
                edge.set_visible(preview_options["cell"].get())
            canvas.draw_idle()

        controls = ttk.Frame(header)
        controls.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        for key, label in (("grid", "坐标网格"), ("cell", "晶胞边框"), ("ticks", "坐标刻度"), ("full_cell", "完整晶胞/真空")):
            ttk.Checkbutton(controls, text=label, variable=preview_options[key], command=set_view).pack(side="left", padx=(0, 16))
        set_view()
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, frame)
        toolbar.update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(window, text="拖动旋转；工具栏可缩放、平移或保存。金色圆圈标出吸附物，蓝框标出结合原子。单位：Å。", padding=(12, 8), wraplength=820).grid(row=2, column=0, sticky="w")
        window.figure_canvas = canvas
        window.figure_toolbar = toolbar
        window.figure = figure
        window.preview_options = preview_options
        window.refresh_preview = set_view
        window.preview_coordinates = coords
        window.save_preview_png = lambda output_path, dpi=160: figure.savefig(output_path, dpi=dpi, facecolor="white", bbox_inches=figure.bbox_inches)
        return window


def create_app(root: tk.Tk, generate_callback: Callable, defaults: dict | None = None, *, resolver_callback=None) -> AdsorptionApp:
    """构建可测试的界面，不启动主循环。"""
    return AdsorptionApp(root, generate_callback, defaults, resolver_callback=resolver_callback)


def run_gui(generate_callback: Callable, defaults: dict | None = None, *, resolver_callback=None):
    """打开桌面界面；生成回调与 CLI 共用，无网络或模型额外依赖。"""
    from .tk_lifecycle import MainThreadGC

    # A qualified optional Xlib codec must affect only this Tk process, never
    # an inherited scientific or rendering subprocess.
    os.environ["ADSORPTION_X11_GUI_PID"] = str(os.getpid())

    # The guard surrounds creation AND final object disposal. A Destroy
    # callback is too early: Python can still hold closed Tk objects in cycles.
    with MainThreadGC() as guard:
        root = tk.Tk()
        app = None
        guard.attach(root)
        try:
            # Build once before mapping the window. Incremental mapping causes
            # repeated layout/X11 round trips on a forwarded remote display.
            root.withdraw()
            app = create_app(root, generate_callback, defaults, resolver_callback=resolver_callback)
            root.deiconify()
            root.mainloop()
        finally:
            if app is not None and not app._destroyed:
                app.close()
                while not app._destroyed:
                    root.update()
                    time.sleep(0.01)
            if app is not None:
                # Completion events can be read a moment before the owning
                # Python thread returns. Do not restore automatic GC in that
                # small interval while it still has a bound GUI method.
                for worker in (app.worker, app._selection_worker):
                    if worker is not None and worker.is_alive():
                        worker.join(timeout=1)
            elif root is not None:
                try:
                    root.destroy()
                except tk.TclError:
                    pass
            app = None
            root = None
