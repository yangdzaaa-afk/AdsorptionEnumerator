"""Explicit desktop recommendations; historical runs retain their settings."""
from __future__ import annotations

import json


DESKTOP_PRESET = "desktop-balanced-3.9.4"


def recommended_values(current):
    from .workflow import recommended_backend
    from .workflow_controls import fields
    # Retain the user's installed model references, never invent a model.
    backend = json.loads(current.get("backend_json") or "null") or recommended_backend()
    backend.update(model_mode="screen_relax", screening_strategy="geometry_ml", model_evaluation_budget=2000)
    result = dict(current)
    result.update(fields(backend, enabled=True))
    result.update(workflow_preset=DESKTOP_PRESET, distance_policy="auto", conformer_policy="auto_ensemble",
                  conformers=64, reference_geometry=True, energy_prune=False)
    # Experimental adaptive search is still an explicit research choice.
    return result


def effective_text(values, origin, *, compact=False):
    backend = bool(values.get("backend_enabled"))
    model = backend and bool(values.get("soap_enabled")) and bool(values.get("model_enabled"))
    soap = backend and bool(values.get("soap_enabled"))
    distance = {"auto": "化学感知自动距离", "legacy": "旧版共价半径策略"}.get(
        values.get("distance_policy"), values.get("distance_policy", "未指定"))
    conformer = {"auto_ensemble": "按柔性分配（保留参考）", "legacy": "兼容原参考策略"}.get(
        values.get("conformer_policy"), values.get("conformer_policy", "未指定"))
    if compact:
        return f"配置：{origin}；距离：{distance}\n构象：{conformer}；SOAP {'开' if soap else '关'}；ML {'开' if model else '关'}"
    return (f"配置来源：{origin}\n实际距离：{distance}；构象：{conformer}（请求/上限 {values.get('conformers', '?')}）\n"
            f"位点来源：{'独立位点库（生成前再校验）' if values.get('site_catalog') else '按本次位点后端重新枚举'}\n"
            f"SOAP {'开启' if soap else '关闭'}；ML {'开启' if model else '关闭'}；"
            f"原始起点上限 {values.get('max_candidates', '?')}；推荐上限 {values.get('selection_budget', '?')}。"
            "预算是计算上限，实际构象与覆盖情况在摘要中单独报告。")
