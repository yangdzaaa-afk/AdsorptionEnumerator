"""Desktop presentation of the shared current scientific defaults."""
from __future__ import annotations

from dataclasses import asdict

from .backend_config import SCREENING_STRATEGIES, TRAINING_OUTPUTS, skips_soap_and_models
from .geometry import SamplingOptions, CONFORMER_POLICIES
from .contact_distances import POLICIES
from .workflow import PRESET_VERSION


DESKTOP_PRESET = PRESET_VERSION


def recommended_values(current):
    result = dict(current)
    result.update(asdict(SamplingOptions()))
    result["workflow_preset"] = DESKTOP_PRESET
    return result


def screening_flags(values):
    strategy = values.get("screening_strategy")
    output = values.get("training_output")
    strategy = next((key for key, label in SCREENING_STRATEGIES.items() if label == strategy), strategy)
    output = next((key for key, label in TRAINING_OUTPUTS.items() if label == output), output)
    skip = skips_soap_and_models(values.get("research_goal"), strategy, output)
    soap = bool(values.get("backend_enabled") and values.get("soap_enabled")) and not skip
    return soap, soap and bool(values.get("model_enabled"))


def effective_text(values, origin, *, compact=False):
    soap, model = screening_flags(values)
    distance = POLICIES.get(
        values.get("distance_policy"), values.get("distance_policy", "未指定"))
    conformer = CONFORMER_POLICIES.get(
        values.get("conformer_policy"), values.get("conformer_policy", "未指定"))
    if compact:
        return (f"总起点预算 {values.get('max_candidates') or '未填写'}\n配置 {origin}\n"
                f"距离 {distance}\n构象 {conformer}\nSOAP {'开' if soap else '关'} · ML {'开' if model else '关'}")
    return (f"配置来源：{origin}\n实际距离：{distance}；构象：{conformer}（请求/上限 {values.get('conformers', '?')}）\n"
            f"位点来源：{'独立位点库（生成前再校验）' if values.get('site_catalog') else '按本次位点后端重新枚举'}\n"
            f"SOAP {'开启' if soap else '关闭'}；ML {'开启' if model else '关闭'}；"
            f"原始起点上限 {values.get('max_candidates', '?')}；推荐上限 {values.get('selection_budget', '?')}。"
            "预算是计算上限，实际构象与覆盖情况在摘要中单独报告。")
