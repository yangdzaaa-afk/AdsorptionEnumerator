"""Account for executed search branches without estimating a potential-energy surface."""


VERSION = "search-coverage-audit-1"


def assess_search(sites, streams, coverage, stats, conformers, chemistry, *, chemical_limit=None, chemical_draws=0):
    planned_sites = {(site["site_type"], site["site_index"], site.get("side", "top")) for site in sites}
    observed_sites = set().union(*(row["observed_sites"] for row in coverage)) if coverage else set()
    executed = [row["sampled"] > 0 or row["generator_exhausted"] for row in coverage]
    missing = []
    for stream, row, visited in zip(streams, coverage, executed, strict=True):
        if visited:
            continue
        mode = stream.get("mode", {})
        capped = mode.get("chemical_exploration") and chemical_limit is not None and chemical_draws >= chemical_limit
        missing.append({"key": row["key"], "reason": "chemical_exploration_budget" if capped else
            "cancelled" if stats["status"] == "cancelled" else "fit_budget_exhausted" if stats["status"] == "fit_budget_exhausted"
            else "raw_budget_or_unvisited_branch", "mechanism": mode.get("kind", "unrecorded")})
    dimensions = {}
    from collections import Counter
    rejections = Counter()
    for row in coverage:
        rejections.update(row.get("rejection_counts", {}))
    for name, values in (
        ("mechanisms", [stream.get("mode", {}).get("kind", "unrecorded") for stream in streams]),
        ("conformers", [stream["conformer"].properties.get("conformer_id", 0) for stream in streams])):
        planned = set(values)
        sampled = {value for value, row in zip(values, coverage, strict=True) if row["sampled"]}
        dimensions[name] = {"planned": sorted(planned, key=str), "sampled": sorted(sampled, key=str),
                            "not_sampled": sorted(planned-sampled, key=str)}
    return {"version": VERSION, "run_status": stats["status"],
        "plan": {"branches": len(streams), "executed_branches": sum(executed),
            "sampled_branches": sum(row["sampled"] > 0 for row in coverage),
            "confirmed_empty_branches": sum(row["generator_exhausted"] and not row["sampled"] for row in coverage),
            "branch_execution_fraction": sum(executed)/len(streams) if streams else None,
            "definition": "at_least_one_raw_pose_or_confirmed_empty;not_exhaustive_pose_coverage",
            "raw_budget": stats["estimated_total"], "raw_sampled": stats["sampled"]},
        "geometry": {"accepted_variants": stats["accepted"], "strict_duplicates": stats["duplicate"],
            "rejection_counts_including_strict_duplicates": dict(rejections),
            "invalid_variants": stats["attempted"]-stats["accepted"]-stats["duplicate"],
            "planned_site_count": len(planned_sites), "sampled_site_count": len(observed_sites),
            "unsampled_sites": [list(key) for key in sorted(planned_sites-observed_sites)],
            "dimensions": dimensions, "independent_energy_basin_count": None},
        "internal_conformers": {"requested": conformers["requested_count"], "generated": conformers["generated_count"],
            "retained": conformers["kept_count"], "policy": conformers.get("reference_policy", "legacy"),
            "reason": conformers.get("reason"), "internal_space_coverage_fraction": None},
        "chemical_rules": {"excluded_mode_count": chemistry["excluded_mode_count"],
            "weak_exploration_modes": chemistry.get("weak_rule_exploration_count", 0),
            "exploration_limit": chemical_limit, "exploration_draws": chemical_draws,
            "decisions": chemistry["excluded_modes"]},
        "unvisited_branches": missing,
        "branch_outcomes": [{"key": row["key"], "raw_sampled": row["sampled"],
            "accepted_variants": row.get("accepted_variants", 0), "rejection_counts": row.get("rejection_counts", {}),
            "generator_exhausted": row["generator_exhausted"]} for row in coverage],
        "DFT_basin_recall": None, "potential_energy_surface_coverage": None,
        "scientific_search_converged": False,
        "interpretation": "search_plan_execution_and_observed_geometry_only;no_DFT_or_complete_search_claim"}


def coverage_text(assessment):
    plan = assessment["plan"]
    internal = assessment["internal_conformers"]
    return (f"搜索覆盖：已执行计划分支 {plan['executed_branches']}/{plan['branches']}；"
            f"原始起点 {plan['raw_sampled']}/{plan['raw_budget']}；内部构象请求 {internal['requested']}、保留 {internal['retained']}。"
            " 未访问分支及化学排除原因已记录；这些统计不是势能面覆盖率。")


def coverage_details(assessment):
    """Readable desktop report; missing historical evidence stays unknown."""
    if not assessment:
        return "此任务没有记录搜索覆盖审计。可以继续浏览和导出，无法据此推断已搜索范围。"
    from collections import Counter
    from .result_labels import label
    plan, geometry = assessment["plan"], assessment["geometry"]
    chemical = assessment["chemical_rules"]
    lines = [coverage_text(assessment), "",
        f"有原始起点的分支：{plan['sampled_branches']}；确认空流：{plan['confirmed_empty_branches']}",
        f"已采样位点：{geometry['sampled_site_count']}/{geometry['planned_site_count']}",
        f"几何保留变体：{geometry['accepted_variants']}；严格重复：{geometry['strict_duplicates']}", "",
        "各维度（计划 / 实际采样）："]
    for key, title in (("mechanisms", "结合方式"), ("conformers", "内部构象")):
        dimension = geometry["dimensions"][key]
        lines.append(f"  {title}：{len(dimension['planned'])} / {len(dimension['sampled'])}；未采样 {len(dimension['not_sampled'])}")
    reasons = Counter(row["reason"] for row in assessment["unvisited_branches"])
    titles = {"chemical_exploration_budget": "软化学探索份额用尽", "cancelled": "任务已停止",
              "fit_budget_exhausted": "内部拟合预算用尽", "raw_budget_or_unvisited_branch": "原始预算有限或分支未被访问"}
    lines.extend(["", "未访问原因：", *[f"  {titles.get(key, key)}：{value} 个分支" for key, value in reasons.items()]])
    lines.extend(["", f"软化学排除模式：{chemical['excluded_mode_count']}；弱接触探索模式：{chemical['weak_exploration_modes']}",
        f"化学探索原始抽样：{chemical['exploration_draws']}；上限：{chemical['exploration_limit'] if chemical['exploration_limit'] is not None else '未启用'}",
        "", "几何拒绝原因（按检查变体计数，可能多于原始起点数）：",
        *[f"  {label(key)}：{value}" for key, value in geometry['rejection_counts_including_strict_duplicates'].items()],
        "", "独立 DFT 低能盆地召回：未测量。完整内部空间／势能面覆盖：未测量。",
        "完整逐分支记录保存在本任务的 coverage.json；以上数量不表示搜索已收敛。"])
    return "\n".join(lines)
