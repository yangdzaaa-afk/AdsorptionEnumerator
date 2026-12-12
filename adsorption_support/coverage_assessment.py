"""Account for executed search branches without estimating a potential-energy surface."""


from collections import Counter, defaultdict
from .contact_quality import LABELS, fields


VERSION = "search-coverage-audit-5"


def direction_key(site):
    """A physical direction uses catalog identity, never its display label."""
    identity = site.get("site_id", f"{site.get('side', 'top')}:{site.get('site_type')}:{site.get('site_index')}")
    return str(identity), int(site.get("reference_direction_index", 0))


def search_outcome(*, checked, applicable, attempted, sampled, counts):
    if not checked:
        return "not_visited"
    if not applicable:
        return "no_applicable_mode"
    if counts.get("contact_preserved", 0):
        return "target_preserved_found"
    if counts.get("geometry_valid", 0):
        return "geometry_only_found"
    if sampled:
        return "not_found_within_budget"
    return "no_geometric_proposal" if attempted else "not_visited"


class DirectionVisits:
    """Shared production/audit observations, bounded by the physical catalog.

    Beginning a generator, receiving a scheduled raw pose, and omitting a
    proven equivalent seed are distinct events. No equivalent-site expansion
    is inferred from budget groups, approximate classes or a sampled branch.
    """
    def __init__(self, sites):
        self.planned = {direction_key({**site, "reference_direction_index": i})
                        for site in sites for i, _ in enumerate(site.get("normals", [site.get("normal")]))}
        self.applicable, self.events = set(), defaultdict(Counter)
        self.witnesses = defaultdict(list)
        self.modes, self.scales = Counter(), Counter()
        self.planned_modes, self.planned_scales = set(), set()
        self.planned_patterns, self.patterns = set(), Counter()
        self.site_draws = Counter()
        self.exact_classes = {direction_key(s)[0]: s["exact_equivalence_id"]
                              for s in sites if s.get("exact_equivalence_id") is not None}
        self.sampled_classes = set()
        self.direction_modes = set()

    @staticmethod
    def _mode_key(mode):
        return mode["kind"], tuple(mode["anchors"]), mode.get("interaction_type", "chemical")

    def direction_priority(self, site, mode):
        key = direction_key(site)
        if not self.events.get(key, {}).get("sampled"):
            return 0
        return 2 if (key, self._mode_key(mode)) in self.direction_modes else 1

    def site_order(self, sites, mode, cancel=None):
        """Defer repeats within a stratum without consuming another stratum's poses.

        Recheck the shared ledger after each yield. Only actual draws advance
        coverage. Failed generators stay local to this stream. No product of
        sites and unstarted strata is built, and every member remains eligible.
        """
        opened = set()
        # A strict class precedes its additional sites. Once every site
        # has been tried, revisit first for a new direction or binding mode.
        for phase in ("class", "site", "direction", "mode", "remaining"):
            if len(opened) == len(sites):
                return
            for i, site in enumerate(sites):
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("位点生成已取消。")
                if i in opened:
                    continue
                identity = direction_key(site)[0]
                if phase == "class" and (identity in self.site_draws or
                        self.exact_classes.get(identity) in self.sampled_classes):
                    continue
                if phase == "site" and identity in self.site_draws:
                    continue
                if phase in ("direction", "mode"):
                    priority = 0 if phase == "direction" else 1
                    if all(self.direction_priority(s, mode) > priority for s in site.get("_direction_members", [site])):
                        continue
                opened.add(i)
                yield site

    def plan(self, streams):
        for stream in streams:
            self.applicable.update(stream.get("physical_directions", ()))
            mode = stream.get("mode", {})
            self.planned_modes.add((mode.get("kind"), tuple(mode.get("anchors", ())),
                                    mode.get("interaction_type", "chemical")))
            self.planned_patterns.add(mode.get("requested_contact_pattern", mode.get("contact_pattern")))
            self.planned_scales.add(stream.get("distance_scale"))

    def record(self, event, site, *, mode=None, scale=None, proof=None):
        key = direction_key(site)
        self.events[key][event] += 1
        if event == "sampled":
            self.site_draws[key[0]] += 1
            if key[0] in self.exact_classes:
                self.sampled_classes.add(self.exact_classes[key[0]])
            if mode is not None:
                mode_key = self._mode_key(mode)
                self.modes[mode_key] += 1
                self.direction_modes.add((key, mode_key))
                self.patterns[mode.get("contact_pattern")] += 1
            self.scales[scale] += 1
        if proof is not None and len(self.witnesses[key]) < 4:
            self.witnesses[key].append(proof)

    def screen(self, site, variant):
        """One shared valid-variant partition for production and offline audit."""
        if variant["reason"] is not None:
            self.record("screen_rejected", site)
            return
        status = fields(variant["metrics"])["contact_status"]
        self.record("geometry_valid", site)
        self.record(status, site)
        if status != "contact_preserved":
            self.record("geometry_only", site)

    def summary(self, *, checked=True, run_status=None, raw_budget_reached=False):
        rows = []
        for key in sorted(self.planned):
            counts = self.events[key]
            outcome = search_outcome(checked=checked, applicable=key in self.applicable,
                attempted=bool(counts["generation_exhausted"]), sampled=counts["sampled"], counts=counts)
            execution = "not_started"
            if checked and key not in self.applicable:
                execution = "no_applicable_mode"
            elif counts["generation_started"]:
                execution = "opened_streams_exhausted"
                if counts["generation_started"] > counts["generation_exhausted"]:
                    execution = (run_status if run_status in {"cancelled", "fit_budget_exhausted"} else
                                 "raw_budget_exhausted" if raw_budget_reached else "partially_executed")
            if counts["geometry_valid"] != sum(counts[status] for status in LABELS):
                raise ValueError("方向几何有效数与接触质量分项不守恒。")
            rows.append({"site_id": key[0], "reference_direction_index": key[1],
                "geometry_outcome": outcome, "execution_status": execution,
                "strict_reduced_count": int(counts["strict_reduced"]),
                "strict_reduced_without_sample": bool(counts["strict_reduced"] and not counts["sampled"]),
                "counts": {name: int(counts[name]) for name in ("generation_started", "generation_exhausted",
                    "rigid_seed_generated", "flexible_fit_started", "strict_reduced", "sampled",
                    "screen_rejected", "geometry_valid", "geometry_only", *LABELS)},
                "strict_seed_reduction_does_not_complete_direction": True,
                "strict_reduction_witnesses": self.witnesses[key]})
        sampled = {key for key in self.planned if self.events[key]["sampled"]}
        planned_sites, sampled_sites = {k[0] for k in self.planned}, {k[0] for k in sampled}
        return {"planned_site_count": len(planned_sites), "sampled_site_count": len(sampled_sites),
            "sampled_direction_mode_count": len(self.direction_modes),
            "sampled_exact_class_count": len(self.sampled_classes) if self.exact_classes else None,
            "planned_exact_class_count": len(set(self.exact_classes.values())) if self.exact_classes else None,
            "site_visit_fraction": len(sampled_sites)/len(planned_sites) if planned_sites else None,
            "unsampled_site_ids": sorted(planned_sites-sampled_sites),
            "planned_direction_count": len(self.planned), "sampled_direction_count": len(sampled),
            "direction_visit_fraction": len(sampled)/len(self.planned) if self.planned else None,
            "unvisited_directions": [list(key) for key in sorted(self.planned-sampled)],
            "generation_started_direction_count": sum(bool(self.events[k]["generation_started"]) for k in self.planned),
            "strict_reduced_seed_count": sum(self.events[k]["strict_reduced"] for k in self.planned),
            "strict_reduction_is_actual_sampling": False, "directions": rows,
            "binding_modes": {"planned": [list(k) for k in sorted(self.planned_modes, key=str)],
                "sampled": [list(k) for k in sorted(self.modes, key=str)]},
            "contact_patterns": {"planned": sorted(self.planned_patterns, key=str),
                "sampled": [{"pattern": k, "count": v} for k,v in sorted(self.patterns.items(), key=str)]},
            "distance_scales": {"planned": sorted(self.planned_scales, key=str), "sampled": sorted(self.scales, key=str)},
            "sampled_binding_modes": [{"kind": k[0], "anchors": list(k[1]), "interaction_type": k[2],
                                       "count": n} for k,n in sorted(self.modes.items(), key=str)],
            "sampled_distance_scales": [{"scale": k, "count": v} for k,v in sorted(self.scales.items(), key=str)],
            "interpretation": "physical_reference_site_directions;not_contact_partner_coverage_or_DFT_basins"}


def assess_search(sites, streams, coverage, stats, conformers, chemistry, *, chemical_limit=None, chemical_draws=0,
                  direction_visits=None, strict_reductions=None):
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
            "retained": conformers["kept_count"], "policy": conformers.get("reference_policy"),
            "reason": conformers.get("reason"), "internal_space_coverage_fraction": None},
        "chemical_rules": {"excluded_mode_count": chemistry["excluded_mode_count"],
            "weak_exploration_modes": chemistry.get("weak_rule_exploration_count", 0),
            "exploration_limit": chemical_limit, "exploration_draws": chemical_draws,
            "decisions": chemistry["excluded_modes"]},
        "unvisited_branches": missing,
        "branch_outcomes": [{"key": row["key"], "raw_sampled": row["sampled"],
            "accepted_variants": row.get("accepted_variants", 0), "rejection_counts": row.get("rejection_counts", {}),
            "generator_exhausted": row["generator_exhausted"]} for row in coverage],
        "physical_visits": direction_visits.summary(run_status=stats["status"],
            raw_budget_reached=0 < stats["estimated_total"] <= stats["sampled"]) if direction_visits is not None else None,
        "strict_reductions": strict_reductions,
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
    """Readable desktop report; missing evidence stays unknown."""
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
    physical = assessment.get("physical_visits")
    if physical:
        lines[2:2] = [f"物理位点实际访问：{physical['sampled_site_count']}/{physical['planned_site_count']}；"
                      f"真实方向实际访问：{physical['sampled_direction_count']}/{physical['planned_direction_count']}",
                      f"严格等价省略种子：{physical['strict_reduced_seed_count']}（不计入实际方向访问）"]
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
