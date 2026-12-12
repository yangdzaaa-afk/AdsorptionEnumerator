"""Account for executed search branches without estimating a potential-energy surface."""


from collections import Counter, defaultdict
from .contact_quality import LABELS, fields


VERSION = "search-coverage-audit-7"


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


def contact_topology(edges):
    """Labeled partners with relative images, invariant to whole-cell translation."""
    labels = sorted((int(e["molecule_index"]), int(e["surface_index"]),
                     tuple(int(x) for x in e.get("image", (0, 0, 0)))) for e in edges)
    if not labels:
        return ()
    origin = labels[0][2]
    return tuple((i, j, tuple(x-y for x, y in zip(image, origin, strict=True))) for i, j, image in labels)


class DirectionVisits:
    """Shared observations bounded by the catalog and actual raw draws.

    Beginning a generator, receiving a scheduled raw pose, and omitting a
    proven equivalent seed are distinct events. No equivalent-site expansion
    is inferred from budget groups, approximate classes or a sampled branch.
    """
    def __init__(self, sites, *, distinguish_patterns=False):
        self.distinguish_patterns = distinguish_patterns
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
        self.branches = Counter()
        self.topologies = set()
        self.verified_topologies = set()
        self.orientations = set()
        self.site_modes = Counter()
        self.site_info = {direction_key(s)[0]: {
            "side": s.get("side", "top"), "site_type": s.get("site_type"), "site_index": s.get("site_index"),
            "coordinate": [float(x) for x in s["coordinate"]] if s.get("coordinate") is not None else None,
        } for s in sites}
        self.draws = 0

    @staticmethod
    def _mode_key(mode):
        base = mode["kind"], tuple(mode["anchors"]), mode.get("interaction_type", "chemical")
        if mode["kind"] in {"pair", "triple", "ring"}:
            return (*base, mode.get("contact_pattern") or mode.get("requested_contact_pattern"),
                    mode.get("ring_face") or mode.get("requested_ring_face"))
        return base

    def observe(self, pose, conformer_id=0):
        """One actual draw. Partners and transforms describe the proposal, not bonds."""
        site, mode, scale = pose["site"], pose["mode"], pose.get("distance_scale")
        self.record("sampled", site, mode=mode, scale=scale)
        key = direction_key(site)
        branch = (key, self._mode_key(mode), conformer_id, scale)
        self.site_modes[key, self._mode_key(mode)] += 1
        self.branches[branch] += 1
        topology = contact_topology(pose["contacts"])
        if topology:
            self.topologies.add(topology)
        orientation = pose.get("orientation") or {}
        rotation = orientation.get("quaternion_xyzw")
        if rotation is not None:
            self.orientations.add((branch, topology, tuple(round(float(x), 8) for x in rotation)))

    def depth_rank(self, site, mode, conformer_id, scale):
        key = direction_key(site)
        events = self.events.get(key, {})
        branch = (key, self._mode_key(mode), conformer_id, scale)
        return (self.branches[branch], not events.get("contact_preserved"), self.site_draws[key[0]])

    def _priority_key(self, mode_key):
        # The default rotation allocates by anchor family. More detailed
        # observations must not silently change its visit order.
        return mode_key if self.distinguish_patterns else mode_key[:3]

    def direction_priority(self, site, mode):
        key = direction_key(site)
        if not self.events.get(key, {}).get("sampled"):
            return 0
        return 2 if (key, self._priority_key(self._mode_key(mode))) in self.direction_modes else 1

    def site_order(self, sites, mode, cancel=None, *, depth=None):
        """Defer repeats within a stratum without consuming another stratum's poses.

        Recheck the shared ledger after each yield. Only actual draws advance
        coverage. Failed generators stay local to this stream. No product of
        sites and unstarted strata is built, and every member remains eligible.
        """
        opened = set()
        # At a bounded fraction of stream starts, revisit a productive site
        # for a new combination before spending another grant on a fresh site.
        if depth is not None and self.draws % 3 == 2:
            candidates = ((self.depth_rank(site, mode, *depth), i) for i, site in enumerate(sites))
            for rank, i in candidates:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("位点生成已取消。")
                if rank[0] == 0 and not rank[1]:
                    opened.add(i)
                    yield sites[i]
                    break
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
            self.planned_modes.add(self._mode_key({"kind": None, "anchors": (), **mode}))
            self.planned_patterns.add(mode.get("requested_contact_pattern", mode.get("contact_pattern")))
            self.planned_scales.add(stream.get("distance_scale"))

    def record(self, event, site, *, mode=None, scale=None, proof=None):
        key = direction_key(site)
        self.events[key][event] += 1
        if event == "sampled":
            self.draws += 1
            self.site_draws[key[0]] += 1
            if key[0] in self.exact_classes:
                self.sampled_classes.add(self.exact_classes[key[0]])
            if mode is not None:
                mode_key = self._mode_key(mode)
                self.modes[mode_key] += 1
                self.direction_modes.add((key, self._priority_key(mode_key)))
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
        if status == "contact_preserved" and variant.get("contacts"):
            self.verified_topologies.add(contact_topology(variant["contacts"]))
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
            "site_mode_visits": [{"site_id": site[0], **self.site_info.get(site[0], {}),
                                  "reference_direction_index": site[1], "kind": mode[0],
                                  "anchor_indices": [int(i)+1 for i in mode[1]], "interaction_type": mode[2],
                                  "pattern": mode[3] if len(mode) > 3 else None,
                                  "face": mode[4] if len(mode) > 4 else None, "count": count}
                                 for (site, mode), count in self.site_modes.items()],
            "single_draw_site_ids": sorted(key for key, count in self.site_draws.items() if count == 1),
            "local_depth": {"sampled_direction_mode_conformer_scale_count": len(self.branches),
                "revisited_branch_count": sum(n > 1 for n in self.branches.values()),
                "target_partner_topology_count": len(self.topologies),
                "preserved_partner_topology_count_before_deduplication": len(self.verified_topologies),
                "rigid_branch_orientation_count": len(self.orientations),
                "scope": "raw_proposals_not_verified_contacts_or_independent_basins"},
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
                                       **({"contact_pattern": k[3], "ring_face": k[4]} if len(k) > 3 else {}),
                                       "count": n} for k,n in sorted(self.modes.items(), key=str)],
            "sampled_distance_scales": [{"scale": k, "count": v} for k,v in sorted(self.scales.items(), key=str)],
            "interpretation": "physical_reference_site_directions;not_contact_partner_coverage_or_DFT_basins"}


def _hypotheses(streams, coverage):
    """Count streams by the requested pattern, including streams with zero draws."""
    result = {}
    for stream, row in zip(streams, coverage, strict=True):
        mode = stream.get("mode", {})
        key = DirectionVisits._mode_key({"kind":"unrecorded", "anchors":(), **mode})
        item = result.setdefault(key, {
            "kind": key[0], "anchor_indices": [int(i)+1 for i in key[1]], "interaction_type": key[2],
            "pattern": key[3] if len(key) > 3 else None, "face": key[4] if len(key) > 4 else None,
            "sampled_branches": 0, "confirmed_empty": 0, "unvisited": 0, "raw_sampled": 0, "written": 0})
        bucket = "sampled_branches" if row["sampled"] else "confirmed_empty" if row["generator_exhausted"] else "unvisited"
        item[bucket] += 1
        item["raw_sampled"] += row["sampled"]
        item["written"] += row.get("accepted_variants", 0)
    return sorted(result.values(), key=lambda item: (item["raw_sampled"] > 0, item["written"] > 0))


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
        "hypotheses": _hypotheses(streams, coverage),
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
    hypotheses = assessment.get("hypotheses", [])
    gaps = sum(not item["raw_sampled"] for item in hypotheses)
    warning = f" 有 {gaps}/{len(hypotheses)} 个结合假设未产生起点。" if gaps else ""
    return (f"搜索覆盖：已执行计划分支 {plan['executed_branches']}/{plan['branches']}；"
            f"原始起点 {plan['raw_sampled']}/{plan['raw_budget']}；内部构象请求 {internal['requested']}、保留 {internal['retained']}。"
            f"{warning} 未访问分支及化学排除原因见覆盖详情。覆盖统计仅描述本次搜索。")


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
        "各维度（实际采样 / 计划）"]
    physical = assessment.get("physical_visits")
    if physical:
        lines[2:2] = [f"物理位点实际访问：{physical['sampled_site_count']}/{physical['planned_site_count']}；"
                      f"真实方向实际访问：{physical['sampled_direction_count']}/{physical['planned_direction_count']}",
                      f"严格等价省略种子：{physical['strict_reduced_seed_count']}（不计入实际方向访问）"]
        once = physical.get("single_draw_site_ids", [])
        if once:
            lines.insert(3, f"仅有 1 个起点的位点 {len(once)} 个。位点已访问不代表取向充分。")
    for key, title in (("mechanisms", "结合方式粗类"), ("conformers", "内部构象")):
        dimension = geometry["dimensions"][key]
        lines.append(f"  {title} {len(dimension['sampled'])} / {len(dimension['planned'])}，未采样 {len(dimension['not_sampled'])}")
    items = assessment.get("hypotheses", [])
    if items:
        names = {"cross_center": "跨中心双齿", "chelate_same_center": "同中心双齿",
                 "free": "自由取向", "single": "单齿", "pi": "π 接触", "ring": "环面", "triple": "三齿"}
        lines.extend([f"  细分结合假设 {sum(bool(i['raw_sampled']) for i in items)} / {len(items)}",
                      "", "按锚点与结合假设展开（未产生起点的优先列出）"])
        for item in items:
            kind = item["pattern"] or item["kind"]
            anchors = ",".join(map(str, item["anchor_indices"])) or "不限"
            qualifier = " ".join(str(v) for v in (item["interaction_type"], item["face"]) if v not in (None, "chemical"))
            lines.append(f"  {names.get(kind, kind)}{(' ' + qualifier) if qualifier else ''} · 锚点 {anchors} · {item['raw_sampled']} 个起点"
                         f" · 分支有起点 {item['sampled_branches']} / 判空 {item['confirmed_empty']} / 未访问 {item['unvisited']}"
                         f" · 写出 {item['written']} 份")
        lines.append("判空表示本次约束下该分支已耗尽。未访问的分支还不能判断，可缩小位点与结合范围后补查。")
    if physical and physical.get("single_draw_site_ids"):
        ids = set(physical["single_draw_site_ids"])
        visits = [r for r in physical["site_mode_visits"] if r["site_id"] in ids]
        kinds = {"ontop": "顶位", "bridge": "桥位", "hollow": "空穴位", "off_symmetry": "偏心"}
        lines.extend(["", "仅尝试一次的位点及其唯一提案（分子原子从 1 起）",
                      "编号限本次位点库。跨任务请核对晶胞、位置和端点镜像。"])
        for visit in sorted(visits, key=lambda v: (v.get("side") or "", v.get("site_type") or "", v.get("site_index") or 0)):
            site = visit.get("site_type")
            title = f"{kinds.get(site, site)} {visit['site_index']}" if site else visit["site_id"]
            mode = label(visit["pattern"] or visit["kind"])
            anchors = ",".join(map(str, visit["anchor_indices"])) or "不限"
            point = ", ".join(f"{v:.3f}" for v in visit.get("coordinate") or ())
            location = f" · ({point}) Å" if point else ""
            lines.append(f"  {label(visit.get('side'))} {title} · {mode} · 锚点 {anchors} · {visit['site_id']}{location}")
        lines.append("可回到位点页单独选中目标，再限制锚点和结合方式。若要指定倾角，请使用分层采样。")
    scope = assessment.get("site_constraints")
    if scope:
        counts = scope["filtered_before_sampling"]
        lines.extend(["", "位点约束预筛（均未计入原始起点）",
                      f"池外双齿指派 {counts['pair_assignments_outside_pool']} 次，"
                      f"池外三齿指派 {counts['triple_assignments_outside_pool']} 次，"
                      f"位点或组合不符 {counts['poses_outside_selected_sites']} 个姿态"])
        if scope.get("members"):
            from .site_constraints import image_summary
            policy = "相对 A 最近像" if scope["policy"] == "nearest" else "位点库原像"
            lines.extend([f"目标伙伴与镜像 (a,b) · {policy}", image_summary(scope)])
        if scope.get("guidance"):
            lines.append(scope["guidance"])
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
