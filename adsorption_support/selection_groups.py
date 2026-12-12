"""Direct groups of observed environments and poses; no placement-label quota.

These are reversible similarity groups, not strict duplicates or DFT basins.
Every member is checked directly against its lowest-energy representative.
"""

import math
from collections import Counter, defaultdict, deque
import hashlib
import heapq
import json

import numpy as np

from .descriptors import soap_distance
from .geometry import surface_frame


GROUPING_VERSION = "observed-pose-groups-1.2"
DEFAULTS = {"soap_distance": .08, "height_angstrom": .35, "angle_degrees": 15.,
            "internal_angstrom": .15, "energy_window_eV": .5}

TRAINING_SELECTION_VERSION = "training-coverage-1.1"
MULTIMODEL_SELECTION_VERSION = "bounded-model-channels-1"


def training_regions(candidates, bins=4):
    """Record actual numerical bin boundaries, including ties and absent predictions."""
    regions = {}
    for key in ("energy_eV", "max_force_eV_per_angstrom", "adsorbate_max_force_eV_per_angstrom",
                "interface_max_force_eV_per_angstrom"):
        values = [row[key] for row in candidates if row.get("status") == "evaluated"
                  and row.get(key) is not None and math.isfinite(row[key])]
        boundaries = (np.unique(np.quantile(values, np.arange(1, bins) / bins)).tolist()
                      if values and min(values) != max(values) else [])
        regions[key] = {"boundaries": boundaries, "minimum": min(values) if values else None,
                        "maximum": max(values) if values else None, "available_count": len(values),
                        "quantity": "same_model_combined_system_eV" if key == "energy_eV" else "unconstrained_all_atom_maximum_eV_A"}
    return regions


def training_tags(candidates, bins=4, *, regions=None):
    """Empirical prediction regions describe coverage, never validity or uncertainty."""
    regions = regions if regions is not None else training_regions(candidates, bins)
    result = []
    for row in candidates:
        from .contact_quality import fields as contact_quality
        pose = row.get("geometry_summary", {})
        tags = {"contact": json.dumps(row.get("contact_class", "unknown"), sort_keys=True),
                "contact_quality": contact_quality(row)["contact_status"],
                "conformer": str(row.get("conformer_id", "unknown")),
                "pose": json.dumps([pose.get("kind"), pose.get("label"), pose.get("side")]),
                "prediction": "evaluated" if row.get("status") == "evaluated" else "unknown"}
        for key, region in regions.items():
            value = row.get(key)
            tags[key] = (str(int(np.searchsorted(region["boundaries"], value, side="left")))
                         if tags["prediction"] == "evaluated" and value is not None and math.isfinite(value)
                         else "unknown")
        environment = row.get("training_environment")
        if environment:
            for axis in ("surface_elements", "contact_graph", "pair_distance_regions", "deformation"):
                tags[axis] = json.dumps(environment.get(axis), sort_keys=True)
            tags["contact_distance_joint"] = json.dumps([environment.get("contact_graph"), environment.get("pair_distance_regions")])
            tags["energy_adsorbate_force_joint"] = json.dumps([tags["energy_eV"], tags["adsorbate_max_force_eV_per_angstrom"]])
        result.append(tags)
    return result


def training_pool_ids(candidates, budget, *, cancel_event=None):
    """Bound the SOAP pool in O(N log N), including unscored but valid geometries."""
    tags = training_tags(candidates)
    buckets = defaultdict(deque)
    ordered = sorted(range(len(candidates)), key=lambda i: hashlib.sha256(
        str(candidates[i]["candidate_id"]).encode()).digest())
    for i in ordered:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("训练数据候选池选样已取消。")
        for axis, value in tags[i].items():
            buckets[axis, value].append(i)
    # Preserve a known/unknown prediction channel before the cheaper geometry
    # strata can consume a small pool. This is exploration, not uncertainty.
    axes = {name: i for i, name in enumerate(("prediction", "energy_eV", "max_force_eV_per_angstrom",
                                             "contact", "conformer", "pose"))}
    active = deque(buckets[key] for key in sorted(buckets, key=lambda key: (axes.get(key[0], len(axes)), key)))
    chosen = set()
    while active and len(chosen) < min(budget, len(candidates)):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("训练数据候选池选样已取消。")
        bucket = active.popleft()
        while bucket and bucket[0] in chosen:
            bucket.popleft()
        if bucket:
            chosen.add(bucket.popleft())
            active.append(bucket)
    return {candidates[i]["candidate_id"] for i in chosen}


def training_plan(candidates, features, limit, *, cancel_event=None):
    """Cover geometry and energy/force regions, then maximize local SOAP diversity.

    Near geometries remain eligible, including members of the same approximate
    group. Predictions are not DFT labels; no force or energy rejection is used.
    """
    if len(candidates) != len(features):
        raise ValueError("候选与描述符数量不一致。")
    regions = training_regions(candidates, bins=min(4, max(1, limit)))
    tags = training_tags(candidates, regions=regions)
    covered, selected, reasons, details = set(), [], {}, {}
    distances = np.full(len(candidates), math.inf)
    available = set(range(len(candidates)))
    while available and len(selected) < limit:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("训练数据多样性选样已取消。")
        def priority(i):
            unseen = set(tags[i].items()) - covered
            return len(unseen), distances[i], -int(candidates[i]["candidate_id"])
        i = max(available, key=priority)
        added = sorted(set(tags[i].items()) - covered)
        reasons[i] = ("training_prediction_unknown" if ("prediction", "unknown") in added else
                      "training_energy_force_coverage" if any(axis in {"energy_eV", "max_force_eV_per_angstrom"} for axis, _ in added) else
                      "training_geometry_coverage" if added else "training_SOAP_diversity")
        details[i] = {"research_goal": "training_data", "vasp_task": "single_point_energy_forces",
                      "prediction_status": tags[i]["prediction"], "coverage_regions": tags[i],
                      "coverage_added": dict(added), "selection_policy": TRAINING_SELECTION_VERSION,
                      "requires_relaxation_convergence": False}
        selected.append(i)
        available.remove(i)
        covered.update(tags[i].items())
        for j in available:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("训练数据描述符比较已取消。")
            distances[j] = min(distances[j], soap_distance(features[i], features[j]))
    return {"version": TRAINING_SELECTION_VERSION, "indices": selected, "reasons": reasons,
            "selection_details": details, "groups": [], "group_count": 0,
            "prediction_regions": regions,
            "coverage": {axis: sorted({value for key, value in covered if key == axis})
                         for axis in (tags[0] if tags else {})},
            "energy_window_applied": False, "force_cutoff_applied": False,
            "one_per_similarity_group": False, "coordinates_changed": False,
            "stop_reason": "selection_budget" if len(selected) == limit else "candidate_pool_exhausted",
            "scientific_training_value_measured": False}


def _search_priorities(candidates, prefer_target_contacts):
    from .contact_quality import search_priority
    return [search_priority(row) if prefer_target_contacts else 0 for row in candidates]


def multimodel_plan(candidates, features, tables, limit, exploration_fraction, *, exploration_ids=(), **kwargs):
    """Select within one budget using separate model rankings and geometry groups.

    Secondary windows are relative to each model's own minimum. One selected
    member per approximate group avoids paying for a second near-identical
    model winner. Missing predictions do not create disagreement evidence.
    """
    from .energy import compare_model_rankings
    if len(candidates) != len(features) or limit < 1:
        raise ValueError("候选与描述符数量必须一致，推荐预算必须为正。")
    valid = [{r["candidate_id"]: r["energy_eV"] for r in table
              if r.get("status", "evaluated") == "evaluated" and r.get("energy_eV") is not None
              and math.isfinite(r["energy_eV"])} for table in tables]
    ids = {r["candidate_id"]: i for i, r in enumerate(candidates)}
    valid = [{cid: energy for cid, energy in table.items() if cid in ids} for table in valid]
    if len(valid) < 2 or not any(valid[1:]):
        return search_plan(candidates, features, limit, exploration_fraction, exploration_ids=exploration_ids, **kwargs)
    good = [i for i, row in enumerate(candidates) if row.get("energy_eV") is not None and math.isfinite(row["energy_eV"])
            and row.get("status", "evaluated") == "evaluated"]
    if not good:
        return search_plan(candidates, features, limit, exploration_fraction, exploration_ids=exploration_ids, **kwargs)
    base = grouped_plan([candidates[i] for i in good], [features[i] for i in good], limit, 0., **kwargs)
    primary = [good[i] for i in base["indices"]]
    for group in base["groups"]:
        group["index"] = good[group["index"]]
    base["memberships"] = {good[i]: value for i, value in base["memberships"].items()}
    good_set = set(good)
    for i, row in enumerate(candidates):
        if i not in good_set:
            matched, difference = None, None
            for group in base["groups"]:
                if kwargs.get("cancel_event") is not None and kwargs["cancel_event"].is_set():
                    raise InterruptedError("预测未知构型分组已取消。")
                rep = group["index"]
                geometry = geometry_difference(row, candidates[rep], base["thresholds"], kwargs.get("permutations"),
                                               prefer_target_contacts=kwargs.get("prefer_target_contacts", True))
                if geometry is not None:
                    distance = soap_distance(features[i], features[rep])
                    if distance <= base["thresholds"]["soap_distance"]+1e-10:
                        matched, difference = group, {**geometry, "soap_distance": distance}
                        break
            if matched is not None:
                member = {"candidate_id": row["candidate_id"], "energy_eV": None, **difference}
                matched["members"].append(member)
                matched["member_count"] += 1
                base["memberships"][i] = {"group_id": matched["id"], **member}
                continue
            base["groups"].append({"id": f"unknown-{row['candidate_id']}", "index": i,
                "representative_candidate_id": row["candidate_id"], "label": f"预测未知 · #{row['candidate_id']}",
                "member_count": 1, "members": [{"candidate_id": row["candidate_id"], "energy_eV": None,
                    "soap_distance": 0., "height_difference_angstrom": 0., "angle_difference_degrees": 0.}],
                "prediction_unknown": True})
    group_by_id = {member["candidate_id"]: group for group in base["groups"] for member in group["members"]}
    groups = {i: group_by_id[candidates[i]["candidate_id"]]["id"]
              for i in range(len(candidates))}
    window = base["thresholds"]["energy_window_eV"]
    secondary, winner_ids = [], []
    model_pools = []
    priorities = _search_priorities(candidates, kwargs.get("prefer_target_contacts", True))
    for model_index, table in enumerate(valid[1:], 1):
        ordered = sorted(table, key=lambda cid: (priorities[ids[cid]], table[cid], cid))
        if ordered:
            winner_ids.append((model_index, ordered[0]))
        model_pools.append([ids[cid] for cid in ordered
                           if priorities[ids[cid]] == priorities[ids[ordered[0]]]
                           and table[cid] <= table[ordered[0]]+window+1e-10])
    for rank in range(max(map(len, model_pools), default=0)):
        secondary.extend(pool[rank] for pool in model_pools if rank < len(pool))
    agreement = compare_model_rankings(tables)
    disagreement = [ids[row["candidate_id"]] for row in sorted(agreement["candidates"],
        key=lambda row: (-row["rank_span"], row["candidate_id"])) if row["rank_span"] > 0 and row["candidate_id"] in ids]
    selected, occupied, reasons, details = [], set(), {}, {}
    cancel = kwargs.get("cancel_event")
    def add(i, channel):
        if groups[i] in occupied or len(selected) >= limit:
            return False
        selected.append(i)
        occupied.add(groups[i])
        reasons[i] = channel
        group = group_by_id.get(candidates[i]["candidate_id"])
        details[i] = {"selection_policy": MULTIMODEL_SELECTION_VERSION, "selection_channel": channel,
            "selection_explanation": {"primary_model_low_energy": "主模型低能组代表。",
                "secondary_model_low_energy": "额外模型自身低能窗口内优选；不受主模型能量窗口限制。",
                "model_rank_disagreement": "模型相对排序分歧探索；不是校准不确定度。",
                "independent_geometry_exploration": "独立几何探索；不受模型能量窗口限制。"}[channel]}
        if group:
            details[i].update(similarity_group_id=group["id"], similarity_group_label=group["label"],
                group_member_count=group["member_count"], group_representative_id=group["representative_candidate_id"],
                relative_energy_eV=candidates[i]["energy_eV"]-min(candidates[j]["energy_eV"] for j in good) if i in good_set else None)
        details[i]["model_rank_evidence"] = [
            {"model_table_index": mi, "relative_energy_eV": table[candidates[i]["candidate_id"]]-min(table.values())}
            for mi, table in enumerate(valid) if candidates[i]["candidate_id"] in table]
        return True
    add(primary[0], "primary_model_low_energy")
    geometry_slots = min(max(0, limit-2), math.ceil(limit*exploration_fraction)) if exploration_fraction else 0
    channels = [(secondary, "secondary_model_low_energy"), (disagreement, "model_rank_disagreement"),
                (primary, "primary_model_low_energy")]
    while len(selected) < limit-geometry_slots:
        changed = False
        for pool, channel in channels:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("多模型联合选样已取消。")
            i = next((i for i in pool if groups[i] not in occupied), None)
            if i is not None:
                changed |= add(i, channel)
            if len(selected) >= limit-geometry_slots:
                break
        if not changed:
            break
    geometry_count = 0
    while geometry_count < geometry_slots:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("多模型几何探索已取消。")
        available = [i for i in range(len(candidates)) if groups[i] not in occupied]
        if not available:
            break
        i = max(available, key=lambda i: (candidates[i]["candidate_id"] in exploration_ids,
            min(soap_distance(features[i], features[j]) for j in selected), -candidates[i]["candidate_id"]))
        add(i, "independent_geometry_exploration")
        geometry_count += 1
    selected_ids = {candidates[i]["candidate_id"] for i in selected}
    for group in base["groups"]:
        members = {m["candidate_id"] for m in group["members"]}
        group["recommended"] = bool(members & selected_ids)
        group["selected_candidate_id"] = next((cid for cid in selected_ids if cid in members), None)
        group["excluded_reason"] = None if group["recommended"] else "joint_selection_budget_or_model_windows"
    return {**base, "version": MULTIMODEL_SELECTION_VERSION, "indices": selected, "reasons": reasons,
        "selection_details": details, "policy": "within_model_windows;bounded_channels;one_per_group;no_absolute_energy_average",
        "model_agreement": agreement, "calibrated_uncertainty": False, "unfilled_slots": max(0, limit-len(selected)),
        "group_count": len(base["groups"]), "source_count": len(candidates), "unknown_prediction_count": len(candidates)-len(good),
        "secondary_winner_disposition": [{"model_table_index": mi, "candidate_id": cid,
            "selected_group_member_id": next((candidates[i]["candidate_id"] for i in selected if groups[i] == groups[ids[cid]]), None),
            "disposition": "selected" if cid in selected_ids else "similar_group_already_selected" if groups[ids[cid]] in occupied else "budget_limited"}
            for mi, cid in winner_ids], "channel_counts": dict(Counter(reasons.values())), "reserved_geometry_slots": geometry_slots}


def search_plan(candidates, features, limit, exploration_fraction, *, exploration_ids=(), model_winner_ids=(), model_tables=None, **kwargs):
    """Energy groups plus an independent geometry channel with no energy window.

    Unknown predictions remain eligible for exploration. This is a bounded
    selection policy, never proof that unselected initial states are unstable.
    """
    if model_tables is not None:
        return multimodel_plan(candidates, features, model_tables, limit, exploration_fraction, exploration_ids=exploration_ids, **kwargs)
    good = [i for i, row in enumerate(candidates) if row.get("status") == "evaluated"]
    if len(good) == len(candidates) and not exploration_ids:
        return grouped_plan(candidates, features, limit, exploration_fraction, **kwargs)
    cancel = kwargs.get("cancel_event")
    if not good:
        plan = training_plan(candidates, features, limit, cancel_event=cancel)
        plan.update(version="geometry-fallback-selection-1", policy="geometry_diversity_predictions_unknown")
        for detail in plan["selection_details"].values():
            detail.update(research_goal="structure_search", vasp_task="geometry_optimization")
        return plan
    exploration = [i for i, row in enumerate(candidates) if row["candidate_id"] in exploration_ids]
    exploration.sort(key=lambda i: (candidates[i]["candidate_id"] not in model_winner_ids, candidates[i]["candidate_id"]))
    slots = min(len(exploration), max(1, math.ceil(limit * exploration_fraction))) if exploration_fraction else 0
    base = grouped_plan([candidates[i] for i in good], [features[i] for i in good], max(1, limit-slots), 0., **kwargs)
    selected = [good[i] for i in base["indices"]]
    details = {good[i]: value for i, value in base["selection_details"].items()}
    reasons = {good[i]: value for i, value in base["reasons"].items()}
    for i in exploration:
        if len(selected) >= limit:
            break
        if i not in selected:
            selected.append(i)
            reasons[i] = "independent_geometry_exploration"
            details[i] = {"selection_explanation": "独立几何探索通道；不受主模型初始能量窗口限制。",
                          "selection_policy": "independent-exploration-1"}
    return {**base, "indices": selected, "reasons": reasons, "selection_details": details,
            "exploration_candidate_ids": [candidates[i]["candidate_id"] for i in exploration],
            "unfilled_slots": limit-len(selected), "initial_energy_is_not_relaxed_energy": True}


def supplement_initial(visible, locked, limit, *, missing=()):
    """Supplement checked initial geometries from a filtered catalog without model I/O."""
    from .descriptors import contact_class
    from .result_catalog import decoded

    if not isinstance(limit, int) or limit < 1 or len(locked) > limit:
        raise ValueError("总名额应为正整数，且不能少于已有勾选数。")
    missing = set(missing)
    seen = {r["file"] for r in locked}
    if seen & missing or any(r.get("structure_state", "original") != "original" for r in locked):
        raise ValueError("补选只适用于可读取的几何初态，请先核对已勾选的终点或缺失文件。")
    pool = list(locked)
    for row in visible:
        name = row["file"]
        if (name not in seen and name not in missing and row.get("structure_state", "original") == "original"
                and str(row.get("geometry_valid", True)).lower() != "false"):
            pool.append(row)
            seen.add(name)
    goals = {r["research_goal"] for r in pool if r.get("research_goal")}
    if len(goals) > 1:
        raise ValueError("补选不能混用训练单点和结构优化。请先核对勾选用途与当前轮次。")
    if len(pool) == len(locked) or len(locked) == limit:
        return []
    # Browsing loads summary rows only. Do not read coordinates, scores or
    # optional model packages, or treat a hidden check as a free slot.
    candidates = []
    for row in pool:
        record = {k: row.get(k) for k in ("candidate_id", "surface_side", "binding_mode", "budget_group",
                                          "contact_status", "distance_scale", "conformer_id", "flags")}
        for field in ("surface_atoms", "expected_contacts"):
            record[field] = decoded(row.get(field), []) or []
        if not str(record["candidate_id"]).isdigit():
            raise ValueError("此目录缺少数字构型编号，无法按结合假设补选。")
        record["contact_class"] = contact_class(record)
        angle = row.get("axis_tilt_degrees")
        nearest = decoded(row.get("nearest_pair"), {}) or {}
        record["geometry_summary"] = {
            "kind": [row.get("site_type"), row.get("anchor_element")],
            "label": [nearest.get("molecule_element"), nearest.get("surface_element"),
                      None if angle in (None, "") else round(float(angle) / DEFAULTS["angle_degrees"])],
            "side": row.get("surface_side")}
        candidates.append(record)
    plan = geometry_plan(candidates, limit, next(iter(goals), "structure_search"),
                         locked_indices=range(len(locked)))
    return [pool[i] for i in plan["indices"][len(locked):]]


def _geometry_priority(row, search):
    """Keep suspect geometries available. Resolve equal gains by an explicit prior."""
    if not search:
        return 0, (0, 0.)
    from .contact_quality import search_priority
    flags = row.get("flags") or ()
    review = any(reason in flags for reason in ("periodic_image_close_contact", "additional_close_contact",
                                               "molecular_graph_unverified"))
    scale = row.get("distance_scale")
    offset = abs(float(scale) - 1.) if scale not in (None, "") else math.inf
    return (search_priority(row), review), (row.get("contact_status") != "contact_preserved", offset)


def geometry_plan(candidates, limit, research_goal, *, cancel_event=None, locked_indices=()):
    """Dependency-free observed-geometry coverage, explicitly not a SOAP result."""
    locked = list(dict.fromkeys(locked_indices))
    if len(locked) > limit or any(i < 0 or i >= len(candidates) for i in locked):
        raise ValueError("锁定项超出当前名额或候选池。请先核对勾选。")
    tags = training_tags([{**row, "status": "not_evaluated"} for row in candidates])
    selected, covered, reasons, details = [], set(), {}, {}
    tagsets = [set(row.items()) for row in tags]
    buckets = defaultdict(list)
    for i, values in enumerate(tagsets):
        for value in values:
            buckets[value].append(i)
    gains = [len(values) for values in tagsets]
    search = research_goal == "structure_search"
    ranks = [_geometry_priority(row, search) for row in candidates]
    def priority(i):
        quality, tie = ranks[i]
        return quality, -gains[i], tie, int(candidates[i]["candidate_id"]), i
    queue = [priority(i) for i in range(len(candidates))]
    heapq.heapify(queue)
    available = set(range(len(candidates)))
    while available and len(selected) < limit:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("几何覆盖选样已取消。")
        manual = len(selected) < len(locked)
        if manual:
            i = locked[len(selected)]
        else:
            while queue:
                _, negative_gain, _, _, i = heapq.heappop(queue)
                if i in available and -negative_gain == gains[i]:
                    break
        added = dict(sorted(tagsets[i] - covered))
        selected.append(i)
        available.remove(i)
        newly_covered = tagsets[i] - covered
        covered.update(tagsets[i])
        for value in newly_covered:
            for number, j in enumerate(buckets.pop(value, [])):
                if cancel_event is not None and number % 256 == 0 and cancel_event.is_set():
                    raise InterruptedError("几何覆盖索引更新已取消。")
                if j in available:
                    gains[j] -= 1
                    heapq.heappush(queue, priority(j))
        reasons[i] = "manual_choice" if manual else "geometry_only_coverage"
        explanation = "保留人工勾选" if manual else f"新增 {len(added)} 个几何覆盖标签"
        if search and not manual:
            explanation += "，按接触质量和短接触风险分层，同增益时偏向保持接触且接近基准倍率的初态"
        details[i] = {"selection_explanation": explanation + "。本次未用能量排序。",
                      "research_goal": research_goal, "coverage_added": added,
                      "selection_policy": "observed-geometry-coverage-2",
                      "vasp_task": "single_point_energy_forces" if research_goal == "training_data" else "geometry_optimization"}
    return {"version": "observed-geometry-coverage-2", "indices": selected, "reasons": reasons,
            "selection_details": details, "groups": [], "group_count": 0,
            "energy_window_applied": False, "stop_reason": "selection_budget" if available else "candidate_pool_exhausted",
            "descriptor": "none;observed_geometry_categories_not_SOAP", "unfilled_slots": max(0, limit-len(selected))}


def training_environment(row, symbols, slab):
    """Actual atom roles and relative distances; a few joint labels, no product grid."""
    points = np.asarray(row["coords"])
    graph, regions, elements = [], [], set()
    from ase.data import atomic_numbers, covalent_radii
    for edge in row.get("expected_contacts", []):
        i, j = int(edge["molecule_index"]), int(edge["surface_index"])
        molecule_element, surface_element = symbols[i], str(slab[j].specie)
        distance = float(np.linalg.norm(points[i] - slab[j].coords - np.asarray(edge["image"]) @ slab.lattice.matrix))
        radii = covalent_radii[atomic_numbers[molecule_element]] + covalent_radii[atomic_numbers[surface_element]]
        graph.append([i, molecule_element, surface_element, edge.get("contact_class", "contact")])
        regions.append([molecule_element, surface_element, int(distance / radii / .15)])
        elements.add(surface_element)
    # Include the actual local surface neighborhood, rather than site names.
    distances = slab.lattice.get_all_distances(slab.frac_coords, slab.lattice.get_fractional_coords(points))
    composition = Counter()
    for i, site in enumerate(slab):
        if distances[i].min() <= 4.:
            elements.add(str(site.specie))
            composition[str(site.specie)] += 1
    molecule_radii = np.array([covalent_radii[atomic_numbers[symbol]] for symbol in symbols])
    surface_radii = np.array([covalent_radii[atomic_numbers[str(site.specie)]] for site in slab])
    actual = np.where(distances.T / (molecule_radii[:, None] + surface_radii[None, :]) <= 1.5)
    actual_graph = sorted([int(i), symbols[i], str(slab[j].specie)] for i, j in zip(*actual, strict=True))
    deformation = row.get("internal_deformation", {})
    return {"surface_elements": {symbol: composition.get(symbol, 0) for symbol in sorted(elements)},
            "contact_graph": actual_graph, "declared_contact_graph": sorted(graph),
            "pair_distance_regions": sorted(regions),
            "deformation": deformation.get("motion", "reference_or_contact_fit"),
            "max_bond_length_change_A": deformation.get("max_bond_length_change_A"),
            "distance_region_width_radius_ratio": .15, "surface_neighbor_cutoff_A": 4.,
            "actual_contact_radius_ratio": 1.5, "contact_graph_is_geometric_not_bond_order": True}


def pose_summary(coords, slab, symbols, side="top"):
    points = np.asarray(coords, dtype=float)
    normal, _ = surface_frame(slab)
    normal = -normal if side == "bottom" else normal
    ids = [i for i, symbol in enumerate(symbols) if symbol != "H"]
    ids = ids if len(ids) >= 2 else list(range(len(points)))
    chosen = points[ids]
    centered = chosen - chosen.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=True)
    if len(chosen) == 1:
        kind, angle, caption = "atom", 0., "单原子"
    elif len(singular) < 2 or singular[1] < max(1e-5, singular[0] * .05):
        kind = "linear"
        angle = float(np.degrees(np.arcsin(np.clip(abs(axes[0] @ normal), 0, 1))))
        caption = "平行轴向" if angle <= 15 else "竖直轴向" if angle >= 75 else "倾斜轴向"
    elif np.max(np.abs(centered @ axes[-1])) <= .15:
        kind = "planar"
        angle = float(np.degrees(np.arccos(np.clip(abs(axes[-1] @ normal), 0, 1))))
        caption = "平躺" if angle <= 15 else "竖直" if angle >= 75 else "倾斜"
    else:
        kind, angle, caption = "nonplanar", None, "非平面构象"
    return {"kind": kind, "label": caption, "angle_degrees": angle,
            "height_angstrom": float(np.mean(chosen @ normal) - np.max(slab.cart_coords @ normal)),
            "side": side}


def internal_difference(first, second, permutations):
    """Proper rigid alignment assesses internal shape only, never site identity."""
    if first is None or second is None:
        return 0.
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.shape != b.shape:
        return math.inf
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    best = math.inf
    for permutation in permutations or [tuple(range(len(a)))]:
        moved = a[list(permutation)]
        left, _, right = np.linalg.svd(moved.T @ b)
        proper = np.eye(3)
        proper[-1, -1] = np.linalg.det(left @ right)
        rotation = left @ proper @ right
        best = min(best, float(np.linalg.norm(moved @ rotation-b, axis=1).max()))
    return best


def geometry_difference(first, second, thresholds, permutations, *, prefer_target_contacts=True):
    from .contact_quality import fields
    if prefer_target_contacts and fields(first)["contact_status"] != fields(second)["contact_status"]:
        return None
    a, b = first.get("geometry_summary", {}), second.get("geometry_summary", {})
    if not prefer_target_contacts:
        # Only admitted endpoints in one run share the graph, cell, model
        # and energy reference. Never merge unknowns into a measured group.
        energies = [row.get("energy_eV") for row in (first, second)]
        if (any(e is None or not math.isfinite(e) for e in energies)
                or abs(energies[0] - energies[1]) > thresholds["energy_window_eV"] + 1e-10
                or a.get("partner_signature") != b.get("partner_signature")):
            return None
    if a.get("side", "top") != b.get("side", "top") or a.get("kind") != b.get("kind"):
        return None
    if a.get("contact_signature") != b.get("contact_signature"):
        return None
    height = abs(a.get("height_angstrom", 0)-b.get("height_angstrom", 0))
    aa, ba = a.get("angle_degrees"), b.get("angle_degrees")
    angle = abs(aa-ba) if aa is not None and ba is not None else 0.
    if height > thresholds["height_angstrom"] or angle > thresholds["angle_degrees"]:
        return None
    internal = internal_difference(first.get("coords"), second.get("coords"), permutations)
    if internal > thresholds["internal_angstrom"]:
        return None
    return {"height_difference_angstrom": height, "angle_difference_degrees": angle,
            "internal_max_displacement_angstrom": internal}


def grouped_plan(candidates, features, limit, exploration_fraction, *, thresholds=None,
                 permutations=None, cancel_event=None, progress=None, prefer_target_contacts=True):
    if len(candidates) != len(features):
        raise ValueError("候选与描述符数量不一致。")
    settings = {**DEFAULTS, **(thresholds or {})}
    priorities = _search_priorities(candidates, prefer_target_contacts)
    ordered = sorted(range(len(candidates)), key=lambda i:(priorities[i], candidates[i]["energy_eV"], candidates[i]["candidate_id"]))
    groups, memberships, means = [], {}, []
    for number, i in enumerate(ordered, 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("相似构型分组已停止；已有轮次保留。")
        feature = features[i]
        mean = feature["vectors"].mean(axis=0)
        match, difference = None, None
        # Jensen gives a necessary lower bound on atom-assignment RMS distance.
        # It rejects work only; no approximate projected vector decides a match.
        for gi, group in enumerate(groups):
            rep = group["index"]
            if np.linalg.norm(mean-means[gi]) > settings["soap_distance"]+1e-10:
                continue
            geometry = geometry_difference(candidates[i], candidates[rep], settings, permutations,
                                           prefer_target_contacts=prefer_target_contacts)
            if geometry is None:
                continue
            distance = soap_distance(feature, features[rep])
            if distance <= settings["soap_distance"]+1e-10:
                match, difference = gi, {**geometry, "soap_distance": distance}
                break
        if match is None:
            pose = candidates[i].get("geometry_summary", {})
            match = len(groups)
            groups.append({"id": f"G{candidates[i]['candidate_id']}", "index": i,
                           "representative_candidate_id": candidates[i]["candidate_id"],
                           "label": pose.get("label", "局部环境") + " · " + f"G{candidates[i]['candidate_id']}",
                           "geometry_summary": pose, "members": []})
            means.append(mean)
            difference = {"soap_distance": 0., "height_difference_angstrom": 0.,
                          "angle_difference_degrees": 0., "internal_max_displacement_angstrom": 0.}
        member = {"candidate_id": candidates[i]["candidate_id"], "energy_eV": candidates[i]["energy_eV"], **difference}
        groups[match]["members"].append(member)
        memberships[i] = {"group_id": groups[match]["id"], **member}
        if progress and (number % 100 == 0 or number == len(ordered)):
            progress(number, len(ordered), len(groups))
    for group in groups:
        group["member_count"] = len(group["members"])
    if not ordered:
        return {"indices": [], "reasons": {}, "groups": [], "memberships": {}, "selection_details": {}}
    minimum_energy = candidates[ordered[0]]["energy_eV"]
    best_quality = priorities[ordered[0]]
    representatives = [group["index"] for group in groups]
    primary = [i for i in representatives if priorities[i] == best_quality
               and candidates[i]["energy_eV"] <= minimum_energy+settings["energy_window_eV"]+1e-10]
    exploratory = [i for i in representatives if priorities[i] > best_quality
                   or minimum_energy+settings["energy_window_eV"] < candidates[i]["energy_eV"]
                   <= minimum_energy+2*settings["energy_window_eV"]+1e-10]
    size = min(int(limit), len(groups))
    extra = min(max(0, size-1), math.ceil(size*exploration_fraction), len(exploratory))
    selected, reasons, details = [], {}, {}
    minimum = dict.fromkeys(representatives, math.inf)
    nearest = {}

    def add(i, reason):
        previous = nearest.get(i)
        selected.append(i)
        reasons[i] = reason
        group = next(g for g in groups if g["index"] == i)
        details[i] = {"similarity_group_id": group["id"], "similarity_group_label": group["label"],
                      "group_member_count": group["member_count"], "group_representative_id": candidates[i]["candidate_id"],
                      "group_representative_energy_eV": candidates[i]["energy_eV"],
                      "geometry_summary": candidates[i].get("geometry_summary"),
                      "nearest_selected_candidate_id": candidates[previous]["candidate_id"] if previous is not None else None,
                      "nearest_selected_soap_distance": minimum[i] if math.isfinite(minimum[i]) else None,
                      "selection_tier": "exploration" if reason == "group_exploration" else "primary",
                      "relative_energy_eV": candidates[i]["energy_eV"]-minimum_energy}
        for j in representatives:
            if j not in selected:
                distance = soap_distance(features[i], features[j])
                if distance < minimum[j]:
                    minimum[j], nearest[j] = distance, i

    def take(pool, target, reason, *, energy_first=False):
        while len(selected) < target:
            available = [i for i in pool if i not in reasons]
            if not available:
                break
            i = min(available, key=lambda j:((candidates[j]["energy_eV"], -minimum[j], candidates[j]["candidate_id"])
                    if energy_first else (-minimum[j], candidates[j]["energy_eV"], candidates[j]["candidate_id"])))
            add(i, reason)

    quality_varies = any(priority != best_quality for priority in priorities)
    add(ordered[0], "group_target_contact_minimum" if quality_varies else "group_global_minimum")
    take(primary, size-extra, "group_low_energy_diversity", energy_first=True)
    # Exploration is capped, never fills empty low-energy slots with high energy.
    take(exploratory, len(selected)+extra, "group_exploration")
    for i in selected:
        others = [j for j in selected if j != i]
        nearest_final = min(others, key=lambda j:soap_distance(features[i], features[j])) if others else None
        different = []
        if nearest_final is not None:
            j = nearest_final
            distance = soap_distance(features[i], features[j])
            details[i].update(nearest_selected_candidate_id=candidates[j]["candidate_id"],
                              nearest_selected_soap_distance=distance)
            a, b = candidates[i].get("geometry_summary", {}), candidates[j].get("geometry_summary", {})
            dh = abs(a.get("height_angstrom", 0)-b.get("height_angstrom", 0))
            aa, ba = a.get("angle_degrees"), b.get("angle_degrees")
            da = abs(aa-ba) if aa is not None and ba is not None else 0.
            if a.get("kind") != b.get("kind"):
                different.append("分子空间形状类别不同")
            if a.get("side") != b.get("side"):
                different.append("位于不同吸附侧")
            if a.get("contact_signature") != b.get("contact_signature"):
                different.append("实际接触的分子原子角色或表面元素不同")
            if distance > settings["soap_distance"]+1e-10:
                different.append(f"局部环境距离 {distance:.3f} 超过 {settings['soap_distance']:.3f}")
            if dh > settings["height_angstrom"]:
                different.append(f"平均高度差 {dh:.3f} Å 超过 {settings['height_angstrom']:.3f} Å")
            if da > settings["angle_degrees"]:
                different.append(f"倾角差 {da:.1f}° 超过 {settings['angle_degrees']:.1f}°")
            internal = internal_difference(candidates[i].get("coords"), candidates[j].get("coords"), permutations)
            if internal > settings["internal_angstrom"]:
                different.append(f"内部形状偏差 {internal:.3f} Å 超过 {settings['internal_angstrom']:.3f} Å")
        else:
            details[i].update(nearest_selected_candidate_id=None, nearest_selected_soap_distance=None)
        prefix = ("目标接触质量优先，在同等级中最低单点能量；" if quality_varies else "全库最低单点能量；") if i == ordered[0] else ""
        explanation = prefix + f"本组 {details[i]['group_member_count']} 个候选中的最低模型能量代表。"
        if nearest_final is not None:
            explanation += f" 与最近推荐 #{candidates[nearest_final]['candidate_id']} 分组不同，因为" + "、".join(different) + "。"
        details[i]["selection_explanation"] = explanation
    chosen = set(selected)
    for group in groups:
        group["recommended"] = group["index"] in chosen
        group["energy_relative_eV"] = candidates[group["index"]]["energy_eV"]-minimum_energy
        group["excluded_reason"] = None if group["recommended"] else (
            "outside_energy_windows" if group["energy_relative_eV"] > 2*settings["energy_window_eV"] else "recommendation_budget")
    return {"version": GROUPING_VERSION, "indices": selected, "reasons": reasons,
            "groups": groups, "memberships": memberships, "selection_details": details,
            "thresholds": settings, "policy": "direct_lowest_energy_groups;geometry_and_SOAP;one_per_group;bounded_exploration;no_padding",
            "source_count": len(candidates), "group_count": len(groups), "primary_group_count": len(primary),
            "exploration_slots": extra, "selection_limit": int(limit), "unfilled_slots": int(limit)-len(selected),
            "uncovered_classes": [], "force_policy": "record_only;not_a_convergence_test",
            "grouping_scope": "descriptor_pool_only;all_originals_preserved;not_strict_equivalence_or_DFT_basins"}
