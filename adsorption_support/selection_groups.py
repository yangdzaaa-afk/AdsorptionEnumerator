"""Direct groups of observed environments and poses; no placement-label quota.

These are reversible similarity groups, not strict duplicates or DFT basins.
Every member is checked directly against its lowest-energy representative.
"""

import math
from collections import defaultdict, deque
import hashlib
import json

import numpy as np

from .descriptors import soap_distance
from .geometry import surface_frame


GROUPING_VERSION = "observed-pose-groups-1.1"
DEFAULTS = {"soap_distance": .08, "height_angstrom": .35, "angle_degrees": 15.,
            "internal_angstrom": .15, "energy_window_eV": .5}

TRAINING_SELECTION_VERSION = "training-coverage-1.0"


def training_regions(candidates, bins=4):
    """Record actual numerical bin boundaries, including ties and absent predictions."""
    regions = {}
    for key in ("energy_eV", "max_force_eV_per_angstrom"):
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
        pose = row.get("geometry_summary", {})
        tags = {"contact": json.dumps(row.get("contact_class", "unknown"), sort_keys=True),
                "conformer": str(row.get("conformer_id", "unknown")),
                "pose": json.dumps([pose.get("kind"), pose.get("label"), pose.get("side")]),
                "prediction": "evaluated" if row.get("status") == "evaluated" else "unknown"}
        for key, region in regions.items():
            value = row.get(key)
            tags[key] = (str(int(np.searchsorted(region["boundaries"], value, side="left")))
                         if tags["prediction"] == "evaluated" and value is not None and math.isfinite(value)
                         else "unknown")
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
    active = deque(buckets[key] for key in sorted(buckets, key=lambda key: (axes[key[0]], key[1])))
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


def geometry_difference(first, second, thresholds, permutations):
    a, b = first.get("geometry_summary", {}), second.get("geometry_summary", {})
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
                 permutations=None, cancel_event=None, progress=None):
    if len(candidates) != len(features):
        raise ValueError("候选与描述符数量不一致。")
    settings = {**DEFAULTS, **(thresholds or {})}
    ordered = sorted(range(len(candidates)), key=lambda i:(candidates[i]["energy_eV"], candidates[i]["candidate_id"]))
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
            geometry = geometry_difference(candidates[i], candidates[rep], settings, permutations)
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
    representatives = [group["index"] for group in groups]
    primary = [i for i in representatives if candidates[i]["energy_eV"] <= minimum_energy+settings["energy_window_eV"]+1e-10]
    exploratory = [i for i in representatives if minimum_energy+settings["energy_window_eV"] < candidates[i]["energy_eV"]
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

    add(ordered[0], "group_global_minimum")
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
        prefix = "全库最低单点能量；" if i == ordered[0] else ""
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
