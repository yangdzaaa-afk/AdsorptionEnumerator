"""Portable structure identities and shared views for geometry/model results.

Only summary records are loaded. Coordinates and trajectories are read by the
viewer on demand; copied recommendations refer to their source entity.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath

from .backend_config import BackendOptions, is_resumable_screening
from .result_labels import label, visible_axis_tilt

VIEWS = {"recommended": "推荐结构", "original": "全部几何初态", "endpoints": "模型终点",
         "reactive": "反应性终点", "nonphysical": "非物理终点",
         "groups": "相似构型组", "review": "待检查", "all": "全部结构"}
CATEGORIES = {"all": "全部类别", "top": "顶位", "bridge": "桥位", "hollow": "空穴位",
              "multidentate": "多齿吸附", "non_equilibrium": "非平衡扰动", "unknown_prediction": "模型预测未知",
              "intact_endpoint": "连接保持", "dissociated_endpoint": "内部断键", "hydrogen_transfer_endpoint": "氢转移",
              "contact_migrated_endpoint": "接触迁移", "desorption_endpoint": "脱附趋势", "unconverged_endpoint": "预优化未收敛"}


def matches_hypothesis(row, query):
    """Require exact evidence for each term. Site, intent and nearest pair are distinct."""
    terms = query.casefold().split()
    if not terms:
        return True
    cid = str(row.get("candidate_id", ""))
    if any(token.startswith("#") and token != "#" + cid for token in terms):
        return False
    site = row.get("site_type")
    title = {"ontop":"顶位", "bridge":"桥位", "hollow":"空穴", "off_symmetry":"偏心"}.get(site, "")
    tokens = {cid, "#"+cid, str(site), str(row.get("binding_mode")), str(row.get("reference_site_id")), title,
              str(row.get("contact_status")), str(row.get("anchor_element"))}
    if title and row.get("site_index") not in (None, ""):
        tokens.add(f"{title}{row['site_index']}")
        if site == "hollow":
            tokens.update(("空穴位", f"空穴位{row['site_index']}"))
    anchors = decoded(row.get("anchor_indices"), []) or []
    elements = str(row.get("anchor_element") or "").split("+")
    for i, index in enumerate(anchors):
        tokens.add(f"a{index}")
        if i < len(elements) and elements[i]:
            tokens.update((elements[i], f"{elements[i]}{index}"))
    nearest = decoded(row.get("nearest_pair"), {}) or {}
    if nearest.get("molecule_element"):
        tokens.add("近" + nearest["molecule_element"])
        tokens.add(f"近{nearest['molecule_element']}-{nearest.get('surface_element')}")
    if row.get("repair_of") or "rigid_repair" in (decoded(row.get("flags"), []) or []):
        tokens.add("修复")
    if "periodic_image_close_contact" in (decoded(row.get("flags"), []) or []):
        tokens.add("自像")
    angle = visible_axis_tilt(row)
    if angle not in (None, ""):
        tokens.add(f"{float(angle):.0f}°")
    return set(terms) <= {s.casefold() for s in tokens}


def in_category(row, category):
    category = {title: key for key, title in CATEGORIES.items()}.get(category, category)
    if category == "all":
        return True
    if category in {"top", "bridge", "hollow"}:
        return row.get("site_type") == {"top": "ontop"}.get(category, category)
    if category == "non_equilibrium":
        return bool(decoded(row.get("training_proposal")))
    if category == "multidentate":
        return len(decoded(row.get("anchor_indices"), []) or []) >= 2
    if category == "unknown_prediction":
        return row.get("model_status") in {"not_evaluated", "failed"}
    if category in CATEGORIES:
        return (row.get("endpoint_classification") or {}).get("category") == category
    raise ValueError("未知构型类别。")


def decoded(value, default=None):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return default
    return default if value is None else value


def relative_file(root, base, value):
    text = str(value or "").replace("\\", "/")
    path = PurePosixPath(text)
    if not text or path.is_absolute() or PureWindowsPath(text).drive:
        raise ValueError(f"后处理文件必须为任务内相对路径：{text}")
    resolved = (base / Path(*path.parts)).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"后处理路径越出任务目录：{text}")
    return resolved.relative_to(root.resolve()).as_posix()


def structure_id(file):
    # A relative path identifies an immutable structure version, including
    # its generation/refinement namespace; moving a whole task preserves it.
    return "structure:" + hashlib.sha256(str(file).encode("utf-8")).hexdigest()[:24]


def generation_goal(metadata):
    """A task can request training geometries even with no refinement at all."""
    config = metadata.get("effective_config") or {}
    return ((metadata.get("exported_selection") or {}).get("research_goal")
            or ((metadata.get("pose_comparison") or {}).get("source") or {}).get("research_goal")
            or (config.get("backend") or {}).get("research_goal") or BackendOptions.research_goal)


def task_for_goal(goal):
    if goal == "training_data":
        return "single_point_energy_forces"
    if goal == "structure_search":
        return "geometry_optimization"
    raise ValueError(f"未识别的科研用途：{goal}。请核对任务记录。")


def _mapped_contact(edge, metadata):
    edge = dict(edge)
    for role in ("molecule", "surface"):
        indices = metadata.get("adsorbate_poscar_indices" if role == "molecule" else "substrate_poscar_indices", [])
        index = edge.get(role + "_index")
        if role + "_poscar_index" not in edge and isinstance(index, int) and 0 <= index < len(indices):
            edge[role + "_poscar_index"] = indices[index]
    return edge


def _annotate(row, state="original", refinement=None):
    if row.get("pose_variant"):
        row["pose_suggested"] = str(row.get("pose_suggested")).lower() == "true"
    for key, default in (("recommendations", []), ("events", []), ("model_agreement", None), ("single_point_scores", {}),
                         ("geometry_summary", {}), ("endpoint_review", {}), ("qualification", {}),
                         ("identity_guard", {}), ("secondary_force_evidence", []), ("endpoint_classification", {}), ("model_rank_evidence", [])):
        if key in row:
            row[key] = decoded(row[key], default)
    row.update(structure_id=structure_id(row["file"]), structure_state=state,
               refinement_id=refinement, recommended=False)
    row.setdefault("candidate_id", Path(row["file"]).stem)
    row["display_id"] = str(row["candidate_id"]) + (f"@{refinement}" if refinement else "")
    return row


def augment_catalog(root, rows, metadata):
    """Add every recorded refinement, including partially completed rounds."""
    root = Path(root).resolve()
    rows = [_annotate(dict(row), row.get("structure_state") or "original", row.get("refinement_id") or None) for row in rows]
    originals = {str(row["candidate_id"]): row for row in rows}
    rounds, warnings = [], []
    manifests = set(root.glob("refinement_*/backend.json"))
    declared = (metadata.get("backend_refinement") or {}).get("manifest")
    if declared:
        try:
            manifests.add(root / relative_file(root, root, declared))
        except ValueError as error:
            warnings.append(str(error))
    for manifest in sorted(manifests):
        try:
            relative_file(root, root, manifest.relative_to(root).as_posix())
            record = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError("backend.json 必须为对象")
            rid = manifest.parent.name
            goal = record.get("research_goal") or (record.get("settings") or {}).get("research_goal") or generation_goal(metadata)
            task = record.get("vasp_task") or task_for_goal(goal)
            rounds.append({"id": rid, "manifest": manifest.relative_to(root).as_posix(),
                           "model_mode": record.get("model_mode", "direct_relax"),
                           "research_goal": goal, "vasp_task": task,
                           "status": record.get("status"), "phase": record.get("phase"),
                           "resumable": is_resumable_screening(record),
                           "error": record.get("error") or record.get("model_skip_reason") or record.get("model_load_error"),
                           "models": record.get("models", []), "counts": record.get("counts", {}),
                           "model_routing": record.get("model_routing", {}),
                           "requested_model_count": len(record.get("settings", {}).get("models", [])),
                           "recommended_directory": manifest.parent.relative_to(root).as_posix() + "/selected",
                           "recommended_count": len(record.get("recommended", []))})
            if record.get("internal_stage"):
                rounds.pop()
                continue
            endpoints = {}
            group_details = {}
            for group in record.get("final_selection", {}).get("groups", []):
                for member in group["members"]:
                    group_details[str(member["candidate_id"])] = {
                        "similarity_group_id": group["id"], "similarity_group_label": group["label"],
                        "group_member_count": group["member_count"],
                        "group_representative_id": group["representative_candidate_id"],
                        "group_representative_energy_eV": group["members"][0]["energy_eV"],
                        "group_soap_distance": member["soap_distance"],
                        "group_height_difference_angstrom": member["height_difference_angstrom"],
                        "group_angle_difference_degrees": member["angle_difference_degrees"]}
            for selected in record.get("recommended", []):
                if selected.get("similarity_group_id"):
                    group_details.setdefault(str(selected["candidate_id"]), {}).update({
                        key:selected.get(key) for key in ("nearest_selected_candidate_id", "nearest_selected_soap_distance", "selection_tier", "selection_explanation",
                                                        "selection_channel", "selection_policy", "model_rank_evidence")})
            for item in record.get("candidates", []):
                if record.get("model_mode") == "single_point":
                    original = originals.get(str(item.get("candidate_id")))
                    if original is not None:
                        original.setdefault("single_point_scores", {})[rid] = {
                            "model_status": "single_point_evaluated" if item["status"] == "evaluated" else item["status"],
                            "model_energy_eV": item.get("energy_eV"),
                            "relative_model_energy_eV": (item["energy_eV"] - record["relative_energy_reference_eV"])
                                if item.get("energy_eV") is not None and record.get("relative_energy_reference_eV") is not None else None,
                            "max_force_eV_per_angstrom": item.get("max_force_eV_per_angstrom"),
                            "model_mode": "single_point", "numerical_converged": None,
                            "research_goal": goal, "vasp_task": task,
                            "prediction_error": item.get("error") or item.get("prediction_reason"),
                            "energy_quantity": "same_system_single_point;not_adsorption_energy",
                            "models": record.get("models", []), "geometry_summary": item.get("geometry_summary"),
                            **group_details.get(str(item.get("candidate_id")), {})}
                    continue
                if not item.get("file"):
                    continue
                cid = str(item.get("candidate_id", ""))
                base = originals.get(cid) or originals.get(str(item.get("parent_candidate_id"))) or {}
                row = deepcopy(base)
                if row.get("pose_variant"):
                    # A later model endpoint is not the rigid initial pose.
                    for key in ("pose_variant", "pose_suggested", "pose_angle", "pose_shift", "pose_source_sha256"):
                        row["initial_" + key] = row.pop(key, None)
                file = relative_file(root, manifest.parent, item["file"])
                row.update(file=file, candidate_id=item.get("candidate_id"),
                           surface_side=item.get("surface_side") or base.get("surface_side"),
                           parent_structure_id=base.get("structure_id"),
                           initial_expected_contacts=decoded(base.get("expected_contacts"), []),
                           model_status=item.get("status"), numerical_converged=item.get("numerical_converged"),
                           model_energy_eV=item.get("energy_eV"), models=record.get("models", []),
                           model_agreement=next((r for r in record.get("model_agreement", {}).get("candidates", [])
                                                 if str(r.get("candidate_id")) == cid), None),
                           events=item.get("events", []), actual_contact_basis="geometric_neighbours_after_pre_relaxation")
                row.update(group_details.get(cid, {}))
                row.update(endpoint_review=item.get("review"), admitted=item.get("admitted"),
                           endpoint_classification=item.get("endpoint_classification"),
                           qualification=item.get("qualification"),
                           identity_guard=item.get("identity_guard"), secondary_force_evidence=item.get("secondary_force_evidence", []),
                           content_sha256=item.get("sha256"), sha256=item.get("sha256"),
                           research_goal=goal, vasp_task=task, selection_refinement_id=rid,
                           model_mode=record.get("model_mode", "direct_relax"), geometry_summary=item.get("geometry_summary"),
                           ranking_evidence=next((r.get("ranking_evidence") for r in record.get("recommended", [])
                                                  if str(r.get("candidate_id")) == cid), None))
                # Original placement diagnostics describe the parent, not a
                # relaxed geometry that may no longer be a rigid rotation.
                for key in ("orientation", "placement_score", "repair_of", "local_environment",
                            "axis_tilt_degrees", "axis_atoms", "axis_elements", "closest_self_image",
                            "azimuth", "tilt", "roll", "min_image_distance"):
                    row["initial_" + key] = row.get(key)
                    row[key] = None
                row["anchor_index"] = row["anchor_element"] = None
                contacts = [_mapped_contact(edge, metadata) for edge in item.get("actual_contacts", [])]
                row["expected_contacts"] = contacts
                row["contact_distances"] = [edge.get("distance") for edge in contacts]
                row["anchor_poscar_indices"] = sorted({edge["molecule_poscar_index"] for edge in contacts
                                                         if edge.get("molecule_poscar_index") is not None})
                row["anchor_indices"] = sorted({edge["molecule_index"] + 1 for edge in contacts if "molecule_index" in edge})
                row["binding_mode"] = item.get("binding_mode", f"actual_{len(row['anchor_indices'])}_anchors")
                row["surface_atoms"] = item.get("surface_atoms", [])
                metrics = item.get("metrics") or {}
                from .contact_quality import fields as contact_quality
                row.update(contact_quality({**row, "endpoint_metrics": metrics}))
                row["endpoint_metrics"] = metrics
                row["nearest_pair"] = _mapped_contact(metrics["nearest_pair"], metadata) if metrics.get("nearest_pair") else None
                row["min_surface_distance"] = (row["nearest_pair"] or {}).get("distance")
                row["closest_self_image"] = metrics.get("closest_self_image")
                row["min_image_distance"] = metrics.get("min_image_distance")
                row["flags"] = [f for f in decoded(base.get("flags"), []) if f != "periodic_image_close_contact"]
                row["flags"].extend(item.get("identity_events", []))
                if "periodic_image_close_contact" in (item.get("flags") or []):
                    row["flags"].append("periodic_image_close_contact")
                if item.get("geometry_reason"):
                    row["flags"].append(item["geometry_reason"])
                if item.get("numerical_converged") is False:
                    row["flags"].append("model_not_converged")
                _annotate(row, "pre_relaxed", rid)
                endpoints[cid] = row
                rows.append(row)
            for order, selected in enumerate(record.get("recommended", [])):
                cid = str(selected.get("candidate_id", ""))
                origin = selected.get("state", "original")
                row = endpoints.get(cid) if origin == "pre_relaxed" else originals.get(cid)
                file = relative_file(root, manifest.parent, selected["file"])
                if row is None:
                    row = _annotate({**selected, "file": file}, origin, rid)
                    rows.append(row)
                row.setdefault("recommendations", []).append({"refinement_id": rid, "file": file,
                    "reason": selected.get("selection_reason"), "state": origin, "order": order,
                    "research_goal": goal, "vasp_task": task,
                    "coverage_regions": selected.get("coverage_regions"),
                    "selection_policy": selected.get("selection_policy"),
                    "selection_explanation": selected.get("selection_explanation")})
                row["recommended"] = True
                row["selection_reason"] = selected.get("selection_reason")
                # Relative energies are meaningful only inside this round's
                # same-model composition/settings group.
                if origin == "pre_relaxed":
                    row["relative_model_energy_eV"] = selected.get("relative_primary_model_energy_eV")
                    row["energy_quantity"] = selected.get("energy_quantity")
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
            warnings.append(f"{manifest.name} / {manifest.parent.name}：{error}")
    active = Path(str(declared)).parent.name if declared else (rounds[-1]["id"] if rounds else None)
    # Default recommendations come from the declared active round. Older
    # rounds remain discoverable instead of being silently overwritten.
    current = next((item for item in rounds if item["id"] == active), None)
    for row in rows:
        if row["structure_state"] == "original" and current:
            row.update(research_goal=current["research_goal"], vasp_task=current["vasp_task"],
                       selection_refinement_id=active)
        elif not row.get("research_goal"):
            row["research_goal"] = generation_goal(metadata)
            row["vasp_task"] = task_for_goal(row["research_goal"])
        if row["structure_state"] == "original" and active in row.get("single_point_scores", {}):
            row.update(row["single_point_scores"][active])
            row["selection_reason"] = next((item["reason"] for item in row.get("recommendations", []) if item["refinement_id"] == active), None)
        row["active_recommended"] = any(r["refinement_id"] == active for r in row.get("recommendations", []))
        if row.get("structure_state") == "pre_relaxed" and not row.get("endpoint_classification") and row.get("endpoint_review"):
            from .endpoint_review import classify_endpoint
            row["endpoint_classification"] = classify_endpoint(row["endpoint_review"],
                numerical_converged=row.get("numerical_converged"), events=row.get("events", ()))
        row["needs_review"] = bool(decoded(row.get("flags"), []) or row.get("events")
                                   or (row.get("model_agreement") or {}).get("rank_span", 0))
    return rows, {"refinement_runs": rounds, "active_refinement": active, "generation_goal": generation_goal(metadata),
                  "catalog_warnings": warnings,
                  "default_view": "all" if metadata.get("exported_selection") else
                                  "recommended" if any(r["active_recommended"] for r in rows) else "original"}


def screening_summary(result, rows):
    """Explain the active shortlist and actual model use without reading poses."""
    original_count = result.get("stats", {}).get("accepted", 0)
    from .coverage_assessment import coverage_text
    coverage = [coverage_text(result["coverage_assessment"])] if result.get("coverage_assessment") else []
    active = next((item for item in result.get("refinement_runs", [])
                   if item["id"] == result.get("active_refinement")), None)
    if result.get("stats", {}).get("status") == "exported_subset":
        endpoints = sum(row.get("structure_state") == "pre_relaxed" for row in rows)
        return [f"独立选样集合 {len(rows)} 个，可直接浏览；其中模型终点 {endpoints} 个，原始几何 {len(rows) - endpoints} 个。"]
    if active is None:
        return [f"候选库 {original_count} 个；尚无推荐选样记录。", *coverage]
    count = active.get("recommended_count", 0)
    counts = active.get("counts", {})
    attempts = counts.get("model_relaxation_attempts", 0)
    if active.get("models"):
        models = "、".join(item.get("name") or item.get("kind", "未命名模型") for item in active["models"])
        evaluations = counts.get("model_energy_force_evaluations")
        if counts.get("model_single_point_reused"):
            ml = f"复用既有 ML 单点分数 {counts['model_single_point_reused']} 个：{models}；本轮新增模型调用 0 次。"
        elif evaluations == 0:
            ml = f"ML 模型已加载：{models}；成功能量/力计算 0 次，尚无有效 ML 评估。"
        else:
            calls = f"；成功能量/力计算 {evaluations} 次" if evaluations is not None else "；成功计算次数未记录"
            state = "ML 已执行" if evaluations is not None else "ML 模型已加载"
            if active.get("model_mode") == "single_point":
                ml = (f"ML 单点已执行：{models}；成功 {counts.get('model_single_point_successes', 0)}"
                      f"/{counts.get('original_candidates', 0)} 个；失败 {counts.get('model_single_point_failures', 0)} 个{calls}；坐标未改变。")
            else:
                ml = f"{state}：{models}；预弛豫尝试 {attempts} 个，数值收敛 {counts.get('numerical_converged', 0)} 个{calls}。"
    elif active.get("requested_model_count"):
        ml = "ML 请求未完成：" + (active.get("error") or label(active.get("status"), "未记录原因"))
    elif active.get("model_mode") == "single_point" and not counts.get("descriptor_candidates"):
        ml = "ML 未启用，依据几何核验结果选样。能量和力未知。"
    else:
        ml = "ML 未启用；本轮推荐依据为 SOAP 几何多样性，未计算模型能量。"
    lines = [f"重点查看：推荐 {count} 个；候选库 {original_count} 个用于追溯。", ml,
             f"推荐 POSCAR 目录：{Path(result['output']) / active['recommended_directory']}"]
    lines.extend(coverage)
    current_endpoints = [row for row in rows if row.get("structure_state") == "pre_relaxed"
                         and row.get("refinement_id") == active["id"]]
    reactive = sum(bool((row.get("endpoint_classification") or {}).get("reactive")) for row in current_endpoints)
    nonphysical = sum(bool((row.get("endpoint_classification") or {}).get("nonphysical")) for row in current_endpoints)
    if reactive or nonphysical:
        lines.append(f"另存终点：反应性几何 {reactive} 个，非物理结构 {nonphysical} 个；"
                     "可切换对应视图复核。反应性终点不作为原目标完整分子的推荐结果。")
    routing = active.get("model_routing", {})
    if routing.get("decisions"):
        lines.append(f"模型分流：注册 {routing['requested_count']} 个，适用 {routing['selected_count']} 个。"
                     + ("本体系无匹配模型，已改为几何多样性选样。" if routing.get("fallback") else ""))
        from .model_routing import routing_messages
        messages = routing_messages(routing)
        lines.extend(messages[1:] if len(routing["decisions"]) > 8 else messages)
    recommended = view_rows(rows, "recommended", active=result.get("active_refinement"))
    endpoints = sum(row.get("structure_state") == "pre_relaxed" for row in recommended)
    if endpoints:
        lines.append(f"推荐集合包含 {endpoints} 个模型终点和 {len(recommended) - endpoints} 个原始几何探索起点；状态分别标明。")
    elif recommended and active.get("research_goal") == "training_data":
        lines.append("科研用途：训练数据准备；推荐 VASP 单点能量/力标注，保留原始非平衡构型，未做模型预优化。")
        lines.append("按几何多样性及可用预测能量/受力区域选样；预测失败或未计算的有效几何保留探索机会，不代表已测得训练价值。")
    elif recommended and active.get("model_mode") == "single_point":
        unknown = sum(row.get("model_status") != "single_point_evaluated" for row in recommended)
        lines.append(f"推荐为原始几何；其中 {unknown} 个预测未知，按几何保留。未做预优化，不表示优化收敛。")
    elif recommended:
        lines.append("本轮推荐均为原始几何结构，按 SOAP 多样性选择；没有模型终点入选。")
    if counts.get("similarity_groups"):
        if active.get("model_mode") == "screen_relax":
            lines.append(f"实际终点分组：合格 {counts.get('admitted_endpoints', 0)} 个，{counts['similarity_groups']} 组；"
                         f"另有 {counts.get('review_endpoints', 0)} 个预优化结果待检查。")
        else:
            lines.append(f"实际环境与姿态分组：{counts.get('grouped_candidates', 0)} 个描述符池成员，{counts['similarity_groups']} 组；每组最多推荐一个。"
                         f"其余 {counts.get('ungrouped_candidates', 0)} 个已打分候选保留在库中。")
    if active.get("model_mode") == "screen_relax" and not recommended:
        lines.append("本轮尚无合格推荐；未收敛、身份变化和审核未通过项保留在模型终点／待检查视图，不补满名额。")
    if active.get("status") != "completed":
        lines.append(f"后处理状态：{label(active.get('status'))}；{active.get('error') or '可查看已保存结果。'}")
    return lines


def view_rows(rows, view="all", refinement=None, active=None, *, rounds=()):
    if view not in VIEWS:
        raise ValueError("结果视图：" + ", ".join(VIEWS))
    visible = [row for row in rows if
            (not refinement or view in {"original", "groups"} or row.get("refinement_id") == refinement
             or any(r["refinement_id"] == refinement for r in row.get("recommendations", [])))
            and (view in {"all", "groups"} or view == "original" and row.get("structure_state", "original") == "original"
                 or view == "endpoints" and row.get("structure_state") == "pre_relaxed"
                 or view == "reactive" and (row.get("endpoint_classification") or {}).get("reactive")
                 or view == "nonphysical" and (row.get("endpoint_classification") or {}).get("nonphysical")
                 or view == "review" and row.get("needs_review")
                 or view == "recommended" and any(r["refinement_id"] == (refinement or active)
                                                   for r in row.get("recommendations", [])))]
    target = refinement or active
    # Some rounds only contain endpoints. Their original geometries still
    # have a purpose, even when no score or recommendation exists for them.
    source = next((item for item in rounds if item["id"] == target), None)
    result = []
    for row in visible:
        if view == "groups" and row.get("structure_state") == "pre_relaxed" and target and row.get("refinement_id") != target:
            continue
        scores = row.get("single_point_scores", {})
        if target is not None and row.get("structure_state") == "original" and scores:
            row = dict(row)
            for key in ("model_status", "model_energy_eV", "relative_model_energy_eV", "max_force_eV_per_angstrom",
                        "model_mode", "numerical_converged", "energy_quantity", "models", "geometry_summary",
                        "research_goal", "vasp_task", "prediction_error", "coverage_regions", "selection_policy",
                        "similarity_group_id", "similarity_group_label", "group_member_count", "group_representative_id",
                        "group_representative_energy_eV", "group_soap_distance", "group_height_difference_angstrom",
                        "group_angle_difference_degrees", "nearest_selected_candidate_id", "nearest_selected_soap_distance", "selection_tier", "selection_explanation"):
                row.pop(key, None)
            row.update(scores.get(target, {}))
            row["selection_reason"] = None
        if view == "groups" and (not row.get("similarity_group_id") or
                str(row.get("group_representative_id")) != str(row.get("candidate_id"))):
            continue
        selected_round = row.get("refinement_id") if row.get("structure_state") == "pre_relaxed" else target
        if selected_round and selected_round != row.get("selection_refinement_id"):
            row = dict(row, selection_refinement_id=selected_round)
        recommendation = next((item for item in row.get("recommendations", []) if item["refinement_id"] == selected_round), None)
        if recommendation:
            row = dict(row, selection_reason=recommendation["reason"],
                       **{key: recommendation[key] for key in ("research_goal", "vasp_task", "coverage_regions", "selection_policy", "selection_explanation")
                          if key in recommendation})
        if source and row.get("structure_state") == "original" and source.get("research_goal"):
            goal = source["research_goal"]
            task = source.get("vasp_task") or task_for_goal(goal)
            if row.get("research_goal") != goal or row.get("vasp_task") != task:
                row = dict(row, research_goal=goal, vasp_task=task)
        result.append(row)
    if view == "recommended" and any(row.get("model_mode") in {"single_point", "screen_relax"} for row in result):
        result.sort(key=lambda row: next((item.get("order", 0) for item in row.get("recommendations", [])
                                         if item["refinement_id"] == target), 0))
    return result


def energy_series(rows, refinement):
    """Return comparable model totals grouped by round, weight and geometry stage."""
    if not refinement:
        return {}
    series = {}
    for row in rows:
        state = row.get("structure_state", "original")
        if state == "original":
            record = row.get("single_point_scores", {}).get(refinement, {})
        elif state == "pre_relaxed" and row.get("refinement_id") == refinement:
            record = row
        else:
            continue
        models = record.get("models") or []
        if not models:
            continue
        try:
            energy = float(record["model_energy_eV"])
        except (KeyError, ValueError, TypeError):
            continue
        if not math.isfinite(energy):
            continue
        model = models[0]
        model_name = model.get("name") or model.get("kind") or "首选模型"
        step = "几何初态单点" if state == "original" else "预优化终点"
        key = f"{model_name} · {step} · {refinement}"
        series.setdefault(key, []).append(energy)
    return series
