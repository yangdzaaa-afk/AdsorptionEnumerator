"""Chinese presentation labels; machine-readable result records stay intact."""

import json
import math
import re


LABELS = {
    "primary_model_low_energy": "主模型低能代表", "secondary_model_low_energy": "额外模型低能代表",
    "intact_endpoint": "目标连接保持", "dissociated_endpoint": "内部断键（几何判据）",
    "hydrogen_transfer_endpoint": "氢归属变化（几何判据）", "connectivity_changed_endpoint": "分子连接变化",
    "reactive_history_endpoint": "轨迹存在反应性事件，末态连接恢复或待核实",
    "desorption_endpoint": "脱附趋势", "nonphysical_endpoint": "非物理结构",
    "identity_unknown_endpoint": "目标身份未知", "unconverged_endpoint": "未收敛，连接未见变化",
    "contact_migrated_endpoint": "实际接触改变（含迁移候选）", "review_endpoint": "其他待复核终点",
    "qualification": "构型证据等级", "geometry_valid": "几何检查通过", "geometry_rejected": "几何检查未通过",
    "ML_converged": "模型数值收敛", "ML_reviewed": "模型终点审核通过", "DFT_validated": "独立 DFT 验证",
    "internal_proposal": "表面内部取向来源", "internal_geometry_change": "内部几何变化",
    "constrained_internal": "锚点固定的内部构象", "molecular_field": "分子力场诊断",
    "fixed_internal_repair_disabled": "保持内部提案的固定原子，未进行整体移动修复",
    "molecular_energy_change_kcal_mol": "相对父构型的分子内能量变化（kcal/mol）",
    "force_field_optimizer_converged": "分子力场拟合收敛", "anchors_fixed": "保持固定的接触锚点",
    "fit_budget_exhausted": "内部拟合预算用尽，已保留部分结果",
    "model_evaluation_budget": "单点评价预算用尽，保留几何候选",
    "outside_geometry_preselection": "几何预选池之外，预测未知",
    "geometry_only": "纯几何，未调用模型",
    "geometry_only_coverage": "按实际几何类别覆盖选样",
    "manual_choice": "研究者锁定的构型",
    "periodic_image_close_contact": "分子周期副本短接触，建议核对覆盖度或扩胞",
    "molecular_graph_unverified": "未能从坐标核实分子连接，请检查断连、键长和电荷",
    "independent_geometry_exploration": "独立几何探索，不受初态能量窗口限制",
    "all_valid_training_geometries": "全部有效训练构型，未经能量筛除",
    "training_proposal": "非平衡扰动来源", "internal_deformation": "分子内部形变",
    "adsorbate_max_force_eV_per_angstrom": "吸附物最大原子力（eV/Å）",
    "interface_max_force_eV_per_angstrom": "界面基底最大原子力（eV/Å）",
    "training_prediction_unknown": "保留预测未知的有效几何，供标注探索",
    "training_energy_force_coverage": "覆盖不同预测能量和受力区域",
    "training_geometry_coverage": "覆盖不同接触、姿态或内部构象",
    "training_SOAP_diversity": "补充局部界面结构多样性",
    "training_data": "势函数训练数据准备", "structure_search": "较优吸附构型搜索",
    "single_point_energy_forces": "VASP 单点能量和力标注",
    "geometry_optimization": "VASP 几何优化",
    "not_evaluated": "未计算，预测未知",
    "unknown": "未知", "research_goal": "科研用途", "vasp_task": "建议 VASP 任务",
    "prediction_status": "模型预测状态", "prediction_error": "模型预测缺失原因",
    "coverage_regions": "覆盖区域", "selection_policy": "选样策略",
    "no_qualified_endpoints": "尚无通过终点审核的候选",
    "reviewed_endpoint_group": "通过数值与身份审核的不同终点组代表",
    "required_surface_contact_missing": "未满足本任务要求的表面接触",
    "molecular_connectivity_changed": "分子连接或氢归属改变",
    "molecular_identity_unverified": "分子身份尚未核实",
    "fixed_layer_moved": "固定层发生位移", "large_surface_reconstruction": "基底位移超过任务阈值",
    "invalid_endpoint_coordinates": "终点坐标无效", "internal_atom_overlap": "分子内部原子重叠",
    "adsorption_side_changed": "吸附物转移到另一表面侧",
    "single_candidate_no_ranking_evidence": "仅一个合格候选，缺少候选间排序证据",
    "multiple_reviewed_candidates": "已比较多个审核通过的候选",
    "group_global_minimum": "全库最低单点能量所在组的代表",
    "group_target_contact_minimum": "优先接触等级中的最低模型能量代表",
    "group_low_energy_diversity": "能量窗口内的不同构型组代表",
    "group_exploration": "较高能量窗口内的不同构型组探索代表",
    "primary": "主要推荐", "exploration": "探索补充",
    "original_scored": "ML 单点已评估的几何初态", "single_point_evaluated": "单点计算完成，未优化",
    "single_point_global_minimum": "全库最低单点能量",
    "single_point_low_energy_SOAP_diversity": "较低单点能量与结构多样性",
    "single_point_contact_class_minimum": "接触类别最低单点能量代表",
    "single_point_exploration": "保留不同接触方式的探索结构",
    "original": "几何初态", "pre_relaxed": "模型预弛豫终点",
    "original_model_bypass": "保留的几何探索起点", "original_diversity": "几何多样性起点",
    "single": "单齿", "pair": "双齿", "pair_cross_center": "双齿跨中心",
    "pair_chelate_same_center": "双齿同中心", "chelate_same_center": "双齿同中心",
    "pair_chelate": "双齿同中心",
    "cross_center": "双齿跨中心", "pi": "π 接触", "ring": "环面接触",
    "free": "自由取向", "triple": "三齿", "top": "上表面", "bottom": "下表面", "both": "双面",
    "additional_close_contact": "额外近距离接触", "additional_close_contacts": "额外近距离接触",
    "rigid_repair": "已作刚体几何修复", "rigid_repair_failed": "刚体修复未通过",
    "expected_contact_long": "预期接触偏长", "expected_contact_short": "预期接触偏短",
    "hydrogen_bond_direction_unknown": "氢键方向未确定", "hydrogen_bond_direction_deviation": "氢键方向偏离",
    "periodic_copy_contact": "接近周期镜像", "extreme_interface_overlap": "界面严重重叠",
    "unintended_interface_overlap": "非预期界面重叠", "model_not_converged": "模型尚未收敛",
    "internal_dissociation": "分子内部解离", "hydrogen_transfer": "氢转移", "desorption_trend": "脱附趋势",
    "edge_exposed": "暴露边缘", "nonplanar_or_step_patch": "非平面或台阶区域",
    "long_delaunay_edge": "较长的三角剖分边", "side_patch": "侧向表面区域", "area_sample": "区域采样",
    "surface_donor_geometry_inferred": "由几何推断表面供氢方向",
    "unanchored_weak_contact_prior": "无指定锚点的弱接触假设", "cooperative_face_prior": "协同面接触假设",
    "contact_prior_residual": "接触拟合存在偏差", "invalid_chemical_anchor": "不适用的配位锚点",
    "surface_bound_h_not_sigma_center": "表面结合氢不作普通配位中心",
    "completed": "已完成", "completed_with_errors": "已完成，部分步骤失败",
    "completed_with_model_skips": "已完成，部分模型步骤跳过", "converged": "数值收敛",
    "step_limit": "达到预弛豫步数上限", "failed": "失败", "cancelled": "已停止",
    "identity_guard_stopped": "目标连接持续变化，提前停止并保留",
    "running": "运行中", "pending": "等待中", "evaluated": "已计算", "accepted": "已保留",
    "flagged": "带标记保留", "no_valid_candidates": "没有通过检查的候选",
    "exported_subset": "已导出的选样集合", "backend_incomplete": "后处理未完整完成",
    "geometric_diversity_with_model_bypass": "保留模型筛选之外的几何多样性",
    "spare_budget_original_geometric_diversity": "剩余名额补充几何多样性",
    "lowest_available_priority_in_contact_class": "接触类别代表，优先采用可用排序",
    "SOAP_farthest_point_within_retained_candidates": "SOAP 差异最大的代表构型",
    "model_rank_disagreement": "模型排名存在分歧", "model_bypass": "保留模型之外的探索起点",
    "stratum_uncertain": "不确定分层的代表", "stratum_representative": "分层代表",
    "uncertain": "不确定项", "ranked_or_seeded": "按排序或随机种子选取",
    "azimuth": "方位角", "tilt": "倾角", "roll": "自转角", "angles": "角度",
    "distance_scale": "距离倍率", "normal": "表面法向", "rotation": "旋转",
    "distance_plan": "初始距离计划", "distance_prior": "初始距离依据", "distance_policy": "初始距离策略",
    "covalent_sum": "共价半径和", "vdw_sum": "范德华半径和", "explicit_target": "显式指定距离",
    "hydrogen_bond_H_acceptor": "氢···受体距离先验", "base_distance": "基准距离",
    "radii_angstrom": "元素半径/Å", "environment_nonbonded": "非成键环境探索",
    "fallback_reason": "回退原因", "limiting_clearance": "决定高度的净空限制对",
    "translation": "平移", "attempt": "尝试次数", "reason": "原因", "method": "方法",
    "outward_shift": "向外平移距离", "rotation_degrees": "旋转角度",
    "angle_deg": "角度", "axis": "旋转轴", "quaternion": "旋转四元数",
    "matrix": "旋转矩阵", "rigid_repair_transform": "刚体修复变换",
}


def label(value, default="未记录"):
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return "是" if value else "否"
    text = str(value)
    if text in LABELS:
        return LABELS[text]
    match = re.fullmatch(r"actual_(\d+)_anchors_(\d+)_centers", text)
    if match:
        return f"实际 {match[1]} 个结合原子／{match[2]} 个表面中心"
    return text


def flags_text(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            value = [value]
    if isinstance(value, dict):
        value = [key for key, enabled in value.items() if enabled]
    return "、".join(label(item) for item in (value or [])) or "无"


def pose_advice(pose):
    """Explain the saved decision. Never rerun the predictor or infer an energy."""
    choice = pose.get("suggestion") or "original"
    if choice != "original":
        from .pose_versions import POSE_LABELS
        return f"邻例提示「{POSE_LABELS.get(choice, '未知版本')}」"
    review = pose.get("coordination_review") or {}
    env = pose.get("environment") or {}
    variants = pose.get("variants") or {}
    refs = review.get("references")
    if refs == 0:
        return "无相同 C 接触数的参考，建议保留原位"
    if review.get("within_bounds") is False:
        return "金属配位超出参考范围，建议保留原位"
    if review.get("review_suggestion") not in (None, "original"):
        return "未通过原任务的几何或接触检查，建议保留原位"
    if variants and not any(v.get("allowed") for v in variants.values()):
        return "无通过几何检查且不重复的修正版，保留原位"
    if env.get("supported") is False:
        total = f"同类共 {refs} 例，" if refs is not None else ""
        return f"{total}相近样本不足（{env.get('support_count', '—')}/12），建议保留原位"
    if env.get("supported") and review.get("model_suggestion") == "original":
        return "邻例提示保留原位：预计几何收益或支持票数不足"
    return "邻例提示「原始构型」"


def _co_axis(row):
    """Display C→O while keeping the saved 1→2 angle and molecular indices intact."""
    elements = row.get("axis_elements")
    if isinstance(elements, str):
        elements = json.loads(elements)
    if elements not in (["C", "O"], ["O", "C"]):
        raise ValueError
    tilt = float(row["axis_tilt_degrees"])
    if not 0 <= tilt <= 180:
        raise ValueError
    carbon = elements.index("C")
    return (180 - tilt if carbon else tilt), carbon


def visible_axis_tilt(row):
    """One convention for result cells, sorting, search and inspection."""
    if not row.get("pose_variant"):
        return row.get("axis_tilt_degrees")
    try:
        return _co_axis(row)[0]
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _pose_measurements(row):
    """Match measured C contacts by POSCAR partner and *source* lattice image."""
    def field(key):
        value = row.get(key)
        return json.loads(value) if isinstance(value, str) and value else value

    tilt, carbon = _co_axis(row)
    representation = field("cell_representation")
    wraps = representation["substrate_image_shifts"] if representation else None
    distances = {}
    for edge in field("contact_assessments") or []:
        if edge["molecule_index"] != carbon:
            continue
        partner = edge["surface_poscar_index"]
        if not isinstance(partner, int) or partner < 1:
            raise ValueError
        wrap = wraps[partner - 1] if wraps is not None else (0, 0, 0)
        image = tuple(a - b for a, b in zip(edge["image"], wrap, strict=True))
        distance = float(edge["distance"])
        key = (partner, image)
        if (len(image) != 3 or any(type(i) is not int for i in image)
                or not math.isfinite(distance) or distance <= 0 or key in distances):
            raise ValueError
        distances[key] = distance
    return tilt, distances


def pose_difference_lines(reference, current, metal):
    """Show actual, signed changes, not target distances or a nearest-pair swap."""
    def change(title, before, after, unit):
        delta = after - before
        if abs(delta) < 1e-10:
            difference = "不变"
        elif abs(delta) < 1e-6:
            difference = f"{delta:+.2g}{unit}"
        else:
            difference = f"{delta:+.6f}{unit}"
        return f"{title}  {before:.6f} → {after:.6f}{unit}  ({difference})"

    try:
        a, start = _pose_measurements(reference)
        b, end = _pose_measurements(current)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return ["缺少可核对的实测记录，未计算差值。"]
    lines = [change("C→O 倾角", a, b, "°")]
    for partner, image in sorted(start.keys() & end.keys()):
        key = partner, image
        offset = "[" + ",".join(map(str, image)) + "]" if any(image) else ""
        lines.append(change(f"C–{metal} #{partner}{offset}", start[key], end[key], " Å"))
    if start.keys() != end.keys():
        lines.insert(1, "部分接触的原子或源胞镜像不一致，仅比较匹配项。")
    elif not start:
        lines.append("没有可配对的 C 目标接触。")
    return lines


def geometry_evidence_lines(row):
    """Present measured coordinates separately from the requested sampling grid."""
    def field(key):
        value = row.get(key)
        if not isinstance(value, str) or not value:
            return value
        try:
            return json.loads(value)
        except ValueError:
            return None

    lines = []
    angle = visible_axis_tilt(row)
    if angle not in (None, ""):
        elements = field("axis_elements") or ("", "")
        if row.get("pose_variant"):
            carbon = elements.index("C")
            lines.append(f"实测 C{carbon + 1}→O{2 - carbon} 与朝外采样方向夹角 {angle:.6f}°")
        else:
            lines.append(f"实测 {elements[0]}1→{elements[1]}2 与朝外采样方向夹角 {float(angle):.2f}°")
    if row.get("tilt") not in (None, ""):
        lines.append(f"提案倾角 {float(row['tilt']):.2f}°（采样参数）")
    image = field("closest_self_image")
    if isinstance(image, dict) and image.get("distance") is not None and "image" in image and (
            image.get("poscar_pair") or image.get("atom_pair")):
        prefix = "POSCAR" if image.get("poscar_pair") else "分子"
        i, j = image.get("poscar_pair") or image["atom_pair"]
        lines.append(f"最近自像 {prefix} #{i}···#{j} {image['image']}，{float(image['distance']):.4f} Å")
    for warning in ("periodic_image_close_contact", "molecular_graph_unverified"):
        if warning in (field("flags") or []):
            lines.append(label(warning))
    other = field("alternate_target_ids")
    if other and row.get("structure_state") != "pre_relaxed":
        ids = ", ".join(map(str, other[:8]))
        lines.append(f"同一几何另有 {len(other)} 种目标记录。原任务台账编号 {ids}")
    if row.get("nearest_unexpected_pair") and row.get("structure_state") != "pre_relaxed":
        pair = field("nearest_unexpected_pair")
        if isinstance(pair, dict) and all(pair.get(k) is not None for k in ("molecule_element", "surface_element", "distance")):
            lines.append(f"额外近邻 {pair['molecule_element']}···{pair['surface_element']} {float(pair['distance']):.3f} Å")
    if row.get("reference_site_id") and row.get("structure_state") != "pre_relaxed":
        coords = field("reference_position")
        point = ""
        if isinstance(coords, (list, tuple)) and len(coords) == 3:
            point = "\n(" + ", ".join(f"{x:.3f}" for x in coords) + ") Å"
        lines.append(f"参考起点 {row['reference_site_id']}{point}")
    return lines


def endpoint_evidence_lines(row):
    """Shared concise explanation for desktop and terminal result details."""
    lines = []
    outcome = row.get("endpoint_classification") or {}
    if outcome:
        lines.append("终点分类：" + label(outcome["category"]) + "；分类依据为几何和轨迹，未验证 DFT 稳定性。")
    review = row.get("endpoint_review") or {}
    if review:
        lines.append("终点审核：" + ("通过" if review["passed"] else "未通过") + "；"
                     + ("、".join(label(code) for code in review["findings"]) or "未发现几何身份异常"))
        for bond in review.get("identity_evidence", {}).get("bond_lengths", []):
            if bond["expected"] and not bond["present"]:
                i, j = bond["atoms"]
                lines.append(f"目标连接变化（分子内编号 {i+1}–{j+1}）："
                             f"{bond['initial_angstrom']:.3f} → {bond['final_angstrom']:.3f} Å。")
    for evidence in row.get("secondary_force_evidence") or []:
        active = evidence.get("active_max_eV_per_angstrom")
        raw = evidence.get("raw_all_atom_max_eV_per_angstrom")
        text = f"末态复核 {evidence.get('model_name') or '额外模型'}：活动力 "
        text += f"{active:.3f} eV/Å" if active is not None else "未记录"
        text += f"；原始全原子最大力 {raw:.3f} eV/Å。" if raw is not None else "。"
        lines.append(text)
    if row.get("qualification"):
        lines.append("证据范围：模型收敛与目标连接分别审核；本轮未验证 DFT 稳定性。")
    return lines


def record_text(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return label(value)
    if isinstance(value, dict):
        return "；".join(f"{label(key)}：{record_text(item)}" for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return "、".join(record_text(item) for item in value) or "无"
    return label(value)
