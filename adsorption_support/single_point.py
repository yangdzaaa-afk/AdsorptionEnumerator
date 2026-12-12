"""Verify accepted geometries, optionally score them and select unchanged POSCARs."""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

from ase import Atoms
import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Poscar

from .descriptors import FeatureStore, contact_class, interface_features
from .energy import compare_model_rankings
from .models import LocalModelCalculator
from .runtime_budget import current_budget, resource_limited, ModelEvaluationBudget, peak_rss_bytes
from .selection_groups import (TRAINING_SELECTION_VERSION, grouped_plan, pose_summary,
                               training_plan, training_pool_ids, search_plan, training_environment, geometry_plan)
from .task_store import atomic_json


VERSION = "budgeted-single-point-1.3"


def accepted_rows(ledger):
    with Path(ledger).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("file") and row.get("reason") is None:
                yield row


def safe_source(run, name):
    path = (run / name).resolve(strict=True)
    if not path.is_relative_to(run):
        raise ValueError("候选文件越出任务目录。")
    return path


def scoring_atoms(structure, metadata, calculator):
    """Preserve substrate/adsorbate roles for model adapters using atom tags."""
    from .geometry import boundary_conditions
    from .surface_input import apply_geometry_mode
    structure = apply_geometry_mode(structure, metadata.get("sampling", {}).get("geometry_mode"))
    boundaries = boundary_conditions(structure)
    atoms = Atoms([str(site.specie) for site in structure], positions=structure.cart_coords,
                  cell=structure.lattice.matrix, pbc=boundaries["calculator_pbc"], calculator=calculator)
    atoms.info["adsorption_boundary_conditions"] = boundaries
    tags = [1] * len(structure)
    flags = structure.site_properties.get("selective_dynamics")
    for index in metadata["substrate_poscar_indices"]:
        if flags is not None and flags[index - 1] is not None and not any(flags[index - 1]):
            tags[index - 1] = 0
    for index in metadata["adsorbate_poscar_indices"]:
        tags[index - 1] = 2
    atoms.set_tags(tags)
    atoms.info["adsorption_identity"] = metadata.get("identity", {})
    return atoms


def descriptor_ids(scores, budget):
    """Keep low energies and observed-pose strata, independent of contact labels."""
    good = [row for row in scores if row["status"] == "evaluated"]
    def rank(row):
        return row["energy_eV"], row["candidate_id"]
    ordered = sorted(good, key=rank)
    groups = defaultdict(list)
    for row in ordered:
        pose = row.get("geometry_summary", {})
        key = json.dumps([pose.get("kind"), pose.get("side"),
                          int((pose.get("angle_degrees") or 0)//15),
                          int(pose.get("height_angstrom", 0)//.35)])
        groups[key].append(row)
    representatives = sorted((rows[0] for rows in groups.values()), key=rank)
    # Guarantee class minima before spending capacity on multiple members.
    chosen = {row["candidate_id"] for row in representatives[:budget]}
    for row in ordered[:max(1, budget // 2)]:
        if len(chosen) >= budget:
            break
        chosen.add(row["candidate_id"])
    depth = 1
    while len(chosen) < min(budget, len(good)):
        added = False
        for key in sorted(groups):
            members = groups[key]
            # Alternate low energy and deterministic spread through each class.
            index = depth // 2 if depth % 2 == 0 else int.from_bytes(
                hashlib.sha256(f"{key}:{depth}".encode()).digest()[:8], "big") % len(members)
            if index < len(members) and members[index]["candidate_id"] not in chosen:
                chosen.add(members[index]["candidate_id"])
                added = True
                if len(chosen) >= budget:
                    break
        depth += 1
        if not added or depth > 2 * len(good):
            for row in ordered:
                if len(chosen) >= budget:
                    break
                chosen.add(row["candidate_id"])
            break
    return chosen


def recommendation_plan(candidates, features, limit, exploration_fraction, **kwargs):
    return grouped_plan(candidates, features, limit, exploration_fraction, **kwargs)


def screen_single_points(run, settings, *, cancel_event=None, log=None, calculator_factory=None, reuse_scores=None,
                         publish_active=True, evaluation_budget=None, primary_reserve=0, fallback_reason=None):
    from .backend_config import skips_soap_and_models
    from .model_routing import route_options, attach_routing
    if skips_soap_and_models(settings.research_goal, settings.screening_strategy, settings.training_output):
        settings = replace(settings, models=())
    settings, routing = route_options(run, settings, injected=calculator_factory is not None)
    training = settings.research_goal == "training_data"
    all_training = training and settings.training_output == "all"
    if not settings.models and not training and settings.screening_strategy == "full_ml":
        if reuse_scores:
            raise ValueError("当前模型不适用，拒绝复用旧分数进行推荐。")
        from .refinement import _refine_result
        return attach_routing(_refine_result(run, settings, cancel_event=cancel_event, log=log, routing=routing), routing)
    run = Path(run).expanduser().resolve(strict=True)
    metadata_path = run / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cached, reuse = None, reuse_scores is not None
    if reuse:
        old_path = (run / reuse_scores).resolve()
        if not old_path.is_relative_to(run):
            raise ValueError("复用轮次必须位于当前任务目录内。")
        cached = json.loads(old_path.read_text(encoding="utf-8"))
        if cached.get("model_mode") != "single_point" or cached.get("status") not in {"completed", "completed_with_errors"}:
            raise ValueError("只能复用已经完成的 ML 单点轮次。")
        if cached.get("settings", {}).get("models") != list(settings.models):
            raise ValueError("模型配置已改变；不能复用其他模型的能量。")
        if settings.models and not routing.get("test_injection"):
            primary = next(item for item in routing["decisions"] if item["decision"] == "primary")
            if not cached.get("models") or primary["checkpoint_sha256"] != cached["models"][0].get("checkpoint_sha256"):
                raise ValueError("模型权重已改变；不能复用旧权重的能量。")
            if (cached.get("model_routing") or {}).get("input") != routing.get("input"):
                raise ValueError("输入身份或适用域已改变；不能复用旧分数。")
        cached_by_id = {item["candidate_id"]:item for item in cached["candidates"]}
        if len(cached_by_id) != len(cached["candidates"]):
            raise ValueError("复用分数中存在重复候选编号。")
    directory = run / ("refinement_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir(exist_ok=False)
    path = directory / "backend.json"
    say = log or (lambda message: None)
    budget = current_budget()
    record = {"version": TRAINING_SELECTION_VERSION if training else VERSION,
              "research_goal": settings.research_goal,
              "vasp_task": "single_point_energy_forces" if training else "geometry_optimization",
              "requested_model_mode": settings.model_mode,
              "status": "running", "phase": "input", "settings": settings.as_dict(),
              "candidates": [], "models": [], "recommended": [], "model_mode": "single_point",
              "scientific_result_qualified": False, "adsorption_energy_calculated": False,
              "DFT_basin_recall_measured": False, "coordinates_changed": False,
              "score_ledger": "single_point_scores.jsonl", "source": "../metadata.json"}
    record["internal_stage"] = not publish_active
    if fallback_reason:
        record["model_load_error"] = fallback_reason
        record["fallback_from_staged_screening"] = True
    if reuse:
        record["score_reuse"] = {"manifest": str(old_path.relative_to(run)), "source_version": cached.get("version"),
                                 "model_evaluations_this_round": 0, "checks": "source_file_and_SHA256_for_every_candidate"}
    started = time.monotonic()
    started_cpu = time.process_time()
    evaluation_budget = evaluation_budget or ModelEvaluationBudget(settings.model_evaluation_budget)
    if not primary_reserve and len(settings.models) > 1 and settings.model_evaluation_budget is not None:
        primary_reserve = max(1, settings.model_evaluation_budget // 4)
    scores, successful_calls = [], 0

    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("候选核验与选样已取消，已有记录保留。")

    def publish():
        good = sum(item["status"] == "evaluated" for item in scores)
        record.update(elapsed_seconds=time.monotonic() - started,
                      counts={"original_candidates": record.get("candidate_count", 0),
                              "descriptor_candidates": record.get("descriptor_count", 0),
                              "model_single_point_attempts": 0 if reuse else sum(bool(i.get("model_attempted")) for i in scores),
                              "model_single_point_successes": 0 if reuse else good,
                              "model_single_point_reused": good if reuse else 0,
                              "model_single_point_available": good,
                              "model_single_point_failures": sum(i["status"] == "failed" and i["geometry_valid"] for i in scores),
                              "source_identity_failures": sum(not i["geometry_valid"] for i in scores),
                              "model_single_point_unknown": sum(i["status"] == "not_evaluated" for i in scores),
                              "model_relaxation_attempts": 0, "model_energy_force_evaluations": successful_calls,
                              "model_secondary_single_point_attempts": record.get("secondary_single_point_attempts", 0),
                              "model_tuning_evaluations": evaluation_budget.channels.get("cpu_tuning", 0),
                              "numerical_converged": 0, "eligible_endpoint_groups": 0,
                              "recommended": len(record["recommended"])})
        record["model_evaluation_budget"] = evaluation_budget.summary()
        record["counts"]["model_energy_force_evaluations"] += record.get("secondary_backend_evaluations", 0)
        record["process_resources"] = {"cpu_seconds": time.process_time()-started_cpu,
            "peak_rss_bytes": peak_rss_bytes(), "scope": "controller_process;model_worker_cost_separate"}
        if record.get("final_selection") and not training:
            record["counts"]["similarity_groups"] = record["final_selection"]["group_count"]
            record["counts"]["grouped_candidates"] = record["descriptor_count"]
            record["counts"]["ungrouped_candidates"] = record["candidate_count"]-record["descriptor_count"]
        if budget is not None:
            record["runtime_resources"] = budget.summary()
        if not record["recommended"]:
            record["screening_basis"] = "selection_pending"
        elif training:
            record["screening_basis"] = "training_ML_regions_and_SOAP_diversity" if good else "training_geometry_diversity"
        else:
            record["screening_basis"] = "ML_single_point_and_SOAP_diversity" if good else "geometry_diversity"
        record["candidates"] = scores
        atomic_json(path, record)
        if not publish_active:
            return
        if metadata.get("backend_refinement") and record["status"] not in {"completed", "completed_with_errors"}:
            return
        summary = {"version": record["version"], "status": record["status"], "model_mode": "single_point",
                   "research_goal": settings.research_goal, "vasp_task": record["vasp_task"],
                   "manifest": str(path.relative_to(run)), "recommended_count": len(record["recommended"]),
                   "selection_directory": str(directory.relative_to(run) / "selected"),
                   "requested_models": len(settings.models), "loaded_models": 0 if reuse else len(record["models"]),
                   **record["counts"], "basis": record["screening_basis"],
                   "error": record.get("error") or record.get("model_load_error")}
        metadata["backend_refinement"] = summary
        atomic_json(metadata_path, metadata)
        atomic_json(run / "recommendations.json", {**summary, "models": record["models"],
                                                   "recommended": record["recommended"]})

    publish()
    try:
        ledger = run / Path(metadata.get("candidate_ledger", "candidate_ledger.jsonl")).name
        total = sum(1 for _ in accepted_rows(ledger))
        record["candidate_count"] = total
        geometry_rows = []
        if total:
            first_row = next(accepted_rows(ledger))
            first_geometry = Poscar.from_file(safe_source(run, first_row["file"]), check_for_potcar=False).structure
            first_slab = Structure.from_sites([first_geometry[i-1] for i in metadata["substrate_poscar_indices"]], to_unit_cell=False)
            from .surface_input import apply_geometry_mode
            first_slab = apply_geometry_mode(first_slab, metadata.get("sampling", {}).get("geometry_mode"))
            first_symbols = [str(first_geometry[i-1].specie) for i in metadata["adsorbate_poscar_indices"]]
            for row in accepted_rows(ledger):
                check_cancel()
                geometry_rows.append({"candidate_id": row["candidate_id"], "contact_class": contact_class(row),
                    "contact_status": row.get("contact_status", "unknown"),
                    "conformer_id": row.get("conformer_id"), "status": "not_evaluated",
                    "geometry_summary": pose_summary(row["coords"], first_slab, first_symbols, row.get("surface_side", "top")),
                    "training_environment": training_environment(row, first_symbols, first_slab)})
        exploration_count = max(1, math.ceil(max(settings.selection_budget, settings.relaxation_budget) * settings.bypass_fraction))
        exploration_ids = training_pool_ids(geometry_rows, min(settings.descriptor_budget, exploration_count), cancel_event=cancel_event)
        if settings.screening_strategy == "geometry_ml":
            model_ids = training_pool_ids(geometry_rows, settings.descriptor_budget, cancel_event=cancel_event)
        else:
            model_ids = {row["candidate_id"] for row in geometry_rows}
        # The explicit allowance also bounds the geometry preselection, so a
        # small allowance is spent across categories rather than file order.
        if settings.model_evaluation_budget is not None and len(model_ids) > max(0, settings.model_evaluation_budget-primary_reserve):
            model_ids = training_pool_ids([row for row in geometry_rows if row["candidate_id"] in model_ids],
                                         max(0, settings.model_evaluation_budget-primary_reserve), cancel_event=cancel_event)
        record.update(screening_strategy=settings.screening_strategy,
                      geometry_preselection_ids=sorted(model_ids), independent_exploration_ids=sorted(exploration_ids))
        del geometry_rows
        if not total:
            record["status"] = "no_valid_candidates"
            publish()
            return attach_routing({"manifest": str(path), **record}, routing)
        identity = metadata.get("identity", {})
        if settings.models and (identity.get("molecular_charge") not in {None, 0} or identity.get("spin_multiplicity") not in {None, 1}):
            raise ValueError("当前模型未验证带电或指定自旋体系；原始候选保留，未进行 ML 单点筛选。")
        factory = calculator_factory or (lambda config: LocalModelCalculator(config, cancel_event=cancel_event))
        run_model = bool(not reuse and settings.models and model_ids and settings.model_evaluation_budget != 0)
        if budget is not None:
            budget.expected_evaluations = len(model_ids) if run_model else 0
        if reuse and settings.models:
            record["phase"] = "validate_existing_scores"
            say(f"复用已有单点分数，逐个核对 {total} 个源结构。本轮不加载模型。")
        elif run_model:
            record["phase"] = "model_single_points"
            allowance = settings.model_evaluation_budget if settings.model_evaluation_budget is not None else "未设"
            say(f"单点评价共 {total} 个候选，策略 {settings.screening_strategy}，几何预选 {len(model_ids)}，调用上限 {allowance}。坐标不变。")
            say("正在加载本地 ML 模型…")
        else:
            record["phase"] = "validate_geometries"
            say(f"核对 {total} 个候选的源文件与几何。未调用模型，能量和力未知。")
        with ExitStack() as model_resources, (directory / record["score_ledger"]).open("x", encoding="utf-8") as score_log:
            calculator = None
            if run_model:
                try:
                    calculator = model_resources.enter_context(factory(settings.models[0]))
                except InterruptedError:
                    raise
                except Exception as error:
                    record["model_load_error"] = f"{type(error).__name__}: {error}"
                    say("本地模型未能加载；按几何覆盖继续选样，预测能量和力保持未知。")
            record["models"] = cached["models"][:1] if reuse else [calculator.model_info] if calculator is not None else []
            if reuse and len(settings.models) > 1:
                record["secondary_review"] = "not_repeated_during_score_reselection"
            publish()
            last_publish = time.monotonic()
            evaluated = failed_count = 0
            reference_species, reference_cell = None, None
            for index, row in enumerate(accepted_rows(ledger), 1):
                check_cancel()
                source = safe_source(run, row["file"])
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                if reuse:
                    saved = cached_by_id.get(row["candidate_id"])
                    if not saved or saved.get("source_file") != row["file"] or saved.get("input_sha256") != digest:
                        raise ValueError(f"候选 {row['candidate_id']} 缺少匹配分数或源文件已改变；拒绝复用。")
                from .contact_quality import fields as contact_quality
                item = {**contact_quality(row), "candidate_id": row["candidate_id"], "source_file": row["file"],
                        "contact_class": contact_class(row), "input_sha256": digest,
                        "conformer_id": row.get("conformer_id"), "geometry_valid": False,
                        "status": "failed", "state": "original_scored", "coordinates_changed": False}
                try:
                    if row.get("source_file_sha256") and digest != row["source_file_sha256"]:
                        raise ValueError("源 POSCAR 与生成时散列不符；候选可能已被修改。")
                    structure = Poscar.from_file(source, check_for_potcar=False).structure
                    from .surface_input import apply_geometry_mode
                    structure = apply_geometry_mode(structure, metadata.get("sampling", {}).get("geometry_mode"))
                    species = [str(site.specie) for site in structure]
                    if reference_species is None:
                        reference_species, reference_cell = species, structure.lattice.matrix
                        substrate_ids = [i-1 for i in metadata["substrate_poscar_indices"]]
                        adsorbate_ids = [i-1 for i in metadata["adsorbate_poscar_indices"]]
                        reference_slab = Structure.from_sites([structure[i] for i in substrate_ids], to_unit_cell=False)
                        molecule_symbols = [species[i] for i in adsorbate_ids]
                    if species != reference_species or not np.allclose(structure.lattice.matrix, reference_cell, rtol=0, atol=1e-9):
                        raise ValueError("候选组成、原子顺序或晶胞与本轮体系不符；不混排模型能量。")
                    if not np.allclose(structure.cart_coords[substrate_ids], reference_slab.cart_coords, rtol=0, atol=1e-8):
                        raise ValueError("单点初筛的候选基底坐标不一致，不能共用界面描述符参考。")
                    if not np.allclose(structure.cart_coords[adsorbate_ids], row["coords"], atol=1e-8, rtol=0):
                        raise ValueError("候选台账坐标与实际打分 POSCAR 不一致。")
                    item["geometry_summary"] = pose_summary(row["coords"], reference_slab, molecule_symbols, row.get("surface_side", "top"))
                    item["geometry_valid"] = True
                    if not all_training:
                        item["training_environment"] = training_environment(row, molecule_symbols, reference_slab)
                    for key in ("training_proposal", "internal_deformation"):
                        if key in row:
                            item[key] = row[key]
                    prediction_available = False
                    if reuse:
                        if saved["status"] == "evaluated":
                            energy, maximum_force = float(saved["energy_eV"]), float(saved["max_force_eV_per_angstrom"])
                            if not math.isfinite(energy) or not math.isfinite(maximum_force):
                                raise ValueError("已有单点分数含非有限值。")
                            prediction_available = True
                            for key in ("adsorbate_max_force_eV_per_angstrom", "interface_max_force_eV_per_angstrom"):
                                item[key] = saved.get(key)
                        else:
                            item.update(status=saved["status"], error=saved.get("error"),
                                        prediction_reason=saved.get("prediction_reason"))
                    elif calculator is not None and row["candidate_id"] in model_ids and evaluation_budget.claim("primary", reserve=primary_reserve):
                        item["model_attempted"] = True
                        calculator.single_point_evaluation_budget = evaluation_budget
                        calculator.single_point_evaluation_reserve = primary_reserve
                        atoms = scoring_atoms(structure, metadata, calculator)
                        energy = float(atoms.get_potential_energy())
                        forces = np.asarray(atoms.get_forces(), dtype=float)
                        if not math.isfinite(energy) or forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
                            raise ValueError("模型返回非有限能量或无效原子力。")
                        maximum_force = float(np.linalg.norm(forces, axis=1).max())
                        ads_forces = np.linalg.norm(forces[adsorbate_ids], axis=1)
                        # Interface substrate atoms use periodic distances to
                        # the adsorbate; fixed atoms retain their raw forces.
                        distances = structure.lattice.get_all_distances(structure.frac_coords[substrate_ids], structure.frac_coords[adsorbate_ids])
                        interface = [substrate_ids[i] for i in range(len(substrate_ids)) if distances[i].min() <= settings.soap.get("r_cut", 5.)]
                        item.update(adsorbate_max_force_eV_per_angstrom=float(ads_forces.max()),
                                    interface_max_force_eV_per_angstrom=float(np.linalg.norm(forces[interface], axis=1).max()) if interface else None)
                        prediction_available = True
                    else:
                        item.update(status="not_evaluated", prediction_reason=record.get("model_load_error") or (
                            "geometry_only" if settings.screening_strategy == "geometry" else
                            "outside_geometry_preselection" if row["candidate_id"] not in model_ids else
                            "model_evaluation_budget" if calculator is not None else "no_applicable_model"))
                    if prediction_available:
                        item.update(status="evaluated", energy_eV=energy,
                                    max_force_eV_per_angstrom=maximum_force,
                                    force_quantity="unconstrained_all_atom_maximum")
                except InterruptedError:
                    raise
                except Exception as error:
                    if reuse and saved["status"] == "evaluated":
                        raise ValueError(f"候选 {row['candidate_id']} 的分数/几何核对失败：{error}") from error
                    item["error"] = f"{type(error).__name__}: {error}"
                evaluated += item["status"] == "evaluated"
                failed_count += item["status"] == "failed"
                successful_calls = 0 if reuse else max(getattr(calculator, "calls", 0), evaluated)
                item["model_force_calls_total"] = successful_calls
                scores.append(item)
                score_log.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                score_log.flush()
                if calculator is None and not (reuse and settings.models):
                    say(f"几何核对 {index}/{total}，本项{'通过' if item['geometry_valid'] else '未通过'}。")
                else:
                    say(f"{'分数核对' if reuse else 'ML 单点进度'} {index}/{total}，成功 {evaluated}，失败 {failed_count}，预测未知 {index-evaluated-failed_count}")
                if index == total or time.monotonic() - last_publish >= 10:
                    publish()
                    last_publish = time.monotonic()
                if getattr(calculator, "process", None) is not None and calculator.process.poll() is not None:
                    record["model_load_error"] = "模型进程退出，剩余候选预测未知。"
                    calculator = None
        check_cancel()
        good = [item for item in scores if item["status"] == "evaluated"]
        eligible = [item for item in scores if item["geometry_valid"]]
        if not eligible:
            raise ValueError("没有通过源文件及几何身份核对的候选。")
        pool_budget = settings.descriptor_budget
        chosen_ids = ({row["candidate_id"] for row in eligible} if all_training else
                      training_pool_ids(eligible, pool_budget, cancel_event=cancel_event) if training or not good else
                      descriptor_ids(scores, settings.descriptor_budget))
        if not training and exploration_ids:
            independent = [row for row in eligible if row["candidate_id"] in exploration_ids]
            rest = [row for row in eligible if row["candidate_id"] in chosen_ids and row["candidate_id"] not in exploration_ids]
            remaining = max(0, settings.descriptor_budget-len(independent))
            chosen_ids = {row["candidate_id"] for row in independent} | training_pool_ids(rest, remaining, cancel_event=cancel_event)
        descriptor_ids_selected = set(chosen_ids)
        if training and settings.training_output == "custom":
            chosen_ids = {row["candidate_id"] for row in eligible}
        by_id = {item["candidate_id"]: item for item in eligible}
        minimum = min((item["energy_eV"] for item in good), default=None)
        for item in good:
            item["relative_energy_eV"] = item["energy_eV"] - minimum
        candidates = []
        for row in accepted_rows(ledger):
            if row["candidate_id"] in chosen_ids:
                item = by_id[row["candidate_id"]]
                source = safe_source(run, row["file"])
                if hashlib.sha256(source.read_bytes()).hexdigest() != item["input_sha256"]:
                    raise ValueError("候选文件在单点计算后发生变化；拒绝使用过期能量。")
                candidates.append({**row, **item, "file": row["file"], "energy_eV": item.get("energy_eV"),
                                   "max_force_eV_per_angstrom": item.get("max_force_eV_per_angstrom"),
                                   "status": item["status"], "contact_class": item["contact_class"],
                                   "geometry_summary": item["geometry_summary"]})
        first = Poscar.from_file(run / candidates[0]["file"], check_for_potcar=False).structure
        substrate = [value - 1 for value in metadata["substrate_poscar_indices"]]
        adsorbate = [value - 1 for value in metadata["adsorbate_poscar_indices"]]
        slab = Structure.from_sites([first[i] for i in substrate], to_unit_cell=False)
        from .surface_input import apply_geometry_mode
        slab = apply_geometry_mode(slab, metadata.get("sampling", {}).get("geometry_mode"))
        symbols = [str(first[i].specie) for i in adsorbate]
        geometry_only = settings.screening_strategy == "geometry" or not good
        use_soap = not (all_training or geometry_only)
        record.update(phase="training_coverage_selection" if training else "SOAP_energy_selection" if use_soap else "geometry_selection",
                      selection_pool_count=len(candidates), descriptor_count=0, descriptor_candidate_ids=[],
                      relative_energy_reference_eV=minimum,
                      energy_quantity="same_composition_combined_system_single_point;not_adsorption_energy")
        publish()
        scope = (f"SOAP 池上限 {settings.descriptor_budget}" if use_soap else
                 "保留全部有效初态" if all_training else "按几何覆盖选样，未使用能量排序")
        say(f"候选核验完成，几何有效 {len(eligible)}，进入选样 {len(candidates)}。{scope}。")
        secondary_failed = False
        secondary_winners = set()
        selection_tables = None
        if len(settings.models) > 1 and not reuse:
            from .staged_screening import secondary_scores
            # Review starts with independently sampled geometries, before
            # final selection; primary model winners cannot gate this pool.
            review_pool = sorted(candidates, key=lambda row: (row["candidate_id"] not in exploration_ids, row["candidate_id"]))
            review_pool = review_pool[:max(len(exploration_ids), 3*settings.relaxation_budget)]
            tables, models, calls = secondary_scores(run, review_pool, settings.models[1:], metadata,
                factory, check_cancel, evaluation_budget=evaluation_budget)
            record["models"].extend(models)
            primary_table = [{"candidate_id": row["candidate_id"], "energy_eV": row.get("energy_eV"), "status": row["status"]} for row in candidates]
            record["secondary_evaluations"] = [{"model": config.get("name", config.get("kind")), "evaluations": table}
                                               for config, table in zip(settings.models[1:], tables, strict=True)]
            record["secondary_single_point_attempts"] = calls
            record["secondary_backend_evaluations"] = sum(model.get("single_point_force_evaluations", 0) for model in models)
            record["model_agreement"] = compare_model_rankings([primary_table, *tables])
            selection_tables = [primary_table, *tables]
            for table in tables:
                valid = [row for row in table if row["status"] == "evaluated"]
                if valid:
                    winner = min(valid, key=lambda row: (row["energy_eV"], row["candidate_id"]))["candidate_id"]
                    exploration_ids.add(winner)
                    secondary_winners.add(winner)
                secondary_failed |= any(row["status"] == "failed" for row in table)
        with ExitStack() as resources:
            if not use_soap:
                features = None
                record["descriptor"] = {"policy": "not_needed_for_all_valid_output" if all_training else "observed_geometry_categories_not_SOAP"}
            else:
                store = resources.enter_context(FeatureStore(directory))
                descriptor_indices = [i for i, row in enumerate(candidates) if row["candidate_id"] in descriptor_ids_selected]
                descriptor_candidates = [candidates[i] for i in descriptor_indices]
                record["descriptor_count"] = len(descriptor_candidates)
                record["descriptor_candidate_ids"] = [row["candidate_id"] for row in descriptor_candidates]
                features, descriptor = interface_features(slab, symbols, descriptor_candidates, **settings.soap,
                                                           cancel_event=cancel_event, feature_store=store)
                record["descriptor"] = {**descriptor, "storage": "temporary_disk", "cache_limit_bytes": store.cache_limit}
            from pymatgen.core import Molecule
            from .equivalence import graph_permutations
            molecule = Molecule(symbols, candidates[0]["coords"], properties={"source_molblock":metadata.get("molecular_graph_molblock")})
            permutations, _ = graph_permutations(molecule)
            selection_limit = settings.selection_budget
            if all_training:
                plan = {"version": TRAINING_SELECTION_VERSION, "indices": list(range(len(candidates))),
                     "reasons": {i: "all_valid_training_geometries" for i in range(len(candidates))},
                     "selection_details": {i: {} for i in range(len(candidates))}, "group_count": 0,
                     "stop_reason": "all_valid_candidates", "energy_window_applied": False}
            elif geometry_only:
                plan = geometry_plan(candidates, selection_limit, settings.research_goal, cancel_event=cancel_event)
            elif training:
                plan = training_plan(descriptor_candidates, features, selection_limit, cancel_event=cancel_event)
                plan["indices"] = [descriptor_indices[i] for i in plan["indices"]]
                for key in ("reasons", "selection_details"):
                    plan[key] = {descriptor_indices[i]: value for i, value in plan[key].items()}
                if settings.training_output == "custom" and len(plan["indices"]) < selection_limit:
                    already = set(plan["indices"])
                    remaining_indices = [i for i in range(len(candidates)) if i not in already]
                    extra = geometry_plan([candidates[i] for i in remaining_indices], selection_limit-len(plan["indices"]),
                                          settings.research_goal, cancel_event=cancel_event)
                    plan["indices"].extend(remaining_indices[i] for i in extra["indices"])
                    for key in ("reasons", "selection_details"):
                        plan[key].update({remaining_indices[i]: value for i, value in extra[key].items()})
                    plan["custom_geometry_fill_count"] = len(extra["indices"])
            else:
                plan = search_plan(candidates, features, settings.selection_budget, settings.bypass_fraction,
                    exploration_ids=exploration_ids if settings.bypass_fraction else (),
                    model_winner_ids=secondary_winners,
                    model_tables=selection_tables,
                    thresholds=settings.grouping, permutations=permutations, cancel_event=cancel_event,
                    progress=lambda n,t,g:say(f"相似分组 {n}/{t}；当前 {g} 组"))
            from .contact_quality import annotate_plan
            annotate_plan(plan, candidates)
            record["final_selection"] = plan
            atomic_json(directory/("training_selection.json" if training else "similarity_groups.json"), plan)
            if training:
                say(f"训练数据选样推荐 {len(plan['indices'])} 个原始构型供 VASP 能量和力标注，未应用低能窗口。")
            elif geometry_only:
                say(f"从 {len(candidates)} 个候选按接触和几何覆盖推荐 {len(plan['indices'])} 个初态，上限 {settings.selection_budget}。")
            else:
                say(f"实际几何分组共 {plan['group_count']} 组，推荐 {len(plan['indices'])} 个初态，上限 {settings.selection_budget}。")
            for number, index in enumerate(plan["indices"], 1):
                check_cancel()
                row = candidates[index]
                item = by_id[row["candidate_id"]]
                source = safe_source(run, row["file"])
                destination = directory / f"selected/{number:04d}/POSCAR"
                destination.parent.mkdir(parents=True, exist_ok=False)
                shutil.copyfile(source, destination)
                if hashlib.sha256(destination.read_bytes()).hexdigest() != item["input_sha256"]:
                    raise ValueError("推荐副本与打分结构散列不符。")
                record["recommended"].append({"candidate_id": row["candidate_id"], "state": "original_scored" if item["status"] == "evaluated" else "original",
                    "research_goal": settings.research_goal, "vasp_task": record["vasp_task"],
                    "prediction_status": item["status"], "flags": row.get("flags", []),
                    "prediction_error": item.get("error") or item.get("prediction_reason"),
                    "file": str(destination.relative_to(directory)), "source_file": row["file"],
                    "selection_reason": plan["reasons"][index], "contact_class": item["contact_class"],
                    **plan["selection_details"][index],
                    "primary_model_energy_eV": item.get("energy_eV"),
                    "relative_primary_model_energy_eV": item["energy_eV"] - minimum if item["status"] == "evaluated" else None,
                    "max_force_eV_per_angstrom": item.get("max_force_eV_per_angstrom"),
                    "numerical_converged": None, "coordinates_changed": False,
                    "energy_quantity": "same_system_single_point;not_adsorption_energy",
                    "sha256": item["input_sha256"]})
        if training:
            record["secondary_review"] = "independent_geometry_pool;no_calibrated_uncertainty_claim"
            selected_ids = {row["candidate_id"] for row in record["recommended"]}
            dispositions = defaultdict(int)
            with (directory / "candidate_disposition.jsonl").open("x", encoding="utf-8") as handle:
                for item in scores:
                    cid = item["candidate_id"]
                    status = ("selected_for_VASP_labeling" if cid in selected_ids else
                              "invalid_source_identity" if not item["geometry_valid"] else
                              "outside_descriptor_budget" if cid not in chosen_ids else "outside_selection_budget")
                    item["selection_disposition"] = status
                    dispositions[status] += 1
                    handle.write(json.dumps({"candidate_id": cid, "source_file": item["source_file"],
                        "source_sha256": item["input_sha256"], "disposition": status,
                        "prediction_status": item["status"]}, ensure_ascii=False) + "\n")
            record["retention_audit"] = {"dispositions": dict(dispositions), "selection_deleted_files": 0,
                                         "ledger": "candidate_disposition.jsonl"}
            record["selection_stop_reason"] = record["final_selection"]["stop_reason"]
        failures = any(item["status"] == "failed" for item in scores) or secondary_failed or record.get("model_load_error")
        record.update(status="completed_with_errors" if failures else "completed", phase="finished")
        prediction = f"可用单点预测 {len(good)}/{total}" if good else "无可用模型预测"
        say(f"预选阶段：{prediction}，推荐 {len(record['recommended'])} 个原始构型，坐标未改变。")
    except InterruptedError:
        record["status"] = "cancelled"
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        publish()
    return attach_routing({"manifest": str(path), **record}, routing)


@resource_limited
def reselect_result(run, options=None, *, source_round=None, cancel_event=None, log=None):
    """New selection round from checked immutable scores, without model loading."""
    from .backend_config import BackendOptions
    run = Path(run).expanduser().resolve(strict=True)
    metadata = json.loads((run/"metadata.json").read_text(encoding="utf-8"))
    source = source_round or (metadata.get("backend_refinement") or {}).get("manifest")
    if not source:
        raise ValueError("没有可复用的已完成单点轮次。")
    relative = Path(source)
    if len(relative.parts) == 1:
        relative /= "backend.json"
    path = (run/relative).resolve(strict=True)
    if not path.is_relative_to(run):
        raise ValueError("复用轮次不能越出任务目录。")
    old = json.loads(path.read_text(encoding="utf-8"))
    settings = options if isinstance(options, BackendOptions) else BackendOptions.from_dict(options or old.get("settings"))
    if settings.effective_model_mode != "single_point":
        raise ValueError("复用分数重新分组只支持 single_point 模式。")
    return screen_single_points(run, settings, cancel_event=cancel_event, log=log, reuse_scores=path)
