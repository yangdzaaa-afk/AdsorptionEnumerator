"""Stream every accepted geometry through ML, then select unchanged POSCARs."""

from collections import defaultdict
from contextlib import ExitStack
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
from .runtime_budget import current_budget, resource_limited
from .selection_groups import (TRAINING_SELECTION_VERSION, grouped_plan, pose_summary,
                               training_plan, training_pool_ids)
from .task_store import atomic_json


VERSION = "all-candidate-single-point-1.1"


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
    atoms = Atoms([str(site.specie) for site in structure], positions=structure.cart_coords,
                  cell=structure.lattice.matrix, pbc=True, calculator=calculator)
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
                         publish_active=True):
    from .model_routing import route_options, attach_routing
    settings, routing = route_options(run, settings, injected=calculator_factory is not None)
    training = settings.research_goal == "training_data"
    if not settings.models and not training:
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
    if reuse:
        record["score_reuse"] = {"manifest": str(old_path.relative_to(run)), "source_version": cached.get("version"),
                                 "model_evaluations_this_round": 0, "checks": "source_file_and_SHA256_for_every_candidate"}
    started = time.monotonic()
    scores, successful_calls = [], 0

    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("ML 单点预筛选已取消；已有分数保留。")

    def publish():
        good = sum(item["status"] == "evaluated" for item in scores)
        record.update(elapsed_seconds=time.monotonic() - started,
                      counts={"original_candidates": record.get("candidate_count", 0),
                              "descriptor_candidates": record.get("descriptor_count", 0),
                              "model_single_point_attempts": 0 if reuse else sum(bool(i.get("model_attempted")) for i in scores) if training else len(scores),
                              "model_single_point_successes": 0 if reuse else good,
                              "model_single_point_reused": good if reuse else 0,
                              "model_single_point_available": good,
                              "model_single_point_failures": sum(i["status"] == "failed" and i["geometry_valid"] for i in scores) if training else len(scores) - good,
                              "source_identity_failures": sum(not i["geometry_valid"] for i in scores),
                              "model_single_point_unknown": sum(i["status"] == "not_evaluated" for i in scores),
                              "model_relaxation_attempts": 0, "model_energy_force_evaluations": successful_calls,
                              "numerical_converged": 0, "eligible_endpoint_groups": 0,
                              "recommended": len(record["recommended"])})
        if record.get("final_selection") and not training:
            record["counts"]["similarity_groups"] = record["final_selection"]["group_count"]
            record["counts"]["grouped_candidates"] = record["descriptor_count"]
            record["counts"]["ungrouped_candidates"] = record["candidate_count"]-record["descriptor_count"]
        if budget is not None:
            record["runtime_resources"] = budget.summary()
        record["screening_basis"] = (("training_ML_regions_and_SOAP_diversity" if good else "training_geometry_diversity")
                                      if training else "ML_single_point_and_SOAP_diversity") if record["recommended"] else "selection_pending"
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
        if not total:
            record["status"] = "no_valid_candidates"
            publish()
            return attach_routing({"manifest": str(path), **record}, routing)
        identity = metadata.get("identity", {})
        if settings.models and (identity.get("molecular_charge") not in {None, 0} or identity.get("spin_multiplicity") not in {None, 1}):
            raise ValueError("当前模型未验证带电或指定自旋体系；原始候选保留，未进行 ML 单点筛选。")
        factory = calculator_factory or (lambda config: LocalModelCalculator(config, cancel_event=cancel_event))
        if budget is not None:
            budget.expected_evaluations = 0 if reuse else total
        record["phase"] = "validate_existing_scores" if reuse else "model_single_points"
        say(f"复用已有单点分数：逐个核对 {total} 个源结构；本轮不加载模型。" if reuse else
            f"ML 单点预筛选：全部 {total} 个候选逐个计算能量和力；原子坐标保持不变。")
        if not reuse and settings.models:
            say("正在加载本地 ML 模型…")
        with ExitStack() as model_resources, (directory / record["score_ledger"]).open("x", encoding="utf-8") as score_log:
            calculator = None
            if not reuse and settings.models:
                try:
                    calculator = model_resources.enter_context(factory(settings.models[0]))
                except InterruptedError:
                    raise
                except Exception as error:
                    if not training:
                        raise
                    record["model_load_error"] = f"{type(error).__name__}: {error}"
                    say("本地模型未能加载；训练数据按几何覆盖继续选样，预测能量和力保持未知。")
            record["models"] = cached["models"][:1] if reuse else [calculator.model_info] if calculator is not None else []
            if reuse and len(settings.models) > 1:
                record["secondary_review"] = "not_repeated_during_score_reselection"
            publish()
            last_publish = time.monotonic()
            evaluated = 0
            reference_species, reference_cell = None, None
            for index, row in enumerate(accepted_rows(ledger), 1):
                check_cancel()
                source = safe_source(run, row["file"])
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                if reuse:
                    saved = cached_by_id.get(row["candidate_id"])
                    if not saved or saved.get("source_file") != row["file"] or saved.get("input_sha256") != digest:
                        raise ValueError(f"候选 {row['candidate_id']} 缺少匹配分数或源文件已改变；拒绝复用。")
                item = {"candidate_id": row["candidate_id"], "source_file": row["file"],
                        "contact_class": contact_class(row), "input_sha256": digest,
                        "conformer_id": row.get("conformer_id"), "geometry_valid": False,
                        "status": "failed", "state": "original_scored", "coordinates_changed": False}
                try:
                    if row.get("source_file_sha256") and digest != row["source_file_sha256"]:
                        raise ValueError("源 POSCAR 与生成时散列不符；候选可能已被修改。")
                    structure = Poscar.from_file(source, check_for_potcar=False).structure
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
                    prediction_available = False
                    if reuse:
                        if saved["status"] == "evaluated":
                            energy, maximum_force = float(saved["energy_eV"]), float(saved["max_force_eV_per_angstrom"])
                            if not math.isfinite(energy) or not math.isfinite(maximum_force):
                                raise ValueError("已有单点分数含非有限值。")
                            prediction_available = True
                        else:
                            item.update(status=saved["status"], error=saved.get("error"),
                                        prediction_reason=saved.get("prediction_reason"))
                    elif calculator is not None:
                        item["model_attempted"] = True
                        atoms = scoring_atoms(structure, metadata, calculator)
                        energy = float(atoms.get_potential_energy())
                        forces = np.asarray(atoms.get_forces(), dtype=float)
                        if not math.isfinite(energy) or forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
                            raise ValueError("模型返回非有限能量或无效原子力。")
                        maximum_force = float(np.linalg.norm(forces, axis=1).max())
                        prediction_available = True
                    else:
                        item.update(status="not_evaluated", prediction_reason=record.get("model_load_error") or "no_applicable_model")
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
                successful_calls = 0 if reuse else max(getattr(calculator, "calls", 0), evaluated)
                item["model_force_calls_total"] = successful_calls
                scores.append(item)
                score_log.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                score_log.flush()
                say(f"{'分数核对' if reuse else 'ML 单点进度'} {index}/{total}；成功 {evaluated}；失败 {index - evaluated}")
                if index == total or time.monotonic() - last_publish >= 10:
                    publish()
                    last_publish = time.monotonic()
                if getattr(calculator, "process", None) is not None and calculator.process.poll() is not None:
                    if not training:
                        raise ValueError("模型进程已退出；已完成的单点结果保留，未将未计算候选标为成功。")
                    record["model_load_error"] = "模型进程退出，剩余候选预测未知。"
                    calculator = None
        check_cancel()
        good = [item for item in scores if item["status"] == "evaluated"]
        if not good and not training:
            raise ValueError("没有成功的 ML 单点结果；未生成能量推荐。")
        eligible = [item for item in scores if item["geometry_valid"]] if training else good
        if not eligible:
            raise ValueError("没有通过源文件及几何身份核对的候选。")
        chosen_ids = (training_pool_ids(eligible, settings.descriptor_budget, cancel_event=cancel_event) if training
                      else descriptor_ids(scores, settings.descriptor_budget))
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
                candidates.append({**row, "energy_eV": item.get("energy_eV"),
                                   "max_force_eV_per_angstrom": item.get("max_force_eV_per_angstrom"),
                                   "status": item["status"], "contact_class": item["contact_class"],
                                   "geometry_summary": item["geometry_summary"]})
        first = Poscar.from_file(run / candidates[0]["file"], check_for_potcar=False).structure
        substrate = [value - 1 for value in metadata["substrate_poscar_indices"]]
        adsorbate = [value - 1 for value in metadata["adsorbate_poscar_indices"]]
        slab = Structure.from_sites([first[i] for i in substrate], to_unit_cell=False)
        symbols = [str(first[i].specie) for i in adsorbate]
        record.update(phase="training_coverage_selection" if training else "SOAP_energy_selection", descriptor_count=len(candidates),
                      descriptor_candidate_ids=[row["candidate_id"] for row in candidates],
                      relative_energy_reference_eV=minimum,
                      energy_quantity="same_composition_combined_system_single_point;not_adsorption_energy")
        publish()
        say(f"训练数据选样：对 {len(candidates)} 个几何有效候选计算 SOAP，已知预测和未知预测分别记录。" if training else
            f"预选阶段：已完成全库单点计算，对 {len(candidates)} 个候选计算 SOAP 并形成推荐…")
        with ExitStack() as resources:
            store = resources.enter_context(FeatureStore(directory))
            features, descriptor = interface_features(slab, symbols, candidates, **settings.soap,
                                                       cancel_event=cancel_event, feature_store=store)
            record["descriptor"] = {**descriptor, "storage": "temporary_disk", "cache_limit_bytes": store.cache_limit}
            from pymatgen.core import Molecule
            from .equivalence import graph_permutations
            molecule = Molecule(symbols, candidates[0]["coords"], properties={"source_molblock":metadata.get("molecular_graph_molblock")})
            permutations, _ = graph_permutations(molecule)
            plan = training_plan(candidates, features, settings.selection_budget, cancel_event=cancel_event) if training else recommendation_plan(candidates, features, settings.selection_budget, settings.bypass_fraction,
                thresholds=settings.grouping, permutations=permutations, cancel_event=cancel_event,
                progress=lambda n,t,g:say(f"相似分组 {n}/{t}；当前 {g} 组"))
            record["final_selection"] = plan
            atomic_json(directory/("training_selection.json" if training else "similarity_groups.json"), plan)
            say(f"训练数据选样：推荐 {len(plan['indices'])} 个原始构型供 VASP 能量和力标注，未应用低能窗口。" if training else
                f"实际几何分组：{len(candidates)} 个候选归为 {plan['group_count']} 组；推荐 {len(plan['indices'])} 个组代表，上限 {settings.selection_budget}，不补相近成员。")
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
        secondary_failed = False
        if len(settings.models) > 1 and not reuse and not training:
            primary = [{"candidate_id": row["candidate_id"], "energy_eV": row["primary_model_energy_eV"], "status": "evaluated"}
                       for row in record["recommended"]]
            tables = [primary]
            for config in settings.models[1:]:
                with factory(config) as calculator:
                    record["models"].append(calculator.model_info)
                    evaluations = []
                    for row in record["recommended"]:
                        check_cancel()
                        structure = Poscar.from_file(directory / row["file"], check_for_potcar=False).structure
                        atoms = scoring_atoms(structure, metadata, calculator)
                        try:
                            evaluations.append({"candidate_id": row["candidate_id"], "energy_eV": float(atoms.get_potential_energy()), "status": "evaluated"})
                        except InterruptedError:
                            raise
                        except Exception as error:
                            secondary_failed = True
                            evaluations.append({"candidate_id": row["candidate_id"], "status": "failed", "error": str(error)})
                    tables.append(evaluations)
                    record.setdefault("secondary_evaluations", []).append({"model": calculator.model_info, "evaluations": evaluations})
            record["model_agreement"] = compare_model_rankings(tables)
        if training:
            record["secondary_review"] = "not_used_for_training_selection;no_calibrated_uncertainty_claim"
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
        say(f"训练数据推荐完成：预测成功 {len(good)}/{total}；推荐 {len(record['recommended'])} 个原始构型，坐标未改变。" if training else
            f"预选阶段：ML 单点筛选完成；成功 {len(good)}/{total}，推荐 {len(record['recommended'])} 个，坐标未改变。")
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
