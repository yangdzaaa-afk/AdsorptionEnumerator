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

from .descriptors import FeatureStore, contact_class, interface_features, soap_distance
from .energy import compare_model_rankings
from .models import LocalModelCalculator
from .runtime_budget import current_budget
from .task_store import atomic_json


VERSION = "all-candidate-single-point-1.0"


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
    return atoms


def descriptor_ids(scores, budget):
    """Keep global low energies, every class when possible, and spread samples."""
    good = [row for row in scores if row["status"] == "evaluated"]
    def rank(row):
        return row["energy_eV"], row["candidate_id"]
    ordered = sorted(good, key=rank)
    groups = defaultdict(list)
    for row in ordered:
        groups[row["contact_class"]].append(row)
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


def recommendation_plan(candidates, features, limit, exploration_fraction):
    """Energy shortlist, class coverage and geometric exploration are explicit."""
    size = min(limit, len(candidates))
    if not size:
        return {"indices": [], "reasons": {}, "uncovered_classes": []}
    def energy_rank(i):
        return candidates[i]["energy_eV"], candidates[i]["candidate_id"]
    ordered = sorted(range(len(candidates)), key=energy_rank)
    classes = [contact_class(row) for row in candidates]
    groups = defaultdict(list)
    for index in ordered:
        groups[classes[index]].append(index)
    selected, reasons = [], {}
    minimum = np.full(len(candidates), np.inf)

    def add(index, reason):
        selected.append(index)
        reasons[index] = reason
        first = features[index]
        for other in range(len(candidates)):
            minimum[other] = min(minimum[other], soap_distance(first, features[other]))
        minimum[selected] = -1

    def diverse(pool, target, reason):
        while len(selected) < target:
            available = [i for i in pool if i not in reasons]
            if not available:
                break
            index = min(available, key=lambda i: (-minimum[i], energy_rank(i)))
            add(index, reason)

    exploration = min(size - 1, math.ceil(size * exploration_fraction))
    energy_slots = max(1, math.ceil((size - exploration) * .55))
    add(ordered[0], "single_point_global_minimum")
    low_pool = ordered[:min(len(ordered), max(energy_slots * 4, math.ceil(len(ordered) * .10)))]
    diverse(low_pool, energy_slots, "single_point_low_energy_SOAP_diversity")
    representatives = [members[0] for members in groups.values()]
    # Class representatives compete by SOAP distance, not arbitrary class name.
    diverse(representatives, size - exploration, "single_point_contact_class_minimum")
    # Explore classes missing from the energetic block before within-class variety.
    uncovered = [i for i in representatives if classes[i] not in {classes[j] for j in selected}]
    diverse(uncovered, size, "single_point_exploration")
    diverse(ordered, size, "single_point_exploration")
    covered = {classes[i] for i in selected}
    return {"indices": selected, "reasons": reasons, "uncovered_classes": sorted(set(classes) - covered),
            "energy_slots": energy_slots, "exploration_slots": exploration,
            "policy": "global_minimum;low_energy_farthest_point;class_minima;exploration",
            "force_policy": "record_and_flag; no_force_threshold_rejection"}


def screen_single_points(run, settings, *, cancel_event=None, log=None, calculator_factory=None):
    run = Path(run).expanduser().resolve(strict=True)
    metadata_path = run / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    directory = run / ("refinement_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir(exist_ok=False)
    path = directory / "backend.json"
    say = log or (lambda message: None)
    budget = current_budget()
    record = {"version": VERSION, "status": "running", "phase": "input", "settings": settings.as_dict(),
              "candidates": [], "models": [], "recommended": [], "model_mode": "single_point",
              "scientific_result_qualified": False, "adsorption_energy_calculated": False,
              "DFT_basin_recall_measured": False, "coordinates_changed": False,
              "score_ledger": "single_point_scores.jsonl", "source": "../metadata.json"}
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
                              "model_single_point_attempts": len(scores), "model_single_point_successes": good,
                              "model_single_point_failures": len(scores) - good,
                              "model_relaxation_attempts": 0, "model_energy_force_evaluations": successful_calls,
                              "numerical_converged": 0, "eligible_endpoint_groups": 0,
                              "recommended": len(record["recommended"])})
        if budget is not None:
            record["runtime_resources"] = budget.summary()
        record["screening_basis"] = "ML_single_point_and_SOAP_diversity" if record["recommended"] else "selection_pending"
        record["candidates"] = scores
        atomic_json(path, record)
        summary = {"version": VERSION, "status": record["status"], "model_mode": "single_point",
                   "manifest": str(path.relative_to(run)), "recommended_count": len(record["recommended"]),
                   "selection_directory": str(directory.relative_to(run) / "selected"),
                   "requested_models": len(settings.models), "loaded_models": len(record["models"]),
                   **record["counts"], "basis": record["screening_basis"], "error": record.get("error")}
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
            return {"manifest": str(path), **record}
        identity = metadata.get("identity", {})
        if identity.get("molecular_charge") not in {None, 0} or identity.get("spin_multiplicity") not in {None, 1}:
            raise ValueError("当前模型未验证带电或指定自旋体系；原始候选保留，未进行 ML 单点筛选。")
        factory = calculator_factory or (lambda config: LocalModelCalculator(config, cancel_event=cancel_event))
        if budget is not None:
            budget.expected_evaluations = total
        record["phase"] = "model_single_points"
        say(f"ML 单点预筛选：全部 {total} 个候选逐个计算能量和力；原子坐标保持不变。")
        say("正在加载本地 ML 模型…")
        with factory(settings.models[0]) as calculator, (directory / record["score_ledger"]).open("x", encoding="utf-8") as score_log:
            record["models"].append(calculator.model_info)
            publish()
            last_publish = time.monotonic()
            evaluated = 0
            reference_species, reference_cell = None, None
            for index, row in enumerate(accepted_rows(ledger), 1):
                check_cancel()
                source = safe_source(run, row["file"])
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                item = {"candidate_id": row["candidate_id"], "source_file": row["file"],
                        "contact_class": contact_class(row), "input_sha256": digest,
                        "status": "failed", "state": "original_scored", "coordinates_changed": False}
                try:
                    structure = Poscar.from_file(source, check_for_potcar=False).structure
                    species = [str(site.specie) for site in structure]
                    if reference_species is None:
                        reference_species, reference_cell = species, structure.lattice.matrix
                    if species != reference_species or not np.allclose(structure.lattice.matrix, reference_cell, rtol=0, atol=1e-9):
                        raise ValueError("候选组成、原子顺序或晶胞与本轮体系不符；不混排模型能量。")
                    atoms = scoring_atoms(structure, metadata, calculator)
                    energy = float(atoms.get_potential_energy())
                    forces = np.asarray(atoms.get_forces(), dtype=float)
                    if not math.isfinite(energy) or forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
                        raise ValueError("模型返回非有限能量或无效原子力。")
                    item.update(status="evaluated", energy_eV=energy,
                                max_force_eV_per_angstrom=float(np.linalg.norm(forces, axis=1).max()),
                                force_quantity="unconstrained_all_atom_maximum")
                except InterruptedError:
                    raise
                except Exception as error:
                    item["error"] = f"{type(error).__name__}: {error}"
                evaluated += item["status"] == "evaluated"
                successful_calls = max(getattr(calculator, "calls", 0), evaluated)
                item["model_force_calls_total"] = successful_calls
                scores.append(item)
                score_log.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                score_log.flush()
                say(f"ML 单点进度 {index}/{total}；成功 {evaluated}；失败 {index - evaluated}")
                if index == total or time.monotonic() - last_publish >= 10:
                    publish()
                    last_publish = time.monotonic()
                if getattr(calculator, "process", None) is not None and calculator.process.poll() is not None:
                    raise ValueError("模型进程已退出；已完成的单点结果保留，未将未计算候选标为成功。")
        check_cancel()
        good = [item for item in scores if item["status"] == "evaluated"]
        if not good:
            raise ValueError("没有成功的 ML 单点结果；未生成能量推荐。")
        chosen_ids = descriptor_ids(scores, settings.descriptor_budget)
        by_id = {item["candidate_id"]: item for item in good}
        minimum = min(item["energy_eV"] for item in good)
        for item in good:
            item["relative_energy_eV"] = item["energy_eV"] - minimum
        candidates = []
        for row in accepted_rows(ledger):
            if row["candidate_id"] in chosen_ids:
                item = by_id[row["candidate_id"]]
                source = safe_source(run, row["file"])
                if hashlib.sha256(source.read_bytes()).hexdigest() != item["input_sha256"]:
                    raise ValueError("候选文件在单点计算后发生变化；拒绝使用过期能量。")
                candidates.append({**row, "energy_eV": item["energy_eV"]})
        first = Poscar.from_file(run / candidates[0]["file"], check_for_potcar=False).structure
        substrate = [value - 1 for value in metadata["substrate_poscar_indices"]]
        adsorbate = [value - 1 for value in metadata["adsorbate_poscar_indices"]]
        slab = Structure.from_sites([first[i] for i in substrate], to_unit_cell=False)
        symbols = [str(first[i].specie) for i in adsorbate]
        record.update(phase="SOAP_energy_selection", descriptor_count=len(candidates),
                      descriptor_candidate_ids=[row["candidate_id"] for row in candidates],
                      relative_energy_reference_eV=minimum,
                      energy_quantity="same_composition_combined_system_single_point;not_adsorption_energy")
        publish()
        say(f"预选阶段：已完成全库单点计算，对 {len(candidates)} 个候选计算 SOAP 并形成推荐…")
        with ExitStack() as resources:
            store = resources.enter_context(FeatureStore(directory))
            features, descriptor = interface_features(slab, symbols, candidates, **settings.soap,
                                                       cancel_event=cancel_event, feature_store=store)
            record["descriptor"] = {**descriptor, "storage": "temporary_disk", "cache_limit_bytes": store.cache_limit}
            plan = recommendation_plan(candidates, features, settings.selection_budget, settings.bypass_fraction)
            record["final_selection"] = plan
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
                record["recommended"].append({"candidate_id": row["candidate_id"], "state": "original_scored",
                    "file": str(destination.relative_to(directory)), "source_file": row["file"],
                    "selection_reason": plan["reasons"][index], "contact_class": item["contact_class"],
                    "primary_model_energy_eV": item["energy_eV"],
                    "relative_primary_model_energy_eV": item["energy_eV"] - minimum,
                    "max_force_eV_per_angstrom": item["max_force_eV_per_angstrom"],
                    "numerical_converged": None, "coordinates_changed": False,
                    "energy_quantity": "same_system_single_point;not_adsorption_energy",
                    "sha256": item["input_sha256"]})
        secondary_failed = False
        if len(settings.models) > 1:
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
        record.update(status="completed_with_errors" if len(good) != total or secondary_failed else "completed", phase="finished")
        say(f"预选阶段：ML 单点筛选完成；成功 {len(good)}/{total}，推荐 {len(record['recommended'])} 个，坐标未改变。")
    except InterruptedError:
        record["status"] = "cancelled"
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        publish()
    return {"manifest": str(path), **record}
