"""Bounded screen/relax/review workflow with checked stage continuation.

Originals and earlier rounds are immutable. A stopped round is resumed only
when all inputs, model weights and scientific settings still match.
"""

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import numpy as np
from pymatgen.core import Molecule, Structure
from pymatgen.io.vasp.inputs import Poscar
from rdkit import Chem

from .backend_config import BackendOptions, RESUMABLE_SCREENING_STATUSES, STAGED_SCREENING_VERSION, is_resumable_screening
from .descriptors import FeatureStore, interface_features, soap_distance
from .endpoint_review import VERSION as REVIEW_VERSION, review_endpoint, qualify_endpoint, force_evidence, classify_endpoint
from .energy import compare_model_rankings, pre_relax, constraint_text
from .equivalence import graph_permutations
from .models import LocalModelCalculator
from .provenance import package_versions
from .runtime_budget import current_budget, resource_limited, ModelEvaluationBudget
from .selection_groups import geometry_plan, search_plan, pose_summary
from .single_point import accepted_rows, safe_source, scoring_atoms, screen_single_points
from .task_store import atomic_json


VERSION = STAGED_SCREENING_VERSION


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def input_identity(run, metadata, settings, injected=False):
    from .model_artifacts import checkpoint_digest, checkpoint_present, adapter_digest
    from .catalog_models import CatalogSnapshot, catalog_worker_runtime
    ledger = run / Path(metadata.get("candidate_ledger", "candidate_ledger.jsonl")).name
    sources = {row["file"]: digest(safe_source(run, row["file"])) for row in accepted_rows(ledger)}
    roles = {key: metadata.get(key) for key in ("substrate_poscar_indices", "adsorbate_poscar_indices",
             "adsorbate_bonds", "molecular_graph_molblock", "identity", "seed")}
    weights = []
    runtimes = []
    snapshots = {}
    for model in settings.models:
        path = Path(model["path"]).expanduser()
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        python = model.get("python") or sys.executable
        if model.get("kind") == "public_catalog" and not injected:
            root = str(Path(model["catalog_root"]).expanduser().resolve())
            if root not in snapshots:
                snapshots[root] = CatalogSnapshot(root)
            resolved = snapshots[root].resolve(model["weight_ref"],
                **{key: model[key] for key in ("path", "python", "expected_sha256", "expected_catalog_sha256", "expected_adapter_sha256", "expected_runtime_sha256")})
            weights.extend([resolved[key] for key in ("weights_sha256", "catalog_sha256", "adapter_sha256", "runtime_wrapper_sha256")])
            python, execution = catalog_worker_runtime(model, resolved, environment)
        else:
            weights.append(checkpoint_digest(path) if checkpoint_present(model) else "injected_test_model" if injected else None)
            execution = None
        if model.get("kind") == "shared_umlp" and not injected:
            weights.append(adapter_digest(model["adapter_root"]))
        if not injected:
            code = ("import importlib.metadata as m,json;names=['torch','ase','mace-torch','fairchem-core','dftd3','chgnet','calorine','deepmd-kit','tace','nequix','prophet-mlip','matgl','equflash','sevenn','mattersim','aimnet','orb-models','upet'];"
                    "print(json.dumps({d.metadata['Name']:d.version for d in m.distributions() "
                    "if d.metadata['Name'].lower() in names},sort_keys=True))")
            response = subprocess.run([python, "-c", code], env=environment,
                                      capture_output=True, text=True, encoding="utf-8", timeout=15, check=True)
            runtime = {"packages": json.loads(response.stdout), "execution": execution}
            runtimes.append(runtime)
    if None in weights:
        raise ValueError("本地模型权重缺失，不能建立可复用的阶段记录。")
    implementation = {name: digest(Path(__file__).with_name(name + ".py")) for name in
                      ("staged_screening", "endpoint_review", "single_point", "selection_groups", "descriptors", "energy", "models", "model_worker", "model_routing", "model_artifacts", "model_identity", "catalog_models", "shared_models", "nequix_io", "equflash_cpu")}
    implementation.update({name: digest(Path(__file__).with_name(name + ".py")) for name in ("runtime_budget", "cpu_tuning")})
    packages = package_versions(("numpy", "scipy", "ase", "dscribe", "rdkit"))
    data = {"version": VERSION, "review_version": REVIEW_VERSION, "settings": settings.as_dict(),
            "ledger_sha256": digest(ledger), "source_sha256": sources, "roles": roles, "model_sha256": weights,
            "implementation": implementation, "packages": packages, "model_runtimes": runtimes}
    encoded = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _partner_signature(contacts, roles, slab):
    """Incidence at actual molecular and periodic substrate atoms, independent of their numbering."""
    anchors, centers = defaultdict(list), defaultdict(list)
    for edge in contacts:
        i, j = edge["molecule_index"], edge["surface_index"]
        image = tuple(edge.get("image", (0, 0, 0)))
        element = str(slab[j].specie)
        anchors[i].append(element)
        centers[j, image].append(roles[i])
    return {"anchors": sorted((roles[i], sorted(elements)) for i, elements in anchors.items()),
            "centers": sorted((str(slab[j].specie), sorted(indices)) for (j, _), indices in centers.items())}


def _secondary_pool(rows, limit, exploration_ids, cancel_event, *, descriptor_ids=(), channels=None):
    """Select cheaply over all eligible geometries before materializing SOAP."""
    by_id = {r["candidate_id"]: r for r in rows}
    selected = {}
    def add(row, source):
        cid = row["candidate_id"]
        if cid not in selected and len(selected) < limit:
            selected[cid] = row
            if channels is not None:
                channels.append({"candidate_id": cid, "channel": source})
    for cid in exploration_ids:
        if cid in by_id:
            add(by_id[cid], "independent")
    known = [r for r in rows if r.get("energy_eV") is not None and math.isfinite(r["energy_eV"])]
    primary = sorted(known, key=lambda row: (row["energy_eV"], row["candidate_id"]))
    descriptor_ids = set(descriptor_ids)
    outside = [row for row in rows if row["candidate_id"] not in descriptor_ids]
    def geometry(pool):
        if pool:
            plan = geometry_plan(pool, limit, "structure_search", cancel_event=cancel_event)
            for i in plan["indices"]:
                yield pool[i]
    # A tight evaluation budget truncates this ordered list. Interleave from
    # the start, including geometries never scored by the primary model.
    feeds = [("primary", iter(primary)), ("outside_geometry", geometry(outside)),
             ("geometry", geometry(rows))]
    while len(selected) < min(limit, len(rows)):
        before = len(selected)
        for source, feed in feeds:
            if len(selected) == limit:
                break
            for row in feed:
                if row["candidate_id"] not in selected:
                    add(row, source)
                    break
        if len(selected) == before:
            break
    return list(selected.values())


def _reviewed_ids(initial, independent, tables, cap):
    """Admit eligible model winners before filling remaining descriptor slots."""
    winners = []
    for table in tables:
        valid = [r for r in table if r["status"] == "evaluated" and math.isfinite(r["energy_eV"])]
        if valid:
            winners.append(min(valid, key=lambda r: (r["energy_eV"], r["candidate_id"]))["candidate_id"])
    return list(dict.fromkeys([*winners, *independent, *initial]))[:cap]


def _global_endpoint_search(sampling, admission):
    """Only intact, admitted near-surface endpoints can use energy-first ranking."""
    from .geometry import SamplingOptions
    return (admission["contact_mode"] == "near_surface" and sampling.anchors in ("heavy", "all")
            and not (sampling.required_anchor_indices or sampling.selected_site_ids or sampling.surface_region_indices)
            and set(sampling.binding_kinds) == set(SamplingOptions().binding_kinds))


def secondary_scores(root, rows, configs, metadata, factory, check_cancel, *, evaluation_budget=None):
    tables, models, calls = [], [], 0
    for model_index, config in enumerate(configs):
        table = []
        if evaluation_budget is not None and evaluation_budget.limit is not None and evaluation_budget.used >= evaluation_budget.limit:
            tables.append([{"candidate_id": r["candidate_id"], "status": "not_evaluated", "reason": "model_evaluation_budget"} for r in rows])
            continue
        reserve = 0
        if evaluation_budget is not None and evaluation_budget.limit is not None:
            remaining = evaluation_budget.limit-evaluation_budget.used
            share = math.ceil(remaining / (len(configs)-model_index))
            reserve = remaining-share
        try:
            with factory(config) as calculator:
                models.append(dict(calculator.model_info))
                for row in rows:
                    check_cancel()
                    if evaluation_budget is not None and not evaluation_budget.claim("secondary", reserve=reserve):
                        table.append({"candidate_id": row["candidate_id"], "status": "not_evaluated", "reason": "model_evaluation_budget"})
                        continue
                    calculator.single_point_evaluation_budget = evaluation_budget
                    calculator.single_point_evaluation_reserve = reserve
                    calls += 1
                    try:
                        structure = Poscar.from_file(safe_source(root, row["file"]), check_for_potcar=False).structure
                        atoms = scoring_atoms(structure, metadata, calculator)
                        energy, forces = float(atoms.get_potential_energy()), atoms.get_forces()
                        if not math.isfinite(energy) or forces.shape != (len(structure), 3) or not np.isfinite(forces).all():
                            raise ValueError("额外模型返回无效能量或力。")
                        evidence = force_evidence(structure, forces, [i-1 for i in metadata["adsorbate_poscar_indices"]])
                        table.append({"candidate_id": row["candidate_id"], "energy_eV": energy, "status": "evaluated",
                                      "model_name": calculator.model_info.get("name", config.get("name", config["kind"])),
                                      "force_evidence": evidence})
                    except InterruptedError:
                        raise
                    except Exception as error:
                        table.append({"candidate_id": row["candidate_id"], "status": "failed", "error": str(error)})
                models[-1]["single_point_force_evaluations"] = max(getattr(calculator, "calls", 0), sum(row["status"] == "evaluated" for row in table))
        except InterruptedError:
            raise
        except Exception as error:
            done = {r["candidate_id"] for r in table}
            table.extend({"candidate_id": r["candidate_id"], "status": "failed", "error": str(error)} for r in rows if r["candidate_id"] not in done)
        tables.append(table)
    return tables, models, calls


def shortlist(rows, features, tables, limit, *, exploration_ids=()):
    """Bounded union of model winners, low-energy groups and geometry novelty."""
    by_id = {r["candidate_id"]: i for i, r in enumerate(rows)}
    selected, reasons = [], {}
    def add(i, reason):
        if i not in selected and len(selected) < limit:
            selected.append(i)
            reasons[i] = reason
    for table in tables:
        valid = [r for r in table if r.get("status") == "evaluated"]
        if valid:
            add(by_id[min(valid, key=lambda r: (r["energy_eV"], r["candidate_id"]))["candidate_id"]], "model_winner")
    for cid in exploration_ids:
        if cid in by_id:
            add(by_id[cid], "independent_geometry_exploration")
    agreement = compare_model_rankings(tables)
    ranks = {r["candidate_id"]: r["consensus_rank"] for r in agreement["candidates"]}
    ordered = sorted(range(len(rows)), key=lambda i: (ranks.get(rows[i]["candidate_id"], math.inf),
                     rows[i]["energy_eV"], rows[i]["candidate_id"]))
    for i in ordered:
        if len(selected) >= max(1, limit // 2):
            break
        add(i, "low_energy_group")
    # Observed shape/side strata supplement energies, including groups outside
    # the final recommendation energy window.
    covered = set()
    for i in ordered:
        pose = rows[i]["geometry_summary"]
        key = pose["kind"], pose["label"], pose["side"]
        if key not in covered:
            add(i, "observed_pose")
            covered.add(key)
    minimum = np.full(len(rows), math.inf)
    for i in selected:
        minimum = np.minimum(minimum, [soap_distance(features[i], f) for f in features])
    while len(selected) < min(limit, len(rows)):
        available = [i for i in ordered if i not in selected]
        i = max(available, key=lambda j: (minimum[j], -rows[j]["energy_eV"], -rows[j]["candidate_id"]))
        add(i, "geometry_exploration")
        minimum = np.minimum(minimum, [soap_distance(features[i], f) for f in features])
    return [dict(rows[i], shortlist_reason=reasons[i]) for i in selected], agreement


def _load_checked(run, record, key):
    path = safe_source(run, record[key])
    if digest(path) != record[key + "_sha256"]:
        raise ValueError(f"阶段产物已改变：{path.name}；拒绝复用。")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_stage(run, record, key, path, data):
    atomic_json(path, data)
    record[key] = str(path.relative_to(run))
    record[key + "_sha256"] = digest(path)


def screen_relax(run, settings, *, cancel_event=None, log=None, calculator_factory=None, resume=None):
    from .refinement import _endpoint, _write_pose
    from .model_routing import route_options, attach_routing
    if settings.research_goal == "training_data":
        if resume:
            raise ValueError("训练数据准备使用原始单点选样；请新建轮次，不续接搜索预优化。")
        return screen_single_points(run, settings, cancel_event=cancel_event, log=log,
                                    calculator_factory=calculator_factory)
    settings, routing = route_options(run, settings, injected=calculator_factory is not None)
    if not settings.models:
        if resume:
            raise ValueError("当前输入已无匹配模型，拒绝续接旧模型计算；可以新建几何选样轮次。")
        from .refinement import _refine_result
        return attach_routing(_refine_result(run, settings, cancel_event=cancel_event, log=log, routing=routing), routing)
    run = Path(run).expanduser().resolve(strict=True)
    metadata_path = run / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    from .geometry import SamplingOptions
    sampling = SamplingOptions.from_dict(metadata["sampling"])
    say = log or (lambda message: None)
    identity = input_identity(run, metadata, settings, calculator_factory is not None)
    if resume:
        path = safe_source(run, resume)
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("version") != VERSION or record.get("input_identity") != identity:
            raise ValueError("源结构、分子身份、模型权重或科学参数已改变，不能续接此轮次。")
        if record["status"] not in RESUMABLE_SCREENING_STATUSES:
            raise ValueError("此轮次已经完成；需要重算时请新建轮次。")
        record.update(status="running", error=None, recommended=[])
        record["resume_count"] = record.get("resume_count", 0) + 1
        say("正在核对阶段记录，复用已完成的评分与预优化。")
    else:
        path = run / ("refinement_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")) / "backend.json"
        path.parent.mkdir(exist_ok=False)
        record = {"version": VERSION, "model_mode": "screen_relax", "settings": settings.as_dict(),
                  "research_goal": "structure_search", "vasp_task": "geometry_optimization",
                  "input_identity": identity, "status": "running", "phase": "input", "candidates": [],
                  "models": [], "recommended": [], "scientific_result_qualified": False,
                  "adsorption_energy_calculated": False, "DFT_basin_recall_measured": False,
                  "coordinates_changed": True, "counts": {}, "source": "../metadata.json"}
    directory = path.parent
    saved_budget = record.get("model_evaluation_budget", {})
    evaluation_budget = ModelEvaluationBudget(settings.model_evaluation_budget, used=saved_budget.get("attempts", 0))
    evaluation_budget.channels.update(saved_budget.get("channels", {}))
    budget = current_budget()
    factory = calculator_factory or (lambda config: LocalModelCalculator(config, cancel_event=cancel_event))

    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("分阶段筛选已停止；已完成阶段可续接。")

    def publish():
        record["model_evaluation_budget"] = evaluation_budget.summary()
        scores = record.get("prescreen_counts", {})
        items = record["candidates"]
        record["counts"] = {"original_candidates": scores.get("original_candidates", 0),
            "model_single_point_attempts": evaluation_budget.used,
            "model_tuning_evaluations": evaluation_budget.channels.get("cpu_tuning", 0),
            "descriptor_candidates": scores.get("descriptor_candidates", 0),
            "model_single_point_successes": scores.get("model_single_point_successes", 0),
            "model_relaxation_attempts": len(items), "numerical_converged": sum(bool(i.get("numerical_converged")) for i in items),
            "admitted_endpoints": sum(bool(i.get("admitted")) for i in items),
            "review_endpoints": sum(not i.get("admitted") for i in items),
            "model_energy_force_evaluations": scores.get("model_energy_force_evaluations", 0)
                + sum(i.get("trajectory_frames", 0) for i in items) + record.get("secondary_evaluations", 0),
            "recommended": len(record["recommended"]),
            "similarity_groups": record.get("final_selection", {}).get("group_count", 0)}
        if budget:
            record["runtime_resources"] = budget.summary()
        record["screening_basis"] = "single_point_then_bounded_relaxation_and_review"
        atomic_json(path, record)
        if record["status"] not in {"completed", "completed_with_errors", "no_qualified_endpoints"}:
            return
        summary = {"version": VERSION, "model_mode": "screen_relax", "status": record["status"],
                   "research_goal": "structure_search", "vasp_task": "geometry_optimization",
                   "manifest": str(path.relative_to(run)), "recommended_count": len(record["recommended"]),
                   "selection_directory": str(directory.relative_to(run) / "selected"),
                   "requested_models": len(settings.models), "loaded_models": len(record["models"]),
                   "basis": record["screening_basis"], **record["counts"]}
        # Reload to avoid erasing unrelated browsing metadata.
        latest = json.loads(metadata_path.read_text(encoding="utf-8"))
        latest["backend_refinement"] = summary
        atomic_json(metadata_path, latest)
        atomic_json(run / "recommendations.json", {**summary, "models": record["models"],
                    "recommended": record["recommended"], "unresolved": record.get("unresolved")})

    publish()
    try:
        check_cancel()
        if "prescreen" not in record:
            record["phase"] = "full_pool_single_points"
            publish()
            primary = replace(settings, model_mode="single_point", models=settings.models[:1])
            scored = screen_single_points(run, primary, cancel_event=cancel_event, log=log,
                calculator_factory=calculator_factory, publish_active=False, evaluation_budget=evaluation_budget,
                primary_reserve=max(1, settings.model_evaluation_budget // 4) if settings.model_evaluation_budget is not None and len(settings.models) > 1 else 0)
            if scored["status"] == "cancelled":
                raise InterruptedError("单点阶段停止；未完成的评分阶段续接时重新运行。")
            if scored["status"] not in {"completed", "completed_with_errors"}:
                raise ValueError(scored.get("error") or "全库单点阶段未完成。")
            score_path = Path(scored["manifest"])
            record.update(prescreen=str(score_path.relative_to(run)), prescreen_sha256=digest(score_path),
                          prescreen_counts=scored["counts"], models=scored["models"])
            publish()
        scored = _load_checked(run, record, "prescreen")
        if not scored["counts"]["model_single_point_successes"] and settings.model_evaluation_budget != 0:
            reason = scored.get("model_load_error") or "主模型没有成功的单点结果，未继续预优化；改用几何覆盖推荐。"
            record.update(status="failed", error=reason)
            fallback = screen_single_points(run, replace(settings, models=(), screening_strategy="geometry", model_mode="single_point"),
                cancel_event=cancel_event, log=log, evaluation_budget=evaluation_budget, fallback_reason=reason)
            record["geometry_fallback_manifest"] = fallback["manifest"]
            return attach_routing(fallback, routing)
        ledger = run / Path(metadata.get("candidate_ledger", "candidate_ledger.jsonl")).name
        originals = {r["candidate_id"]: r for r in accepted_rows(ledger)}
        first = Poscar.from_file(safe_source(run, next(iter(originals.values()))["file"]), check_for_potcar=False).structure
        substrate_ids = [i - 1 for i in metadata["substrate_poscar_indices"]]
        adsorbate_ids = [i - 1 for i in metadata["adsorbate_poscar_indices"]]
        slab = Structure.from_sites([first[i] for i in substrate_ids], to_unit_cell=False)
        from .surface_input import apply_geometry_mode
        slab = apply_geometry_mode(slab, sampling.geometry_mode)
        symbols = [str(first[i].specie) for i in adsorbate_ids]
        inverse = {output: i for i, output in enumerate(substrate_ids + adsorbate_ids)}
        order = [inverse[i] for i in range(len(first))]
        inverse_ads = {value + 1: i for i, value in enumerate(adsorbate_ids)}
        bonds = metadata.get("adsorbate_bonds")
        bonds = [{**edge, "i": inverse_ads[edge["i"]], "j": inverse_ads[edge["j"]]} for edge in bonds] if bonds else ([] if len(symbols) == 1 else None)
        molecule = Molecule(symbols, next(iter(originals.values()))["coords"],
                            properties={"source_molblock": metadata.get("molecular_graph_molblock")})
        permutations, _ = graph_permutations(molecule)
        graph = Chem.MolFromMolBlock(metadata.get("molecular_graph_molblock") or "", removeHs=False)
        roles = list(Chem.CanonicalRankAtoms(graph, breakTies=False)) if graph is not None else list(range(len(symbols)))
        if "shortlist" not in record:
            record["phase"] = "representative_selection"
            publish()
            score_by_id = {r["candidate_id"]: r for r in scored["candidates"] if r["geometry_valid"]}
            reps = [g["representative_candidate_id"] for g in scored["final_selection"]["groups"]]
            eligible = list(score_by_id.values())
            # Reuse the score-blind draw made before primary evaluation.
            exploration_count = math.ceil(settings.relaxation_budget * settings.bypass_fraction)
            independent = [cid for cid in scored["independent_exploration_ids"] if cid in score_by_id][:exploration_count]
            reps = list(dict.fromkeys([*independent, *reps, *scored.get("descriptor_candidate_ids", [])]))[:settings.descriptor_budget]
            def candidate(cid):
                score = score_by_id[cid]
                energy = score.get("energy_eV")
                return {**originals[cid], "energy_eV": energy if energy is not None else math.inf,
                        "contact_class": score["contact_class"], "geometry_summary": score["geometry_summary"]}
            primary = [{"candidate_id": cid, "energy_eV": score["energy_eV"], "status": "evaluated"}
                       for cid, score in score_by_id.items()
                       if score.get("energy_eV") is not None and math.isfinite(score["energy_eV"])]
            second_pass = []
            if len(settings.models) > 1:
                channels = []
                review = _secondary_pool(eligible, 3 * settings.relaxation_budget, independent,
                                         cancel_event, descriptor_ids=reps, channels=channels)
                second_pass = [candidate(r["candidate_id"]) for r in review]
                initial = set(reps)
                record["secondary_pool"] = {
                    "policy": "all_valid_geometry_interleaved", "eligible_geometries": len(score_by_id),
                    "descriptor_pool_size": len(reps), "initial_descriptor_ids": reps, "channels": channels,
                    "outside_ids": [r["candidate_id"] for r in second_pass if r["candidate_id"] not in initial],
                    "limit": 3 * settings.relaxation_budget,
                    "ordered_candidate_ids": [r["candidate_id"] for r in second_pass]}
            extra, models, calls = secondary_scores(run, second_pass,
                settings.models[1:], metadata, factory, check_cancel, evaluation_budget=evaluation_budget)
            record["models"] = scored["models"] + models
            record["secondary_evaluations"] = record.get("secondary_evaluations", 0) + sum(model.get("single_point_force_evaluations", 0) for model in models)
            if extra:
                reps = _reviewed_ids(reps, independent, [primary, *extra], settings.descriptor_budget)
                record["secondary_pool"]["final_descriptor_ids"] = reps
                record["secondary_pool"]["review_tables"] = extra
            pool = [candidate(cid) for cid in reps]
            admitted_ids = set(reps)
            tables = [[r for r in table if r["candidate_id"] in admitted_ids] for table in [primary, *extra]]
            with FeatureStore(directory) as features:
                interface_features(slab, symbols, pool, feature_store=features, cancel_event=cancel_event, **settings.soap)
                selected, agreement = shortlist(pool, features, tables, settings.relaxation_budget, exploration_ids=independent)
            # JSON remains finite even when a candidate has no prediction.
            for row in selected:
                if not math.isfinite(row["energy_eV"]):
                    row["energy_eV"] = None
            _save_stage(run, record, "shortlist", directory / "shortlist.json", selected)
            record.update(initial_model_agreement=agreement, initial_model_tables=tables)
            publish()
        worklist = _load_checked(run, record, "shortlist")
        # Verify completed outputs before opening a calculator or continuing.
        for item in record["candidates"]:
            if item.get("file") and digest(safe_source(directory, item["file"])) != item["sha256"]:
                raise ValueError("已完成的预优化结构被修改；拒绝续接。")
            structure = Poscar.from_file(safe_source(directory, item["file"]), check_for_potcar=False).structure
            expected = np.vstack((item["endpoint"]["slab_coords"], item["endpoint"]["coords"]))
            if not np.allclose(structure.cart_coords[substrate_ids + adsorbate_ids], expected, atol=1e-8, rtol=0):
                raise ValueError("终点记录与已保存结构不一致；拒绝续接。")
        done = {i["candidate_id"] for i in record["candidates"]}
        pending = [row for row in worklist if row["candidate_id"] not in done]
        record["phase"] = "bounded_pre_relaxation"
        publish()
        if pending:
            say(constraint_text(slab, len(symbols)))
            with factory(settings.models[0]) as calculator:
                calculator.adsorption_identity = metadata.get("identity", {})
                for row in pending:
                    check_cancel()
                    say(f"ML 预弛豫 {len(record['candidates']) + 1}/{len(worklist)}：候选 {row['candidate_id']}。")
                    relaxed = pre_relax(slab, row["coords"], symbols, calculator, model_info=calculator.model_info,
                        internal_bonds=bonds, initial_contacts=row.get("expected_contacts"), cancel_event=cancel_event,
                        progress=lambda step, total, energy, force: say(f"ML 优化进度 {len(record['candidates']) + 1}/{len(worklist)}；步数 {step}/{total}；最大力 {force:.3f} eV/Å"),
                        **settings.relaxation)
                    if relaxed["status"] == "cancelled":
                        # An interrupted attempt is saved, but not marked completed.
                        atomic_json(directory / f"interrupted_{row['candidate_id']}.json", relaxed)
                        raise InterruptedError("预优化已停止；续接时从此起点重做当前尝试。")
                    review = review_endpoint(slab, row["coords"], symbols, relaxed["positions"], bonds,
                                             settings.admission, events=relaxed["events"])
                    endpoint = _endpoint(row, slab, symbols, relaxed["positions"], sampling)
                    energy = relaxed["trajectory"][-1]["energy_eV"] if relaxed["trajectory"] else None
                    qualification = qualify_endpoint(relaxed, review, endpoint["endpoint_geometry_reason"])
                    item = {"candidate_id": row["candidate_id"], "source_file": "../" + row["file"],
                        "shortlist_reason": row.get("shortlist_reason"),
                        "initial_energy_eV": row.get("energy_eV"),
                        "replacement_after_failed_endpoint": bool(record["candidates"] and not record["candidates"][-1]["admitted"]),
                        "status": relaxed["status"], "error": relaxed.get("error"), "events": relaxed["events"],
                        "identity_guard": relaxed.get("identity_guard", {}),
                        "numerical_converged": relaxed["numerical_converged"], "energy_eV": energy,
                        "trajectory_frames": len(relaxed["trajectory"]), "steps": relaxed["steps"],
                        "final_max_force_eV_per_angstrom": relaxed["final_max_force_eV_per_angstrom"],
                        "review": review, "geometry_reason": endpoint["endpoint_geometry_reason"],
                        "identity_events": review["findings"], "actual_contacts": endpoint["expected_contacts"],
                        "surface_atoms": endpoint["surface_atoms"], "binding_mode": endpoint["binding_mode"],
                        "surface_side": row.get("surface_side"), "metrics": endpoint["endpoint_metrics"],
                        "qualification": qualification, "admitted": qualification["recommendable_endpoint"],
                        "endpoint_classification": classify_endpoint(review, numerical_converged=relaxed["numerical_converged"],
                            geometry_reason=endpoint["endpoint_geometry_reason"], events=relaxed["events"]),
                        "endpoint": endpoint}
                    item["file"] = _write_pose(directory, f"structures/{row['candidate_id']}_{uuid.uuid4().hex[:8]}", slab, symbols, endpoint, order)
                    item["sha256"] = digest(directory / item["file"])
                    trajectory_path = (directory / item["file"]).parent / "trajectory.json"
                    atomic_json(trajectory_path, relaxed)
                    item["trajectory"] = str(trajectory_path.relative_to(directory))
                    record["candidates"].append(item)
                    publish()
                    say(f"终点记录 {row['candidate_id']}：{'通过审核' if item['admitted'] else '保留待检查'}。")
        check_cancel()
        record["phase"] = "endpoint_grouping"
        say("正在审核并按实际终点重新分组；未收敛和身份变化项保留待检查。")
        admitted = [i for i in record["candidates"] if i["admitted"]]
        if admitted and "endpoint_scores" not in record:
            record["phase"] = "endpoint_model_review"
            if len(settings.models) > 1:
                say("正在对审核通过的实际终点进行额外模型复核。")
            publish()
            extra, review_models, calls = secondary_scores(directory, admitted, settings.models[1:], metadata, factory, check_cancel,
                                               evaluation_budget=evaluation_budget)
            tables = [[{"candidate_id": i["candidate_id"], "energy_eV": i["energy_eV"], "status": "evaluated"} for i in admitted], *extra]
            _save_stage(run, record, "endpoint_scores", directory / "endpoint_scores.json", tables)
            record["secondary_evaluations"] = record.get("secondary_evaluations", 0) + sum(model.get("single_point_force_evaluations", 0) for model in review_models)
            publish()
        if admitted:
            tables = _load_checked(run, record, "endpoint_scores")
            record["model_agreement"] = compare_model_rankings(tables)
            record["secondary_review_failed"] = any(r["status"] == "failed" for t in tables for r in t)
            for item in admitted:
                item["secondary_force_evidence"] = [
                    {"model_table_index": mi, "model_name": score.get("model_name"), **score["force_evidence"]}
                    for mi, table in enumerate(tables[1:], 1) for score in table
                    if score["candidate_id"] == item["candidate_id"] and score.get("force_evidence")]
        endpoints = []
        for item in admitted:
            row = {**item["endpoint"], "energy_eV": item["energy_eV"]}
            surface = Structure(slab.lattice, slab.species, row["slab_coords"], coords_are_cartesian=True)
            row["geometry_summary"] = pose_summary(row["coords"], surface, symbols, row.get("surface_side", "top"))
            row["geometry_summary"]["contact_signature"] = sorted(
                (roles[e["molecule_index"]], str(slab[e["surface_index"]].specie)) for e in item["actual_contacts"])
            row["geometry_summary"]["partner_signature"] = _partner_signature(item["actual_contacts"], roles, slab)
            item["geometry_summary"] = row["geometry_summary"]
            endpoints.append(row)
        if endpoints:
            global_search = _global_endpoint_search(sampling, settings.admission)
            record["endpoint_ranking"] = "intact_near_surface_energy" if global_search else "target_contact_first"
            with FeatureStore(directory) as features:
                interface_features(slab, symbols, endpoints, feature_store=features, cancel_event=cancel_event, **settings.soap)
                plan = search_plan([{**row, "status": "evaluated"} for row in endpoints], features,
                                    settings.selection_budget, settings.bypass_fraction,
                                    model_tables=tables, thresholds=settings.grouping, permutations=permutations, cancel_event=cancel_event,
                                    prefer_target_contacts=not global_search)
            from .contact_quality import annotate_plan
            annotate_plan(plan, endpoints)
            record["final_selection"] = plan
            record["endpoint_groups"] = [[m["candidate_id"] for m in g["members"]] for g in plan["groups"]]
            for number, i in enumerate(plan["indices"], 1):
                row = endpoints[i]
                item = next(it for it in admitted if it["candidate_id"] == row["candidate_id"])
                destination = directory / "selected" / f"{number:05d}_{row['candidate_id']}" / "POSCAR"
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(directory / item["file"], destination)
                details = dict(plan["selection_details"][i])
                details["selection_explanation"] = details["selection_explanation"].replace("全库最低单点能量", "已审核终点中最低主模型能量").replace("最低模型能量代表", "最低主模型终点能量代表")
                record["recommended"].append({"candidate_id": row["candidate_id"], "state": "pre_relaxed",
                    "file": str(destination.relative_to(directory)), "source_file": item["file"],
                    "selection_reason": plan["reasons"].get(i, "reviewed_endpoint_group"), **details,
                    "primary_model_energy_eV": row["energy_eV"], "relative_primary_model_energy_eV": details["relative_energy_eV"],
                    "numerical_converged": True, "review": item["review"], "sha256": item["sha256"],
                    "qualification": item["qualification"], "secondary_force_evidence": item.get("secondary_force_evidence", []),
                    "energy_quantity": "same_system_model_endpoint_energy;not_adsorption_energy",
                    "ranking_evidence": "single_candidate_no_ranking_evidence" if len(admitted) == 1 else "multiple_reviewed_candidates"})
        record["unresolved"] = {"reason": "no_qualified_endpoints" if not admitted else "budget_limited_provisional_selection",
                                "review_candidate_ids": [i["candidate_id"] for i in record["candidates"] if not i["admitted"]],
                                "unfilled_slots": settings.selection_budget - len(record["recommended"])}
        record["status"] = ("completed_with_errors" if record.get("secondary_review_failed") else "completed") if admitted else "no_qualified_endpoints"
        record["phase"] = "finished"
        say(f"终点审核完成：合格 {len(admitted)} 个；推荐 {len(record['recommended'])} 个不同组代表；其余保留待检查，不补满名额。")
    except InterruptedError as error:
        record.update(status="cancelled", error=str(error))
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        publish()
    return attach_routing({"manifest": str(path), **record}, routing)


@resource_limited
def resume_result(run, source_round=None, *, cancel_event=None, log=None, calculator_factory=None):
    run = Path(run).expanduser().resolve(strict=True)
    if source_round:
        relative = Path(source_round)
        if len(relative.parts) == 1:
            relative /= "backend.json"
        path = safe_source(run, relative)
    else:
        paths = sorted(run.glob("refinement_*/backend.json"), reverse=True)
        path = next((p for p in paths if is_resumable_screening(json.loads(p.read_text(encoding="utf-8")))), None)
        if path is None:
            raise ValueError("没有可续接的分阶段筛选轮次。")
    old = json.loads(path.read_text(encoding="utf-8"))
    settings = BackendOptions.from_dict(old["settings"])
    return screen_relax(run, settings, resume=str(path.relative_to(run)), cancel_event=cancel_event,
                        log=log, calculator_factory=calculator_factory)
