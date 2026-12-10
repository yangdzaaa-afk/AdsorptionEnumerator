"""Durable SOAP selection and bounded, offline model-assisted refinement."""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from pymatgen.core import Molecule, Structure
from pymatgen.io.vasp.inputs import Poscar

from .backend_config import BackendOptions
from .binding import _graph
from .descriptors import FeatureStore, contact_class, interface_features, select_diverse, shortlist_ledger
from .energy import compare_model_rankings, pre_relax, constraint_text
from .endpoint_review import review_endpoint, qualify_endpoint, classify_endpoint
from .equivalence import ContactEquivalence
from .geometry import SamplingOptions, _radii, GeometryLattice
from .models import LocalModelCalculator
from .poscar_writer import CandidatePoscarWriter
from .result_labels import label as status_text
from .runtime_budget import current_budget, resource_limited
from .screening import ContactScreen
from .search import mutate_candidate
from .task_store import atomic_json


REFINEMENT_VERSION = "offline-interface-refinement-1.3"


def _actual_contacts(slab, coords, symbols):
    radii = _radii(symbols)
    surface_radii = _radii([s.specie.symbol for s in slab])
    contacts = []
    lattice = GeometryLattice(slab.lattice.matrix, pbc=slab.lattice.pbc)
    for i, point in enumerate(coords):
        limit = float(1.25 * (radii[i] + surface_radii.max()))
        for _, distance, j, image in lattice.get_points_in_sphere(slab.frac_coords, point, limit):
            if distance < 1.25 * (radii[i] + surface_radii[j]):
                contacts.append({"molecule_index": i, "surface_index": int(j),
                                 "image": [int(x) for x in image], "distance": float(distance),
                                 "contact_type": "inferred_geometric_neighbour", "contact_class": "chemical"})
    return sorted(contacts, key=lambda edge: (edge["molecule_index"], edge["surface_index"], edge["image"]))


def _endpoint(row, slab, symbols, positions, sampling):
    result = deepcopy(row)
    result["coords"] = np.asarray(positions[len(slab):]).tolist()
    result["slab_coords"] = np.asarray(positions[:len(slab)]).tolist()
    surface = Structure(slab.lattice, slab.species, result["slab_coords"], coords_are_cartesian=True,
                        site_properties=slab.site_properties)
    contacts = _actual_contacts(surface, result["coords"], symbols)
    result["initial_expected_contacts"] = result.get("initial_expected_contacts", result.get("expected_contacts", []))
    result["expected_contacts"] = contacts
    result["surface_atoms"] = [{"index": edge["surface_index"], "image": edge["image"],
                                "element": str(surface[edge["surface_index"]].specie)} for edge in contacts]
    anchors = {edge["molecule_index"] for edge in contacts}
    centers = {(edge["surface_index"], tuple(edge["image"])) for edge in contacts}
    result["initial_binding_mode"] = result.get("initial_binding_mode", result.get("binding_mode"))
    result["binding_mode"] = f"actual_{len(anchors)}_anchors_{len(centers)}_centers"
    # Only original targets receive the same exemption as at generation.
    # New neighbors remain observations, never automatic collision exemptions.
    reason, flags, metrics = ContactScreen(surface, sampling).evaluate(
        result["coords"], symbols, result["initial_expected_contacts"])
    result.update(endpoint_geometry_reason=reason, endpoint_flags=flags,
                  endpoint_metrics=metrics, actual_contact_basis="1.25_covalent_radius_sum; geometric_only")
    if sampling.geometry_mode == "particle":
        from pymatgen.core import Lattice
        periodic = Structure(Lattice(surface.lattice.matrix), surface.species, surface.cart_coords,
                             coords_are_cartesian=True, site_properties=surface.site_properties)
        export_reason, export_flags, _ = ContactScreen(periodic, sampling).evaluate(
            result["coords"], symbols, result["initial_expected_contacts"])
        result["endpoint_export_reason"] = export_reason
        if export_reason is not None:
            result["endpoint_geometry_reason"] = reason or "particle_export_periodic_overlap"
            result["endpoint_flags"] = sorted(set(flags+export_flags+["particle_export_periodic_overlap"]))
    return result


def _groups(slab, molecule, candidates, tolerance=.002):
    """Conservative grouping: whole-substrate agreement plus coherent contact graph."""
    groups, indices = [], []
    for i, candidate in enumerate(candidates):
        substrate = np.asarray(candidate.get("slab_coords", slab.cart_coords))
        surface = Structure(slab.lattice, slab.species, substrate, coords_are_cartesian=True,
                            site_properties=slab.site_properties)
        contacts = _actual_contacts(surface, candidate["coords"], [str(s.specie) for s in molecule])
        for group_index, group in enumerate(groups):
            if np.max(np.linalg.norm(substrate - group["substrate"], axis=1)) > tolerance:
                continue
            match = group["matcher"].match_or_add(candidate["coords"], contacts,
                                                  side=candidate.get("surface_side", "top"), add=False)
            if match is not None:
                group["members"].append(i)
                indices.append(group_index)
                break
        else:
            matcher = ContactEquivalence(surface, molecule, tolerance, approximate=True)
            matcher.match_or_add(candidate["coords"], contacts,
                                 side=candidate.get("surface_side", "top"))
            groups.append({"substrate": substrate, "matcher": matcher, "members": [i]})
            indices.append(len(groups) - 1)
    return [group["members"] for group in groups], indices


def _write_pose(root, name, slab, symbols, candidate, order):
    path = root / name / "POSCAR"
    path.parent.mkdir(parents=True, exist_ok=False)
    surface = Structure(slab.lattice, slab.species, candidate.get("slab_coords", slab.cart_coords),
                        coords_are_cartesian=True, site_properties=slab.site_properties)
    CandidatePoscarWriter(surface, symbols, order, "provisional adsorption candidate; see backend.json").write(path, candidate["coords"])
    return str(path.relative_to(root))


@resource_limited
def refine_result(run, options=None, *, cancel_event=None, log=None, calculator_factory=None):
    from .model_routing import attach_routing, route_options
    settings = options if isinstance(options, BackendOptions) else BackendOptions.from_dict(options)
    if settings.screening_strategy == "geometry" or (settings.research_goal == "training_data" and settings.training_output == "all"):
        from dataclasses import replace
        settings = replace(settings, models=())
    routed, report = route_options(run, settings, injected=calculator_factory is not None, log=log)
    result = _refine_result(run, routed, cancel_event=cancel_event, log=log, calculator_factory=calculator_factory,
                            routing=report)
    return attach_routing(result, report)


def _refine_result(run, options=None, *, cancel_event=None, log=None, calculator_factory=None, routing=None):
    """Reopenable postprocessing; original candidates and reports stay intact.

    ``calculator_factory`` is an injection point for independent ASE engines
    and software tests. Normal use loads explicit local model checkpoints.
    Each invocation creates a new refinement directory, preserving old runs.
    """
    settings = options if isinstance(options, BackendOptions) else BackendOptions.from_dict(options)
    if settings.research_goal == "training_data" or settings.screening_strategy == "geometry":
        from .single_point import screen_single_points
        return screen_single_points(run, settings, cancel_event=cancel_event, log=log,
                                    calculator_factory=calculator_factory)
    if settings.models and settings.effective_model_mode == "screen_relax":
        from .staged_screening import screen_relax
        return screen_relax(run, settings, cancel_event=cancel_event, log=log,
                            calculator_factory=calculator_factory)
    if settings.models and settings.model_mode == "single_point":
        from .single_point import screen_single_points
        return screen_single_points(run, settings, cancel_event=cancel_event, log=log,
                                    calculator_factory=calculator_factory)
    run = Path(run).expanduser().resolve()
    metadata_path = run / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sampling = SamplingOptions.from_dict(metadata["sampling"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = run / f"refinement_{stamp}"
    directory.mkdir(exist_ok=False)
    path = directory / "backend.json"
    record = {"version": REFINEMENT_VERSION, "status": "running", "phase": "input",
              "research_goal": "structure_search", "vasp_task": "geometry_optimization",
              "settings": settings.as_dict(), "candidates": [], "models": [], "recommended": [],
              "scientific_result_qualified": False, "adsorption_energy_calculated": False,
              "DFT_basin_recall_measured": False, "source": "../metadata.json"}
    record["model_routing"] = routing or {}
    say = log or (lambda message: None)
    started = time.perf_counter()
    last_publish = started
    last_phase = record["phase"]
    published_summary = None
    resources = ExitStack()
    budget = current_budget()
    def publish():
        nonlocal last_publish, last_phase, published_summary
        now = time.perf_counter()
        timings = record.setdefault("timing_seconds", {})
        timings[last_phase] = timings.get(last_phase, 0.) + now - last_publish
        last_phase, last_publish = record["phase"], now
        record["elapsed_seconds"] = now - started
        if budget is not None:
            record["runtime_resources"] = budget.summary()
        successful_calls = max((item.get("model_force_calls_total") or 0 for item in record["candidates"]), default=0)
        recorded_frames = sum(item.get("trajectory_frames", 0) for item in record["candidates"])
        record["counts"] = {"original_candidates": record.get("candidate_count", 0),
                            "descriptor_candidates": len(record.get("input_candidate_sha256", {})),
                            "model_relaxation_attempts": len(record["candidates"]),
                            "model_energy_force_evaluations": max(successful_calls, recorded_frames),
                            "numerical_converged": sum(bool(item.get("numerical_converged")) for item in record["candidates"]),
                            "eligible_endpoint_groups": len(record.get("endpoint_groups", [])),
                            "recommended": len(record["recommended"])}
        # Count successful primary-model calls. For external calculators that
        # do not expose calls, recorded trajectory frames give a lower bound.
        evaluated = record["counts"]["model_energy_force_evaluations"]
        basis = ("ML_pre_relaxation_and_SOAP_diversity" if any(item.get("state") == "pre_relaxed" for item in record["recommended"])
                 else "SOAP_geometry_diversity_only" if record["recommended"] else "selection_pending")
        record["screening_basis"] = basis
        atomic_json(path, record)
        summary = {"version": REFINEMENT_VERSION, "status": record["status"],
                   "research_goal": "structure_search", "vasp_task": "geometry_optimization",
                   "manifest": str(path.relative_to(run)), "recommended_count": len(record["recommended"]),
                   "selection_directory": str(directory.relative_to(run) / "selected"),
                   "requested_models": len(settings.models), "loaded_models": len(record["models"]),
                   "model_relaxation_attempts": len(record["candidates"]),
                   "model_energy_force_evaluations": evaluated, "basis": basis,
                   "error": record.get("error") or record.get("model_skip_reason")}
        if summary != published_summary:
            metadata["backend_refinement"] = summary
            atomic_json(metadata_path, metadata)
            atomic_json(run / "recommendations.json", {**summary,
                "models": record["models"], "recommended": record["recommended"],
                "error": record.get("error") or record.get("model_skip_reason")})
            published_summary = dict(summary)
    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("联合后端已停止并保留结果。")
    publish()
    try:
        # Resolve roles through the output mapping, not element guesses. This
        # still works after moving the entire result directory.
        ledger = run / Path(metadata.get("candidate_ledger", "candidate_ledger.jsonl")).name
        candidates, shortlist = shortlist_ledger(ledger, settings.descriptor_budget,
                                                 seed=metadata.get("seed", 61453), cancel_event=cancel_event)
        record["descriptor_shortlist"] = shortlist
        shortlist["candidate_ids"] = [row["candidate_id"] for row in candidates]
        for row in candidates:
            source = run / Path(row["file"]).name
            if not source.is_file():
                raise ValueError(f"候选文件缺失：{source}")
        if not candidates:
            record["status"] = "no_valid_candidates"
            publish()
            return {"manifest": str(path), **record}
        structure = Poscar.from_file(run / candidates[0]["file"], check_for_potcar=False).structure
        substrate_ids = [i - 1 for i in metadata["substrate_poscar_indices"]]
        adsorbate_ids = [i - 1 for i in metadata["adsorbate_poscar_indices"]]
        slab = Structure.from_sites([structure[i] for i in substrate_ids], to_unit_cell=False)
        from .surface_input import apply_geometry_mode
        slab = apply_geometry_mode(slab, sampling.geometry_mode)
        symbols = [str(structure[i].specie) for i in adsorbate_ids]
        molecule = Molecule(symbols, candidates[0]["coords"])
        if metadata.get("molecular_graph_molblock"):
            molecule.properties["source_molblock"] = metadata["molecular_graph_molblock"]
        elif metadata.get("smiles"):
            molecule.properties["canonical_smiles"] = metadata["smiles"]
        inverse = {output: original for original, output in enumerate(substrate_ids + adsorbate_ids)}
        order = [inverse[i] for i in range(len(structure))]
        original_hashes = {row["file"]: hashlib.sha256((run / row["file"]).read_bytes()).hexdigest() for row in candidates}
        record.update(candidate_count=shortlist["source_count"], input_candidate_sha256=original_hashes,
                      input_candidate_sha256_scope="descriptor_shortlist; original candidates not modified",
                      atom_order="substrate_internal_then_adsorbate_internal",
                      poscar_to_internal_order=order)
        maximum_candidate_id = shortlist["maximum_candidate_id"]
        record["phase"] = "SOAP_initial_selection"
        check_cancel()
        say(f"SOAP 几何多样性：候选库 {shortlist['source_count']} 个，本轮描述符池 {len(candidates)} 个；最终推荐上限 {settings.selection_budget} 个。")
        if not settings.models:
            say("ML 已跳过：已注册模型均不符合当前输入的适用域。本轮按 SOAP 几何多样性选样。"
                if (routing or {}).get("requested_count") else
                "ML 未启用：没有本地模型配置。本轮仅按 SOAP 几何多样性选样，不计算模型能量或力。")
        store = resources.enter_context(FeatureStore(directory, cache_bytes=min(256 * 2**20, budget.limit // 20))) if budget else None
        features, descriptor = interface_features(slab, symbols, candidates, **settings.soap,
                                                   cancel_event=cancel_event, feature_store=store)
        if store is not None:
            descriptor["storage"] = {"kind": "temporary_disk_with_bounded_read_cache",
                                     "cache_limit_bytes": store.cache_limit, "data_bytes": store.data_bytes}
        record["descriptor"] = descriptor
        initial_budget = settings.selection_budget
        if settings.models:
            class_count = len({contact_class(row) for row in candidates})
            initial_budget = min(settings.relaxation_budget, max(class_count,
                math.ceil(settings.relaxation_budget / (settings.adaptive_rounds + 1))))
        plan = select_diverse(candidates, features, initial_budget)
        record["initial_selection"] = plan
        plan["candidate_ids"] = [candidates[i]["candidate_id"] for i in plan["indices"]]
        if store is not None:
            store.clear_cache()
        publish()
        endpoints, energies = [], []
        factory = calculator_factory or (lambda config: LocalModelCalculator(config, cancel_event=cancel_event))
        state = metadata.get("identity", {})
        state_unsupported = state.get("molecular_charge") not in {None, 0} or state.get("spin_multiplicity") not in {None, 1}
        if settings.models and state_unsupported:
            record["model_skip_reason"] = "declared molecular charge/spin requires a validated combined-system electronic-state model"
        if settings.models and not state_unsupported:
            if budget is not None:
                budget.expected_evaluations = settings.relaxation_budget * (settings.relaxation.get("max_steps", 50) + 1)
            record["phase"] = "model_pre_relaxation"
            publish()
            say("正在加载本地 ML 模型…")
            say(constraint_text(slab, len(symbols)))
            with factory(settings.models[0]) as calculator:
                calculator.adsorption_identity = metadata.get("identity", {})
                record["models"].append(calculator.model_info)
                say(f"ML 模型已加载：{calculator.model_info.get('name', settings.models[0]['kind'])}；"
                    f"设备 {calculator.model_info.get('device', '未记录')}；预弛豫总预算 {settings.relaxation_budget} 个起点。")
                worklist = [candidates[index] for index in plan["indices"]]
                random = np.random.default_rng(metadata.get("seed", 61453))
                next_id = maximum_candidate_id + 1
                round_index = 0
                for processed, initial in enumerate(worklist):
                    check_cancel()
                    say(f"ML 预弛豫 {processed + 1}/{settings.relaxation_budget}：候选 {initial['candidate_id']}。")
                    bonds = metadata.get("adsorbate_bonds")
                    mapped = None
                    if bonds:
                        inverse_ads = {value + 1: i for i, value in enumerate(adsorbate_ids)}
                        mapped = [{**edge, "i": inverse_ads[edge["i"]], "j": inverse_ads[edge["j"]]} for edge in bonds]
                    starting_slab = Structure(slab.lattice, slab.species, initial.get("slab_coords", slab.cart_coords),
                                              coords_are_cartesian=True, site_properties=slab.site_properties)
                    def step_progress(step, maximum, energy, force):
                        say(f"ML 优化进度 {processed + 1}/{settings.relaxation_budget}；"
                            f"步数 {step}/{maximum}；最大力 {force:.3f} eV/Å")
                    relaxed = pre_relax(starting_slab, initial["coords"], symbols, calculator, model_info=calculator.model_info,
                                        internal_bonds=mapped, initial_contacts=initial.get("expected_contacts"),
                                        cancel_event=cancel_event, progress=step_progress, **settings.relaxation)
                    candidate_directory = directory / "pre_relaxed" / str(initial["candidate_id"])
                    candidate_directory.mkdir(parents=True, exist_ok=False)
                    atomic_json(candidate_directory / "trajectory.json", relaxed)
                    item = {"candidate_id": initial["candidate_id"], "source_file": "../" + initial["file"],
                            "parent_candidate_id": initial.get("parent_candidate_id"),
                            "adaptive_round": initial.get("adaptive_round", 0), "mutation": initial.get("mutation"),
                            "adaptive_initial_file": initial.get("adaptive_initial_file"),
                            "status": relaxed["status"], "events": relaxed["events"],
                            "identity_guard": relaxed.get("identity_guard", {}),
                            "numerical_converged": relaxed["numerical_converged"],
                            "trajectory": str((candidate_directory / "trajectory.json").relative_to(directory)),
                            "trajectory_frames": len(relaxed["trajectory"]),
                            "model_force_calls_total": getattr(calculator, "calls", None),
                            "energy_eV": relaxed["trajectory"][-1]["energy_eV"] if relaxed["trajectory"] else None}
                    item["final_max_force_eV_per_angstrom"] = relaxed.get("final_max_force_eV_per_angstrom")
                    item["steps"] = relaxed["trajectory"][-1]["step"] if relaxed["trajectory"] else None
                    say(f"ML 候选 {initial['candidate_id']}：{status_text(relaxed['status'])}；E={item['energy_eV']} eV；"
                        f"最大力={item['final_max_force_eV_per_angstrom']} eV/Å；累计力计算 {getattr(calculator, 'calls', '未记录')} 次。")
                    record["candidates"].append(item)
                    if relaxed["trajectory"] and relaxed["status"] not in {"failed", "cancelled"}:
                        endpoint = _endpoint(initial, slab, symbols, relaxed["positions"], sampling)
                        endpoint.update(state="pre_relaxed", numerical_converged=relaxed["numerical_converged"])
                        item["geometry_reason"] = endpoint["endpoint_geometry_reason"]
                        item["actual_contacts"] = endpoint["expected_contacts"]
                        item["surface_atoms"] = endpoint["surface_atoms"]
                        item["binding_mode"] = endpoint["binding_mode"]
                        item["surface_side"] = endpoint.get("surface_side")
                        item["metrics"] = endpoint["endpoint_metrics"]
                        identity_events = {e["event"] for e in relaxed["events"]} & {"internal_dissociation", "hydrogen_transfer", "desorption_trend"}
                        item["identity_events"] = sorted(identity_events)
                        item["file"] = _write_pose(directory, f"structures/{initial['candidate_id']}", slab, symbols, endpoint, order)
                        item["sha256"] = hashlib.sha256((directory / item["file"]).read_bytes()).hexdigest()
                        review = review_endpoint(starting_slab, initial["coords"], symbols, relaxed["positions"], mapped,
                                                 settings.admission, events=relaxed["events"])
                        item["review"] = review
                        item["qualification"] = qualify_endpoint(relaxed, review, endpoint["endpoint_geometry_reason"])
                        item["endpoint_classification"] = classify_endpoint(review, numerical_converged=relaxed["numerical_converged"],
                            geometry_reason=endpoint["endpoint_geometry_reason"], events=relaxed["events"])
                        item["admitted"] = item["qualification"]["recommendable_endpoint"]
                        if item["admitted"]:
                            endpoints.append(endpoint)
                            energies.append(item["energy_eV"])
                    publish()
                    if relaxed["status"] == "cancelled":
                        raise InterruptedError("预弛豫取消。")
                    remaining = settings.relaxation_budget - len(record["candidates"])
                    if processed + 1 == len(worklist) and remaining > 0 and round_index < settings.adaptive_rounds and endpoints:
                        round_index += 1
                        feedback_groups, _ = _groups(slab, molecule, endpoints)
                        parents = [min(group, key=lambda i: (not endpoints[i]["numerical_converged"], energies[i])) for group in feedback_groups]
                        parents.sort(key=lambda i: energies[i])
                        allowance = math.ceil(remaining / (settings.adaptive_rounds - round_index + 1))
                        generated, rejected = 0, 0
                        for attempt in range(allowance * 8):
                            check_cancel()
                            parent = endpoints[parents[attempt % len(parents)]]
                            child = mutate_candidate(parent, _graph(molecule), random, next_id, round_index)
                            next_id += 1
                            positions = np.vstack((child.get("slab_coords", slab.cart_coords), child["coords"]))
                            validated = _endpoint(child, slab, symbols, positions, sampling)
                            if validated["endpoint_geometry_reason"] is not None:
                                rejected += 1
                                continue
                            child["adaptive_initial_file"] = _write_pose(directory, f"adaptive_initial/{child['candidate_id']}", slab, symbols, child, order)
                            worklist.append(child)
                            generated += 1
                            if generated >= allowance:
                                break
                        record.setdefault("adaptive_rounds", []).append({"round": round_index,
                            "parent_group_count": len(feedback_groups), "generated": generated,
                            "geometry_rejected_mutations": rejected, "seed": metadata.get("seed", 61453)})
                        say(f"预选阶段：反馈补采第 {round_index} 轮，新增 {generated} 个起点，计入总预算。")
                        publish()
        check_cancel()
        record["phase"] = "endpoint_groups"
        say("预选阶段：检查模型终点并合并严格相近的结构…" if settings.models else "预选阶段：核对几何代表并合并严格相近的结构…")
        groups, _ = _groups(slab, molecule, endpoints) if endpoints else ([], [])
        representatives = [min(members, key=lambda i: (not endpoints[i]["numerical_converged"], energies[i])) for members in groups]
        record["endpoint_groups"] = [[endpoints[i]["candidate_id"] for i in members] for members in groups]
        publish()
        # Secondary models evaluate representatives at the same geometry.
        # Relative ranks are per model; raw offsets are never averaged.
        if representatives and len(settings.models) > 1:
            from ase import Atoms
            record["phase"] = "secondary_model_validation"
            for model in settings.models[1:]:
                with factory(model) as calculator:
                    record["models"].append(calculator.model_info)
                    evaluations = []
                    for i in representatives:
                        check_cancel()
                        row = endpoints[i]
                        from .geometry import boundary_conditions
                        atoms = Atoms([str(s.specie) for s in slab] + symbols,
                                      positions=np.vstack((row["slab_coords"], row["coords"])),
                                      cell=slab.lattice.matrix, pbc=boundary_conditions(slab)["calculator_pbc"], calculator=calculator)
                        atoms.set_tags([1] * len(slab) + [2] * len(symbols))
                        atoms.info["adsorption_identity"] = metadata.get("identity", {})
                        try:
                            evaluations.append({"candidate_id": row["candidate_id"], "energy_eV": float(atoms.get_potential_energy()),
                                                "max_force_eV_per_angstrom": float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
                                                "status": "evaluated"})
                        except InterruptedError:
                            raise
                        except Exception as error:
                            evaluations.append({"candidate_id": row["candidate_id"], "status": "failed", "error": str(error)})
                    successful = [r["energy_eV"] for r in evaluations if r["status"] == "evaluated"]
                    for evaluation in evaluations:
                        if evaluation["status"] == "evaluated":
                            evaluation["relative_energy_eV"] = evaluation["energy_eV"] - min(successful)
                    record.setdefault("secondary_evaluations", []).append({"model": calculator.model_info, "evaluations": evaluations})
                    publish()
            primary = [{"candidate_id": endpoints[i]["candidate_id"], "energy_eV": energies[i], "status": "evaluated"}
                       for i in representatives]
            record["model_agreement"] = compare_model_rankings(
                [primary, *(item["evaluations"] for item in record["secondary_evaluations"])])
        record["phase"] = "recommendation"
        say("预选阶段：综合接触类别、能量和结构差异形成推荐…" if settings.models else
            "预选阶段：按接触类别和结构差异形成几何推荐…")
        count = min(settings.selection_budget, len(candidates))
        bypass_count = min(max(0, count - 1), math.ceil(count * settings.bypass_fraction)) if endpoints else count
        bypass_plan = select_diverse(candidates, features, max(1, bypass_count))
        bypass = [deepcopy(candidates[i]) for i in bypass_plan["indices"][:bypass_count]]
        for row in bypass:
            row["state"] = "original_model_bypass"
            row["selection_reason"] = "geometric_diversity_with_model_bypass"
        pool = [endpoints[i] for i in representatives]
        priorities = [energies[i] for i in representatives]
        agreement = {row["candidate_id"]: row for row in record.get("model_agreement", {}).get("candidates", [])}
        if agreement and len(agreement) == len(pool):
            priorities = [agreement[row["candidate_id"]]["consensus_rank"] for row in pool]
        selected = []
        if pool and count > len(bypass):
            final_store = resources.enter_context(FeatureStore(directory, cache_bytes=min(256 * 2**20, budget.limit // 20))) if budget else None
            final_features, _ = interface_features(slab, symbols, pool, **settings.soap,
                                                    cancel_event=cancel_event, feature_store=final_store)
            final_plan = select_diverse(pool, final_features, count - len(bypass), priorities=priorities)
            if final_store is not None:
                final_store.clear_cache()
            record["final_selection"] = final_plan
            selected = [{**pool[i], "selection_reason": final_plan["reasons"][i]} for i in final_plan["indices"]]
            # Reserve one available slot for genuine ranking disagreement,
            # while keeping the first class/energy representative intact.
            if agreement and len(selected) >= 2:
                novel = max(pool, key=lambda row: agreement.get(row["candidate_id"], {}).get("rank_span", 0.))
                if agreement.get(novel["candidate_id"], {}).get("rank_span", 0.) > 0 and novel not in selected:
                    selected[-1] = {**novel, "selection_reason": "model_rank_disagreement"}
                    record["disagreement_representative"] = novel["candidate_id"]
        for row in bypass:
            before, _ = _groups(slab, molecule, selected)
            after, _ = _groups(slab, molecule, selected + [row])
            if len(after) > len(before):
                selected.append(row)
        # Fill spare slots with originals, comparing with written endpoints to
        # avoid exporting an unchanged initial structure twice.
        group_candidates = selected.copy()
        original_plan = select_diverse(candidates, features, min(len(candidates), max(count * 3, 1)))
        for i in original_plan["indices"]:
            if len(selected) >= count:
                break
            row = deepcopy(candidates[i])
            row["state"] = "original_diversity"
            row["selection_reason"] = "spare_budget_original_geometric_diversity"
            before, _ = _groups(slab, molecule, group_candidates)
            after, _ = _groups(slab, molecule, group_candidates + [row])
            if len(after) > len(before):
                selected.append(row)
                group_candidates.append(row)
        for i, row in enumerate(selected, 1):
            from .contact_quality import fields as contact_quality
            file = _write_pose(directory, f"selected/{i:04d}", slab, symbols, row, order)
            model_energy = next((item["energy_eV"] for item in record["candidates"] if item["candidate_id"] == row["candidate_id"]), None) if row.get("state") == "pre_relaxed" else None
            record["recommended"].append({**contact_quality(row), "candidate_id": row["candidate_id"], "state": row.get("state", "original"),
                                           "file": file, "contact_class": contact_class(row),
                                           "expected_contacts": row.get("expected_contacts", []),
                                           "nearest_pair": row.get("endpoint_metrics", row).get("nearest_pair"),
                                           "selection_reason": row.get("selection_reason"),
                                           "primary_model_energy_eV": model_energy,
                                           "relative_primary_model_energy_eV": model_energy - min(energies) if model_energy is not None and energies else None,
                                           "energy_quantity": "within_same_model_combined_system; not_adsorption_energy",
                                           "numerical_converged": row.get("numerical_converged"),
                                           "sha256": hashlib.sha256((directory / file).read_bytes()).hexdigest()})
        failures = (any(r["status"] == "failed" for r in record["candidates"])
                    or any(r["status"] == "failed" for table in record.get("secondary_evaluations", [])
                           for r in table["evaluations"]))
        record["status"] = "completed_with_errors" if failures else "completed"
        if record.get("model_skip_reason"):
            record["status"] = "completed_with_model_skips"
        record["phase"] = "finished"
        say(f"重点查看推荐的 {len(record['recommended'])} 个结构：{directory / 'selected'}；候选库 {record['candidate_count']} 个保留用于追溯。")
    except InterruptedError:
        record["status"] = "cancelled"
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        resources.close()
        publish()
    if settings.models:
        say(f"ML 执行汇总：请求 {len(settings.models)} 个模型，已加载 {len(record['models'])} 个；"
            f"预弛豫尝试 {len(record['candidates'])} 个；成功能量/力计算 {record['counts']['model_energy_force_evaluations']} 次。")
    say(f"选样后处理状态：{status_text(record['status'])}；{record.get('error') or record.get('model_skip_reason') or '记录已保存。'}")
    return {"manifest": str(path), **record}
