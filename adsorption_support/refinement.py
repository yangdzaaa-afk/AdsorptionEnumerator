"""Durable SOAP selection and bounded, offline model-assisted refinement."""

from __future__ import annotations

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
from .descriptors import contact_class, interface_features, select_diverse, shortlist_ledger
from .energy import compare_model_rankings, pre_relax
from .equivalence import ContactEquivalence
from .geometry import SamplingOptions, _radii
from .models import LocalModelCalculator
from .poscar_writer import CandidatePoscarWriter
from .screening import ContactScreen
from .search import mutate_candidate
from .task_store import atomic_json


REFINEMENT_VERSION = "offline-interface-refinement-1.0"


def _actual_contacts(slab, coords, symbols):
    radii = _radii(symbols)
    surface_radii = _radii([s.specie.symbol for s in slab])
    contacts = []
    for i, point in enumerate(coords):
        limit = float(1.25 * (radii[i] + surface_radii.max()))
        for _, distance, j, image in slab.lattice.get_points_in_sphere(slab.frac_coords, point, limit):
            if distance < 1.25 * (radii[i] + surface_radii[j]):
                contacts.append({"molecule_index": i, "surface_index": int(j),
                                 "image": [int(x) for x in image], "distance": float(distance),
                                 "contact_type": "inferred_geometric_neighbour", "contact_class": "chemical"})
    return sorted(contacts, key=lambda edge: (edge["molecule_index"], edge["surface_index"], edge["image"]))


def _endpoint(row, slab, symbols, positions):
    result = deepcopy(row)
    result["coords"] = np.asarray(positions[len(slab):]).tolist()
    result["slab_coords"] = np.asarray(positions[:len(slab)]).tolist()
    surface = Structure(slab.lattice, slab.species, result["slab_coords"], coords_are_cartesian=True,
                        site_properties=slab.site_properties)
    contacts = _actual_contacts(surface, result["coords"], symbols)
    result["initial_expected_contacts"] = result.get("expected_contacts", [])
    result["expected_contacts"] = contacts
    result["surface_atoms"] = [{"index": edge["surface_index"], "image": edge["image"],
                                "element": str(surface[edge["surface_index"]].specie)} for edge in contacts]
    anchors = {edge["molecule_index"] for edge in contacts}
    centers = {(edge["surface_index"], tuple(edge["image"])) for edge in contacts}
    result["initial_binding_mode"] = result.get("binding_mode")
    result["binding_mode"] = f"actual_{len(anchors)}_anchors_{len(centers)}_centers"
    # Re-use geometric guards, but do not turn the inferred actual contacts
    # into claims about chemical bonds or preserve old target intervals.
    screening_contacts = [{**edge, "interval": [0., 100.]} for edge in contacts]
    reason, flags, metrics = ContactScreen(surface, SamplingOptions()).evaluate(result["coords"], symbols, screening_contacts)
    result.update(endpoint_geometry_reason=reason, endpoint_flags=flags,
                  endpoint_metrics=metrics, actual_contact_basis="1.25_covalent_radius_sum; geometric_only")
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


def refine_result(run, options=None, *, cancel_event=None, log=None, calculator_factory=None):
    """Reopenable postprocessing; original candidates and reports stay intact.

    ``calculator_factory`` is an injection point for independent ASE engines
    and software tests. Normal use loads explicit local model checkpoints.
    Each invocation creates a new refinement directory, preserving old runs.
    """
    settings = options if isinstance(options, BackendOptions) else BackendOptions.from_dict(options)
    run = Path(run).expanduser().resolve()
    metadata_path = run / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = run / f"refinement_{stamp}"
    directory.mkdir(exist_ok=False)
    path = directory / "backend.json"
    record = {"version": REFINEMENT_VERSION, "status": "running", "phase": "input",
              "settings": settings.as_dict(), "candidates": [], "models": [], "recommended": [],
              "scientific_result_qualified": False, "adsorption_energy_calculated": False,
              "DFT_basin_recall_measured": False, "source": "../metadata.json"}
    say = log or (lambda message: None)
    started = time.perf_counter()
    last_publish = started
    last_phase = record["phase"]
    published_summary = None
    def publish():
        nonlocal last_publish, last_phase, published_summary
        now = time.perf_counter()
        timings = record.setdefault("timing_seconds", {})
        timings[last_phase] = timings.get(last_phase, 0.) + now - last_publish
        last_phase, last_publish = record["phase"], now
        record["elapsed_seconds"] = now - started
        atomic_json(path, record)
        summary = {"version": REFINEMENT_VERSION, "status": record["status"],
                   "manifest": str(path.relative_to(run)), "recommended_count": len(record["recommended"])}
        if summary != published_summary:
            metadata["backend_refinement"] = summary
            atomic_json(metadata_path, metadata)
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
        features, descriptor = interface_features(slab, symbols, candidates, **settings.soap, cancel_event=cancel_event)
        record["descriptor"] = descriptor
        initial_budget = settings.selection_budget
        if settings.models:
            class_count = len({contact_class(row) for row in candidates})
            initial_budget = min(settings.relaxation_budget, max(class_count,
                math.ceil(settings.relaxation_budget / (settings.adaptive_rounds + 1))))
        plan = select_diverse(candidates, features, initial_budget)
        record["initial_selection"] = plan
        plan["candidate_ids"] = [candidates[i]["candidate_id"] for i in plan["indices"]]
        publish()
        endpoints, energies = [], []
        factory = calculator_factory or (lambda config: LocalModelCalculator(config, cancel_event=cancel_event))
        state = metadata.get("identity", {})
        state_unsupported = state.get("molecular_charge") not in {None, 0} or state.get("spin_multiplicity") not in {None, 1}
        if settings.models and state_unsupported:
            record["model_skip_reason"] = "declared molecular charge/spin requires a validated combined-system electronic-state model"
        if settings.models and not state_unsupported:
            record["phase"] = "model_pre_relaxation"
            publish()
            with factory(settings.models[0]) as calculator:
                record["models"].append(calculator.model_info)
                worklist = [candidates[index] for index in plan["indices"]]
                random = np.random.default_rng(metadata.get("seed", 61453))
                next_id = maximum_candidate_id + 1
                round_index = 0
                for processed, initial in enumerate(worklist):
                    check_cancel()
                    say(f"模型预弛豫：候选 {initial['candidate_id']}。")
                    bonds = metadata.get("adsorbate_bonds")
                    mapped = None
                    if bonds:
                        inverse_ads = {value + 1: i for i, value in enumerate(adsorbate_ids)}
                        mapped = [{**edge, "i": inverse_ads[edge["i"]], "j": inverse_ads[edge["j"]]} for edge in bonds]
                    starting_slab = Structure(slab.lattice, slab.species, initial.get("slab_coords", slab.cart_coords),
                                              coords_are_cartesian=True, site_properties=slab.site_properties)
                    relaxed = pre_relax(starting_slab, initial["coords"], symbols, calculator, model_info=calculator.model_info,
                                        internal_bonds=mapped, initial_contacts=initial.get("expected_contacts"),
                                        cancel_event=cancel_event, **settings.relaxation)
                    candidate_directory = directory / "pre_relaxed" / str(initial["candidate_id"])
                    candidate_directory.mkdir(parents=True, exist_ok=False)
                    atomic_json(candidate_directory / "trajectory.json", relaxed)
                    item = {"candidate_id": initial["candidate_id"], "source_file": "../" + initial["file"],
                            "parent_candidate_id": initial.get("parent_candidate_id"),
                            "adaptive_round": initial.get("adaptive_round", 0), "mutation": initial.get("mutation"),
                            "adaptive_initial_file": initial.get("adaptive_initial_file"),
                            "status": relaxed["status"], "events": relaxed["events"],
                            "numerical_converged": relaxed["numerical_converged"],
                            "trajectory": str((candidate_directory / "trajectory.json").relative_to(directory)),
                            "model_force_calls_total": getattr(calculator, "calls", None),
                            "energy_eV": relaxed["trajectory"][-1]["energy_eV"] if relaxed["trajectory"] else None}
                    record["candidates"].append(item)
                    if relaxed["trajectory"] and relaxed["status"] not in {"failed", "cancelled"}:
                        endpoint = _endpoint(initial, slab, symbols, relaxed["positions"])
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
                        if endpoint["endpoint_geometry_reason"] is None and not identity_events:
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
                            validated = _endpoint(child, slab, symbols, positions)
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
                        publish()
        check_cancel()
        record["phase"] = "endpoint_groups"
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
                        atoms = Atoms([str(s.specie) for s in slab] + symbols,
                                      positions=np.vstack((row["slab_coords"], row["coords"])),
                                      cell=slab.lattice.matrix, pbc=True, calculator=calculator)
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
            final_features, _ = interface_features(slab, symbols, pool, **settings.soap, cancel_event=cancel_event)
            final_plan = select_diverse(pool, final_features, count - len(bypass), priorities=priorities)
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
            file = _write_pose(directory, f"selected/{i:04d}", slab, symbols, row, order)
            model_energy = next((item["energy_eV"] for item in record["candidates"] if item["candidate_id"] == row["candidate_id"]), None) if row.get("state") == "pre_relaxed" else None
            record["recommended"].append({"candidate_id": row["candidate_id"], "state": row.get("state", "original"),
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
        record["counts"] = {"original_candidates": record["candidate_count"], "descriptor_candidates": len(candidates),
                            "model_relaxation_attempts": len(record["candidates"]),
                            "numerical_converged": sum(item["numerical_converged"] for item in record["candidates"]),
                            "eligible_endpoint_groups": len(groups), "recommended": len(record["recommended"])}
        record["phase"] = "finished"
    except InterruptedError:
        record["status"] = "cancelled"
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        publish()
    return {"manifest": str(path), **record}
