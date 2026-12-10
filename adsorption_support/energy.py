"""Optional caller-supplied ASE calculations; geometry generation needs none.

No model is downloaded, discovered, or loaded here. Calculator execution,
numerical convergence, declared model qualification, and scientific result
qualification are distinct records. Relative scan energies are differences
within the combined system, never adsorption energies.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
import math

from ase import Atoms
from ase.constraints import FixScaled
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import find_mic
from ase.optimize import BFGS, FIRE
import numpy as np
from scipy.stats import rankdata
from .geometry import boundary_conditions


def _model_info(model_info):
    if not isinstance(model_info, dict):
        raise ValueError("model_info must explicitly declare calculator identity, scope and validation evidence")
    result = deepcopy(model_info)
    result.setdefault("name", "Not provided")
    result.setdefault("scope", "Not provided")
    result.setdefault("validation_evidence", [])
    result.setdefault("qualified", False)
    result["qualified"] = bool(result["qualified"])
    result["qualification_basis"] = "caller declaration; not independently verified by this module"
    json.dumps(result, allow_nan=False)
    return result


def _system(slab, coords, symbols, calculator):
    if calculator is None:
        raise ValueError("an explicit ASE Calculator is required; no model is loaded automatically")
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (len(symbols), 3) or not np.isfinite(coords).all():
        raise ValueError("adsorbate coordinates must be finite N×3 coordinates matching symbols")
    if not len(slab) or not slab.is_ordered:
        raise ValueError("slab must be nonempty and ordered")
    atoms = Atoms(
        [site.specie.symbol for site in slab] + list(symbols),
        positions=np.vstack((slab.cart_coords, coords)),
        cell=slab.lattice.matrix, pbc=boundary_conditions(slab)["calculator_pbc"], calculator=calculator,
    )
    flags = slab.site_properties.get("selective_dynamics")
    tags = [0 if flags is not None and flags[i] is not None and not any(flags[i]) else 1 for i in range(len(slab))]
    atoms.set_tags(tags + [2] * len(symbols))
    atoms.info["adsorption_boundary_conditions"] = boundary_conditions(slab)
    return atoms


def _energy_and_force(atoms, require_force=True):
    energy = float(atoms.get_potential_energy())
    try:
        forces = np.asarray(atoms.get_forces(), dtype=float)
    except NotImplementedError:
        if require_force:
            raise
        forces = None
    if forces is None:
        if not math.isfinite(energy):
            raise ValueError("calculator returned nonfinite energy")
        return energy, None
    if not math.isfinite(energy) or not np.isfinite(forces).all():
        raise ValueError("calculator returned nonfinite energy or force")
    fmax = float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0
    return energy, fmax


def scan_normal_shifts(
    slab, adsorbate_coords, symbols, calculator, *, normal, shifts=(-0.3, 0.0, 0.3),
    model_info,
):
    """Evaluate a combined-system normal-shift curve without changing inputs.

    ``relative_energy_eV`` references the lowest successfully evaluated point
    in this finite scan, not separated slab/molecule reference energies. Failed
    points remain explicit. This function does not select or delete poses.
    """
    model = _model_info(model_info)
    direction = np.array(normal, dtype=float, copy=True)
    norm = float(np.linalg.norm(direction))
    if direction.shape != (3,) or not np.isfinite(direction).all() or norm <= 1e-12:
        raise ValueError("normal must be a finite nonzero 3-vector")
    direction /= norm
    shift_values = tuple(float(value) for value in shifts)
    if not shift_values or not all(math.isfinite(value) for value in shift_values):
        raise ValueError("normal scan requires finite nonempty shifts")
    original = np.asarray(adsorbate_coords, dtype=float).copy()
    atoms = _system(slab, original, symbols, calculator)
    rows = []
    for shift in shift_values:
        atoms.positions[len(slab):] = original + shift * direction
        try:
            energy, fmax = _energy_and_force(atoms, require_force=False)
            rows.append({"shift_angstrom": shift, "energy_eV": energy,
                         "max_force_eV_per_angstrom": fmax, "status": "evaluated"})
        except Exception as error:
            rows.append({"shift_angstrom": shift, "energy_eV": None,
                         "relative_energy_eV": None, "status": "failed",
                         "error": f"{type(error).__name__}: {error}"})
    successful = [row["energy_eV"] for row in rows if row["status"] == "evaluated"]
    if successful:
        minimum = min(successful)
        for row in rows:
            if row["energy_eV"] is not None:
                row["relative_energy_eV"] = row["energy_eV"] - minimum
    return {"method": "normal_shift_scan", "normal": direction.tolist(), "points": rows,
            "status": "evaluated" if len(successful) == len(rows) else "partial" if successful else "failed",
            "energy_quantity": "combined_system_total_energy",
            "relative_energy_reference": "lowest successful point of this finite scan",
            "adsorption_energy_calculated": False, "model": model,
            "scientific_result_qualified": False,
            "scientific_status": "candidate curve; interface-model validation remains external",
            "poses_pruned": False}


def _pair_distances(positions, first, second, cell, pbc):
    if not first or not second:
        return np.empty((len(first), len(second)))
    vectors = positions[np.asarray(first)][:, None, :] - positions[np.asarray(second)][None, :, :]
    if cell is not None:
        _, distances = find_mic(vectors.reshape(-1, 3), cell, pbc=pbc)
        return distances.reshape(len(first), len(second))
    return np.linalg.norm(vectors, axis=2)


def detect_trajectory_events(
    frames, symbols, substrate_indices, adsorbate_indices, *, internal_bonds=None,
    initial_contacts=None, cell=None, pbc=True, persistence=2,
    bond_on_scale=1.15, bond_off_scale=1.40,
    desorption_distance=3.5, reconstruction_displacement=0.5,
):
    """Replay the same incremental monitor used during live pre-relaxation."""
    monitor = _trajectory_event_updates(
        symbols, substrate_indices, adsorbate_indices, internal_bonds=internal_bonds,
        initial_contacts=initial_contacts, cell=cell, pbc=pbc, persistence=persistence,
        bond_on_scale=bond_on_scale, bond_off_scale=bond_off_scale,
        desorption_distance=desorption_distance, reconstruction_displacement=reconstruction_displacement)
    next(monitor)
    return [event for frame in frames for event in monitor.send(frame)]


def _trajectory_event_updates(
    symbols, substrate_indices, adsorbate_indices, *, internal_bonds=None,
    initial_contacts=None, cell=None, pbc=True, persistence=2,
    bond_on_scale=1.15, bond_off_scale=1.40,
    desorption_distance=3.5, reconstruction_displacement=0.5,
):
    """Describe provisional geometric events using hysteresis and persistence.

    Frame ``positions`` and internal bond ``i,j`` indices refer to the same
    complete atom order. Interface contacts use global ``i,j`` or the sampler's
    adsorbate-local ``molecule_index`` / slab-global ``surface_index`` form.
    Hydrogen ownership is tracked for H atoms in either role against heavy
    atoms in either role. A changed owner must persist for at least two frames;
    the event records global zero-based indices, roles, and persistent duration.
    Distance-based events are annotations, not chemical identities, reaction
    barriers or stable basins.
    """
    if not isinstance(persistence, int) or persistence < 2:
        raise ValueError("trajectory events require persistence of at least two frames")
    if not 0 < bond_on_scale < bond_off_scale:
        raise ValueError("bond hysteresis requires 0 < on scale < off scale")
    substrate = [int(index) for index in substrate_indices]
    adsorbate = [int(index) for index in adsorbate_indices]
    if (set(substrate) & set(adsorbate) or len(set(substrate)) != len(substrate)
            or len(set(adsorbate)) != len(adsorbate)
            or any(i < 0 or i >= len(symbols) for i in substrate + adsorbate)):
        raise ValueError("trajectory roles must be disjoint valid atom indices")
    def coordinates(frame):
        xyz = np.asarray(frame["positions"], dtype=float)
        if xyz.shape != (len(symbols), 3) or not np.isfinite(xyz).all():
            raise ValueError("trajectory frames must preserve finite coordinates and atom mapping")
        return xyz
    frame = yield []
    reference = coordinates(frame)
    radii = np.array([covalent_radii[atomic_numbers[symbol]] for symbol in symbols])
    contacts = set()
    for contact in initial_contacts or []:
        if "molecule_index" in contact:
            contacts.add((adsorbate[int(contact["molecule_index"])], int(contact["surface_index"])))
        else:
            contacts.add((int(contact["i"]), int(contact["j"])))
    bonds = [(int(b["i"]), int(b["j"])) for b in internal_bonds or []]
    if not bonds:
        distances = _pair_distances(reference, adsorbate, adsorbate, cell, pbc)
        bonds = [(i, j) for ai, i in enumerate(adsorbate) for aj, j in enumerate(adsorbate)
                 if i < j and distances[ai, aj] < bond_on_scale * (radii[i] + radii[j])]
    internal_state = {tuple(sorted(pair)): True for pair in bonds}
    role_by_index = {index: "substrate" for index in substrate}
    role_by_index.update({index: "adsorbate" for index in adsorbate})
    role_indices = substrate + adsorbate
    heavy_atoms = [index for index in role_indices if symbols[index] != "H"]
    hydrogens = [index for index in role_indices if symbols[index] == "H"]
    hydrogen_bond_state = {}
    for hydrogen in hydrogens:
        for heavy in heavy_atoms:
            pair = tuple(sorted((hydrogen, heavy)))
            distance = float(_pair_distances(reference, [hydrogen], [heavy], cell, pbc)[0, 0])
            hydrogen_bond_state[pair] = distance < bond_on_scale * (radii[hydrogen] + radii[heavy])
    previous = {}
    pending = {}
    events = []
    baseline_minimum = None

    def observe(event, key, value, frame_index, details):
        token = (event, key)
        if token not in previous:
            previous[token] = value
            return
        if value == previous[token]:
            pending.pop(token, None)
            return
        proposed, count, start = pending.get(token, (None, 0, frame_index))
        if value != proposed:
            proposed, count, start = value, 0, frame_index
        count += 1
        pending[token] = (proposed, count, start)
        if count >= persistence:
            old = previous[token]
            pending.pop(token, None)
            if event == "hydrogen_transfer" and value is None:
                # An unbound H is dissociation evidence, not transfer to a
                # different owner. Retain its last confirmed owner so a later
                # persistent attachment can still identify an actual switch.
                return
            previous[token] = value
            if event == "hydrogen_transfer" and old is None:
                return
            # A distance excursion recovering its initial state is retained
            # only when its event has a meaningful reverse description.
            if event in {"internal_dissociation", "desorption_trend", "surface_reconstruction"} and not value:
                return
            events.append({"event": event, "key": key, "start_frame": start,
                           "confirmed_frame": frame_index, "consecutive_frames": count,
                           "before": old, "after": value, "provisional": True,
                           "evidence": "geometric hysteresis; requires chemical/energetic assessment",
                           **details,
                           **({"old_owner": None if old is None else {
                               "atom_index": int(old), "role": role_by_index[int(old)]},
                              "new_owner": None if value is None else {
                               "atom_index": int(value), "role": role_by_index[int(value)]},
                              "duration_frames": count}
                              if event == "hydrogen_transfer" else {})})

    fi = 0
    while True:
        xyz = coordinates(frame)
        event_start = len(events)
        distances = _pair_distances(xyz, adsorbate, substrate, cell, pbc)
        for ai, i in enumerate(adsorbate):
            for sj, j in enumerate(substrate):
                d, radius = distances[ai, sj], radii[i] + radii[j]
                if d < bond_on_scale * radius:
                    contacts.add((i, j))
                elif d > bond_off_scale * radius:
                    contacts.discard((i, j))
        current_contacts = tuple(sorted(contacts))
        observe("contact_mode_change", "interface", current_contacts, fi, {})
        observe("denticity_change", "interface", len({i for i, _ in contacts}), fi, {})
        for pair, state in list(internal_state.items()):
            i, j = pair
            d = float(_pair_distances(xyz, [i], [j], cell, pbc)[0, 0])
            radius = radii[i] + radii[j]
            if d < bond_on_scale * radius:
                state = True
            elif d > bond_off_scale * radius:
                state = False
            internal_state[pair] = state
            observe("internal_dissociation", f"{i}-{j}", not state, fi,
                    {"atoms": [i, j], "distance_angstrom": d})
        # Follow covalent ownership for every H on either side against every
        # heavy atom on either side. Hysteresis suppresses threshold chatter.
        for hydrogen in hydrogens:
            owners = []
            for heavy in heavy_atoms:
                pair = tuple(sorted((hydrogen, heavy)))
                distance = float(_pair_distances(xyz, [hydrogen], [heavy], cell, pbc)[0, 0])
                state = hydrogen_bond_state[pair]
                radius = radii[hydrogen] + radii[heavy]
                if distance < bond_on_scale * radius:
                    state = True
                elif distance > bond_off_scale * radius:
                    state = False
                hydrogen_bond_state[pair] = state
                if state:
                    owners.append((distance, heavy))
            owner = min(owners)[1] if owners else None
            observe("hydrogen_transfer", str(hydrogen), owner, fi,
                    {"hydrogen_index": hydrogen, "hydrogen_role": role_by_index[hydrogen]})
        if distances.size:
            minimum = float(distances.min())
            if baseline_minimum is None:
                baseline_minimum = minimum
            detached = not contacts and minimum > desorption_distance and minimum > baseline_minimum + 0.5
            observe("desorption_trend", "adsorbate", bool(detached), fi,
                    {"minimum_surface_distance_angstrom": minimum})
        if substrate:
            displacements = xyz[substrate] - reference[substrate]
            if cell is not None:
                _, displacements = find_mic(displacements, cell, pbc=pbc)
            else:
                displacements = np.linalg.norm(displacements, axis=1)
            maximum = float(np.max(displacements))
            observe("surface_reconstruction", "substrate", maximum > reconstruction_displacement,
                    fi, {"max_substrate_displacement_angstrom": maximum})
        frame = yield events[event_start:]
        fi += 1


def constraint_summary(slab, adsorbate_count):
    flags = slab.site_properties.get("selective_dynamics")
    allowed = np.array([[True]*3 if flags is None or f is None else f for f in (flags or [None]*len(slab))], dtype=bool)
    return {"substrate_atoms": len(slab), "adsorbate_atoms": adsorbate_count,
            "fully_fixed_substrate_atoms": int(np.sum(~allowed.any(axis=1))),
            "partially_fixed_substrate_atoms": int(np.sum(allowed.any(axis=1) & ~allowed.all(axis=1))),
            "movable_substrate_atoms": int(np.sum(allowed.any(axis=1))),
            "free_fractional_substrate_components": int(allowed.sum()),
            "selective_dynamics_present": flags is not None, "cell_fixed": True,
            "missing_flags_mean": "all_substrate_atoms_free;no_automatic_layer_fixing"}


def constraint_text(slab, adsorbate_count):
    summary = constraint_summary(slab, adsorbate_count)
    return (f"预优化约束：基底 {len(slab)}，吸附物 {adsorbate_count}；完全固定基底 {summary['fully_fixed_substrate_atoms']}，"
            f"部分约束 {summary['partially_fixed_substrate_atoms']}，可移动基底 {summary['movable_substrate_atoms']}；晶胞固定。" +
            (" 输入没有固定标记，全部基底原子可移动。" if not summary["selective_dynamics_present"] else ""))


def pre_relax(
    slab, adsorbate_coords, symbols, calculator, *, model_info,
    optimizer="FIRE", max_steps=50, fmax=0.1, maxstep=0.1,
    internal_bonds=None, initial_contacts=None, event_persistence=2, cancel_event=None,
    progress=None, identity_guard=False,
):
    """Run a bounded ASE rigid-cell pre-relaxation and preserve atom mapping.

    Slab Selective dynamics flags are fractional lattice-direction freedoms,
    imposed with ASE FixScaled. Missing flags leave substrate atoms free;
    this choice is recorded. No constraints are silently invented. Calculator
    exceptions produce an explicit failed record with the available trajectory.
    Final states remain provisional and are never labelled proven basins.
    """
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if not math.isfinite(fmax) or fmax <= 0 or not math.isfinite(maxstep) or maxstep <= 0:
        raise ValueError("fmax and maxstep must be finite and positive")
    if optimizer not in {"FIRE", "BFGS"}:
        raise ValueError("optimizer must be FIRE or BFGS")
    if not isinstance(identity_guard, bool):
        raise ValueError("identity_guard must be a boolean")
    model = _model_info(model_info)
    atoms = _system(slab, adsorbate_coords, symbols, calculator)
    constraints = []
    flags = slab.site_properties.get("selective_dynamics")
    if flags is not None:
        for index, allowed in enumerate(flags):
            mask = np.asarray([True, True, True] if allowed is None else allowed, dtype=bool)
            if mask.shape != (3,):
                raise ValueError("Selective dynamics flags must have three components per atom")
            if not mask.all():
                constraints.append(FixScaled(index, mask=~mask))
    atoms.set_constraint(constraints)
    dynamics = (FIRE if optimizer == "FIRE" else BFGS)(atoms, logfile=None, maxstep=maxstep)
    trajectory = []
    anchor_ids = sorted({len(slab)+int(edge["molecule_index"]) for edge in initial_contacts or []})
    contact_ids = sorted({int(edge["surface_index"]) for edge in initial_contacts or []})
    allowed = np.array([[True]*3 if flags is None or f is None else f for f in (flags or [None]*len(slab))], dtype=bool)
    force_regions = {"adsorbate": list(range(len(slab), len(atoms))), "anchors": anchor_ids,
                     "surface_contacts": contact_ids, "movable_substrate": np.flatnonzero(allowed.any(axis=1)).tolist(),
                     "fixed_substrate": np.flatnonzero(~allowed.any(axis=1)).tolist()}
    force_steps = {0, 1, max_steps//2}
    mapped_bonds = None if internal_bonds is None else [
        {**bond, "i": len(slab) + int(bond["i"]), "j": len(slab) + int(bond["j"])}
        for bond in internal_bonds
    ]
    substrate = list(range(len(slab)))
    adsorbate = list(range(len(slab), len(atoms)))
    monitor = _trajectory_event_updates(
        atoms.get_chemical_symbols(), substrate, adsorbate, internal_bonds=mapped_bonds,
        initial_contacts=initial_contacts, cell=atoms.cell.array, pbc=atoms.pbc, persistence=event_persistence)
    next(monitor)
    events, guard_events = [], []

    class IdentityGuardStop(Exception):
        pass

    def snapshot():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("预弛豫已取消，保留已有轨迹。")
        step = int(dynamics.get_number_of_steps())
        if trajectory and trajectory[-1]["step"] == step:
            return
        energy, force = _energy_and_force(atoms)
        raw = atoms.get_forces(apply_constraint=False)
        if not np.isfinite(raw).all():
            raise ValueError("模型返回非有限原始原子力。")
        projected = atoms.get_forces()
        if trajectory and trajectory[-1]["step"] not in force_steps:
            for key in ("forces_eV_per_angstrom", "constrained_forces_eV_per_angstrom"):
                trajectory[-1].pop(key, None)
        trajectory.append({"step": step, "positions": atoms.positions.tolist(),
                           "energy_eV": energy, "max_force_eV_per_angstrom": force,
                           "forces_eV_per_angstrom": raw.tolist(),
                           "constrained_forces_eV_per_angstrom": projected.tolist(),
                           "force_regions": {name: {"atom_count": len(ids),
                               "raw_max_eV_per_angstrom": float(np.linalg.norm(raw[ids], axis=1).max()) if ids else None}
                               for name, ids in force_regions.items()}})
        if progress is not None:
            progress(step, max_steps, energy, force)
        updates = monitor.send(trajectory[-1])
        events.extend(updates)
        if identity_guard and internal_bonds is not None:
            guard_events.extend(event for event in updates if event["event"] in {"internal_dissociation", "hydrogen_transfer"})
            if guard_events:
                raise IdentityGuardStop

    error = None
    converged = False
    cancelled = False
    try:
        snapshot()
        dynamics.attach(snapshot, interval=1)
        converged = bool(dynamics.run(fmax=fmax, steps=max_steps))
    except InterruptedError:
        cancelled = True
    except IdentityGuardStop:
        pass
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
    return {
        "method": optimizer, "status": "cancelled" if cancelled else "failed" if error else "identity_guard_stopped" if guard_events else "converged" if converged else "step_limit",
        "error": error, "numerical_converged": converged, "max_steps": max_steps,
        "steps": int(dynamics.get_number_of_steps()), "fmax_target_eV_per_angstrom": float(fmax),
        "final_max_force_eV_per_angstrom": trajectory[-1]["max_force_eV_per_angstrom"] if trajectory else None,
        "positions": atoms.positions.tolist(), "symbols": atoms.get_chemical_symbols(),
        "slab_coords": atoms.positions[:len(slab)].tolist(),
        "adsorbate_coords": atoms.positions[len(slab):].tolist(),
        "atom_mapping": list(range(len(atoms))), "substrate_indices": substrate,
        "adsorbate_indices": adsorbate, "selective_dynamics_applied": flags is not None,
        "trajectory": trajectory, "events": events, "model": model,
        "identity_guard": {"version": "persistent-identity-guard-1", "requested": identity_guard,
            "available": internal_bonds is not None, "stopped": bool(guard_events), "events": guard_events,
            "persistence_frames": event_persistence, "bond_on_scale": 1.15, "bond_off_scale": 1.40,
            "basis": "provisional_geometric_events;no_bond_constraints;original_candidate_retained"},
        "constraints": constraint_summary(slab, len(symbols)), "force_region_indices": force_regions,
        "force_recording": "raw_and_constraint_projected_vectors_at_initial_first_mid_final;scalar_regions_all_frames;zero_based_atom_mapping",
        "candidate_state": "provisional_pre_relaxed_structure",
        "scientific_result_qualified": False,
        "scientific_status": "numerical convergence does not establish an adsorption basin or model validity",
        "adsorption_energy_calculated": False, "poses_pruned": False,
    }


def stratified_representatives(candidates, budget, *, seed=61453, bypass_fraction=0.1,
                               model_info=None, score_key="energy_eV"):
    """Return a deterministic selection plan without modifying candidates.

    Allocate at least one direct representative per stratum when budget allows,
    reserve random bypass candidates, and prefer uncertain cases within a
    stratum. Energy orders candidates only with declared qualified evidence;
    otherwise seeded order supplies representatives. Uncovered strata remain
    explicit when the caller's budget is too small.
    """
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not 0 <= bypass_fraction <= 1:
        raise ValueError("bypass_fraction must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for index, candidate in enumerate(candidates):
        stratum = candidate.get("stratum", (candidate.get("environment"), candidate.get("binding_mode"), candidate.get("conformer_id")))
        key = json.dumps(stratum, sort_keys=True, default=str)
        groups[key].append(index)
    ordered = sorted(groups, key=lambda key: (len(groups[key]), key))
    qualified = bool(model_info and model_info.get("qualified") and model_info.get("validation_evidence"))
    ranks = {int(index): rank for rank, index in enumerate(rng.permutation(len(candidates)))}

    def priority(index):
        candidate = candidates[index]
        energy = candidate.get(score_key)
        finite = isinstance(energy, (int, float)) and math.isfinite(energy)
        return (not bool(candidate.get("uncertain", False)),
                float(energy) if qualified and finite else float("inf"), ranks[index])

    selected = []
    reasons = {}
    limit = min(budget, len(candidates))
    for key in ordered:
        if len(selected) == limit:
            break
        index = min(groups[key], key=priority)
        selected.append(index)
        reasons[index] = "stratum_uncertain" if candidates[index].get("uncertain") else "stratum_representative"
    bypass_count = min(math.ceil(limit * bypass_fraction), limit - len(selected))
    remaining = [index for index in rng.permutation(len(candidates)) if index not in reasons]
    for index in remaining[:bypass_count]:
        selected.append(int(index))
        reasons[int(index)] = "model_bypass"
    remaining = sorted((i for i in range(len(candidates)) if i not in reasons), key=priority)
    for index in remaining[:limit - len(selected)]:
        selected.append(index)
        reasons[index] = "uncertain" if candidates[index].get("uncertain") else "ranked_or_seeded"
    covered = {key for key, indices in groups.items() if any(index in reasons for index in indices)}
    return {"selected_indices": selected, "selection_reasons": reasons,
            "candidate_count": len(candidates), "requested_budget": budget,
            "stratum_count": len(groups), "covered_strata": len(covered),
            "uncovered_strata": [key for key in ordered if key not in covered],
            "energy_ranking_used": qualified, "input_candidates_modified": False,
            "scientific_result_qualified": False}


def compare_model_rankings(evaluations, *, tie_tolerance_eV=1e-4):
    """Compare same-geometry candidates using within-model relative ranks.

    Input is a list of model tables with candidate_id / energy_eV / status.
    Common evaluated ids only; missing/failed cases remain explicit. Model
    offsets never mix, and rank disagreement is not calibrated uncertainty.
    """
    if tie_tolerance_eV < 0 or not math.isfinite(tie_tolerance_eV):
        raise ValueError("rank tie tolerance must be finite and nonnegative")
    tables = []
    for rows in evaluations:
        table = {}
        for row in rows:
            energy = row.get("energy_eV")
            if row.get("status", "evaluated") != "evaluated" or energy is None or not math.isfinite(energy):
                continue
            identifier = row["candidate_id"]
            if identifier in table:
                raise ValueError("duplicate candidate id in model ranking table")
            table[identifier] = float(energy)
        tables.append(table)
    common = sorted(set.intersection(*(set(table) for table in tables))) if tables else []
    union = set.union(*(set(table) for table in tables)) if tables else set()
    ranks, relative = [], []
    for table in tables:
        values = np.array([table[i] for i in common])
        if not len(values):
            continue
        relative.append(values - values.min())
        order = np.argsort(values, kind="stable")
        labels = np.zeros(len(values), dtype=int)
        group, first = 0, values[order[0]]
        for i in order:
            if values[i] - first > tie_tolerance_eV:
                group += 1
                first = values[i]
            labels[i] = group
        ranks.append((rankdata(labels, method="average") - 1) / max(1, len(values) - 1))
    rows = [{"candidate_id": identifier, "relative_energies_eV": [float(value[i]) for value in relative],
             "normalized_ranks": [float(value[i]) for value in ranks],
             "consensus_rank": float(np.mean([value[i] for value in ranks])),
             "rank_span": float(np.ptp([value[i] for value in ranks]))}
            for i, identifier in enumerate(common)]
    return {"candidates": rows, "incomplete_candidate_ids": sorted(union - set(common)),
            "model_count": len(tables), "status": "complete" if common and union == set(common) else "partial",
            "comparison": "same_geometry_and_composition; within_model_relative_ranks_only",
            "calibrated_uncertainty": False, "tie_tolerance_eV": tie_tolerance_eV}
