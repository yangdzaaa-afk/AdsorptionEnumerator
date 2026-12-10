"""Versioned admission of ML endpoints; geometric contacts are not bond claims."""

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import find_mic, get_distances

from .geometry import surface_frame


VERSION = "intact-interface-admission-1.3"


def classify_endpoint(review, *, numerical_converged=None, geometry_reason=None, events=()):
    """Separate potentially reactive geometries from nonphysical outputs.

    This describes observed geometry and history, never reaction products or
    DFT stability. Numerical convergence is an independent axis.
    """
    findings = set(review.get("findings", ()))
    evidence = review.get("identity_evidence", {})
    event_names = {event["event"] for event in events}
    lost = [bond for bond in evidence.get("bond_lengths", ()) if bond["expected"] and not bond["present"]]
    heavy_loss = any("H" not in bond["elements"] for bond in lost)
    h_transfer = any(owner.get("expected_owners") and owner.get("nearest_heavy_radius_ratio") is not None
                     and owner["nearest_heavy_radius_ratio"] <= 1.25
                     and owner.get("nearest_heavy_system_index") not in owner.get("expected_owner_system_indices", ())
                     and any(owner["hydrogen_index"] in bond["atoms"] for bond in lost)
                     for owner in evidence.get("hydrogen_ownership", ()))
    nonphysical = bool(geometry_reason or findings & {
        "invalid_endpoint_coordinates", "extreme_interface_overlap", "internal_atom_overlap", "periodic_copy_contact"})
    reactive = bool(h_transfer or heavy_loss or "molecular_connectivity_changed" in findings or
                    event_names & {"internal_dissociation", "hydrogen_transfer"})
    if nonphysical:
        category = "nonphysical_endpoint"
    elif h_transfer:
        category = "hydrogen_transfer_endpoint"
    elif heavy_loss:
        category = "dissociated_endpoint"
    elif "molecular_connectivity_changed" in findings:
        category = "connectivity_changed_endpoint"
    elif event_names & {"internal_dissociation", "hydrogen_transfer"}:
        category = "reactive_history_endpoint"
    elif "required_surface_contact_missing" in findings and "desorption_trend" in event_names:
        category = "desorption_endpoint"
    elif "molecular_identity_unverified" in findings:
        category = "identity_unknown_endpoint"
    elif numerical_converged is False:
        category = "unconverged_endpoint"
    elif event_names & {"contact_mode_change", "denticity_change"}:
        category = "contact_migrated_endpoint"
    elif review.get("passed"):
        category = "intact_endpoint"
    else:
        category = "review_endpoint"
    return {"version": "endpoint-outcomes-1", "category": category,
            "reactive": bool(reactive and not nonphysical), "nonphysical": nonphysical,
            "numerical_converged": numerical_converged, "DFT_validated": False,
            "target_identity": review.get("identity", "unverified"),
            "findings": sorted(findings), "trajectory_event_types": sorted(event_names),
            "basis": "geometric_observations_and_history;not_product_identity_or_stability"}


def force_evidence(structure, forces, adsorbate_indices):
    """Separate raw reactions from force components in movable lattice directions."""
    raw = np.asarray(forces, dtype=float)
    if raw.shape != (len(structure), 3) or not np.isfinite(raw).all():
        raise ValueError("模型返回无效原子力。")
    flags = structure.site_properties.get("selective_dynamics")
    active = np.array([[True]*3 if flags is None or row is None else row for row in (flags or [None]*len(structure))], dtype=bool)
    projected = np.zeros_like(raw)
    for i, mask in enumerate(active):
        if mask.any():
            basis, _ = np.linalg.qr(structure.lattice.matrix[mask].T)
            projected[i] = basis @ (basis.T @ raw[i])
    ads = list(adsorbate_indices)
    return {"raw_all_atom_max_eV_per_angstrom": float(np.linalg.norm(raw, axis=1).max(initial=0)),
            "raw_adsorbate_max_eV_per_angstrom": float(np.linalg.norm(raw[ads], axis=1).max()) if ads else None,
            "active_max_eV_per_angstrom": float(np.linalg.norm(projected, axis=1).max()) if active.any() else None,
            "constraint_basis": "movable_direct_lattice_vector_subspace",
            "selective_dynamics_present": flags is not None, "calibrated_uncertainty": False}


def qualify_endpoint(relaxed, review, geometry_reason=None):
    geometry = geometry_reason is None and not set(review.get("findings", ())) & {
        "invalid_endpoint_coordinates", "extreme_interface_overlap", "internal_atom_overlap", "periodic_copy_contact"}
    converged = bool(relaxed.get("numerical_converged") and relaxed.get("status") == "converged")
    frames = relaxed.get("trajectory") or []
    energy = frames[-1].get("energy_eV") if frames else None
    reviewed = bool(geometry and converged and review.get("passed") and energy is not None and np.isfinite(energy))
    return {"version": "endpoint-evidence-levels-2", "geometry_valid": bool(geometry),
            "ML_converged": converged, "ML_reviewed": reviewed, "DFT_validated": False,
            "molecular_identity": review.get("identity", "unverified"),
            "identity_guard_stopped": bool(relaxed.get("identity_guard", {}).get("stopped")),
            "recommendable_endpoint": reviewed,
            "level": "ML_reviewed" if reviewed else "ML_converged" if converged else "geometry_valid" if geometry else "geometry_rejected"}


def internal_geometry_change(initial, final, bonds, *, cell=None, pbc=(True, True, False)):
    """Atom-mapped geometric changes; no strain energy or universal cutoff."""
    if bonds is None:
        return {"status": "graph_unknown", "strain_energy_calculated": False}
    initial, final = np.asarray(initial, dtype=float), np.asarray(final, dtype=float)
    def vector(points, i, j):
        delta = points[i]-points[j]
        return find_mic(delta, cell, pbc=pbc)[0] if cell is not None else delta
    neighbors = [set() for _ in initial]
    stretches, angles, torsions = [], [], []
    for bond in bonds:
        i, j = int(bond["i"]), int(bond["j"])
        neighbors[i].add(j)
        neighbors[j].add(i)
        old = np.linalg.norm(vector(initial, i, j))
        new = np.linalg.norm(vector(final, i, j))
        stretches.append(abs(new-old)/max(old, 1e-12))
    from itertools import combinations
    def angle(points, i, j, k):
        first, second = vector(points, i, j), vector(points, k, j)
        return float(np.rad2deg(np.arccos(np.clip(np.dot(first, second)/max(np.linalg.norm(first)*np.linalg.norm(second), 1e-12), -1., 1.))))
    for j, adjacent in enumerate(neighbors):
        for i, k in combinations(sorted(adjacent), 2):
            angles.append(abs(angle(final, i, j, k)-angle(initial, i, j, k)))
    def dihedral(points, i, j, k, last):
        axis = vector(points, k, j)
        axis /= max(np.linalg.norm(axis), 1e-12)
        first, second = vector(points, i, j), vector(points, last, k)
        first = first-np.dot(first, axis)*axis
        second = second-np.dot(second, axis)*axis
        if min(np.linalg.norm(first), np.linalg.norm(second)) < 1e-8:
            return None
        return float(np.rad2deg(np.arctan2(np.dot(np.cross(axis, first), second), np.dot(first, second))))
    for j, adjacent in enumerate(neighbors):
        for k in sorted(adjacent):
            if j >= k:
                continue
            for i in sorted(adjacent-{k}):
                for last in sorted(neighbors[k]-{j, i}):
                    old, new = dihedral(initial, i, j, k, last), dihedral(final, i, j, k, last)
                    if old is not None and new is not None:
                        torsions.append(abs((new-old+180.) % 360.-180.))
    return {"status": "measured", "max_relative_bond_length_change": max(stretches, default=0.),
            "max_bond_angle_change_degrees": max(angles, default=0.),
            "max_torsion_change_degrees": max(torsions, default=0.), "defined_torsion_count": len(torsions),
            "bond_count": len(stretches), "angle_count": len(angles), "strain_energy_calculated": False}


def review_endpoint(slab, initial_coords, symbols, positions, bonds, policy, *, events=()):
    n = len(slab)
    points = np.asarray(positions, dtype=float)
    findings = []
    if points.shape != (n + len(symbols), 3) or not np.isfinite(points).all():
        return {"version": VERSION, "passed": False, "findings": ["invalid_endpoint_coordinates"]}
    cell = slab.lattice.matrix
    from .geometry import boundary_conditions
    pbc = boundary_conditions(slab)["geometry_search_pbc"]
    radii = covalent_radii[[atomic_numbers[s] for s in symbols]]
    metal_radii = covalent_radii[[atomic_numbers[str(s.specie)] for s in slab]]
    ads = points[n:]
    _, distances = get_distances(ads, points[:n], cell=cell, pbc=pbc)
    ratios = distances / (radii[:, None] + metal_radii[None, :])
    if np.min(ratios) < .55:
        findings.append("extreme_interface_overlap")
    allowed = policy["anchor_elements"]
    eligible = [i for i, symbol in enumerate(symbols) if
                (symbol in allowed if policy["contact_mode"] == "anchors" else symbol != "H")]
    if not eligible and not any(symbol != "H" for symbol in symbols) and policy["contact_mode"] != "anchors":
        eligible = list(range(len(symbols)))
    contact = None
    if eligible:
        i, j = np.unravel_index(np.argmin(ratios[eligible]), (len(eligible), n))
        i = eligible[i]
        contact = {"molecule_index": i, "surface_index": int(j),
                   "distance_angstrom": float(distances[i, j]), "radius_ratio": float(ratios[i, j])}
    if policy["contact_mode"] != "geometry_only" and (
            contact is None or contact["radius_ratio"] > policy["contact_radius_ratio"]):
        findings.append("required_surface_contact_missing")
    # Check the final frame directly as well as persistent trajectory events.
    # A last-step H transfer must not escape a persistence-based detector.
    identity_evidence = {"status": "graph_unknown", "bond_lengths": [], "lost_bonds": [], "added_bonds": [],
                         "hydrogen_ownership": [], "index_convention": "zero_based;bond_indices_adsorbate_local;system_indices_substrate_then_adsorbate",
                         "bond_radius_scale": 1.25, "basis": "periodic_geometric_connectivity;not_DFT_stability"}
    if bonds is None and len(symbols) > 1:
        findings.append("molecular_identity_unverified")
    elif bonds is not None:
        expected = {tuple(sorted((int(b["i"]), int(b["j"])))) for b in bonds}
        _, pairs = get_distances(ads, cell=cell, pbc=pbc)
        actual = {(i, j) for i in range(len(ads)) for j in range(i + 1, len(ads))
                  if pairs[i, j] <= 1.25 * (radii[i] + radii[j])}
        _, initial_pairs = get_distances(np.asarray(initial_coords), cell=cell, pbc=pbc)
        identity_evidence.update(status="measured", lost_bonds=[list(pair) for pair in sorted(expected-actual)],
                                 added_bonds=[list(pair) for pair in sorted(actual-expected)])
        identity_evidence["bond_lengths"] = [
            {"atoms": [i, j], "elements": [symbols[i], symbols[j]], "expected": (i, j) in expected,
             "present": (i, j) in actual, "initial_angstrom": float(initial_pairs[i, j]),
             "final_angstrom": float(pairs[i, j]), "radius_ratio": float(pairs[i, j]/(radii[i]+radii[j]))}
            for i, j in sorted(expected | actual)]
        all_symbols = [str(site.specie) for site in slab] + list(symbols)
        heavy = [i for i, symbol in enumerate(all_symbols) if symbol != "H"]
        for h, symbol in enumerate(symbols):
            if symbol != "H":
                continue
            owners = sorted(j if i == h else i for i, j in expected if h in (i, j) and symbols[j if i == h else i] != "H")
            _, h_distances = get_distances(ads[h:h+1], points[heavy], cell=cell, pbc=pbc) if heavy else (None, None)
            nearest = int(np.argmin(h_distances)) if heavy else None
            owner = heavy[nearest] if nearest is not None else None
            identity_evidence["hydrogen_ownership"].append({"hydrogen_index": h, "expected_owners": owners,
                "expected_owner_system_indices": [n+j for j in owners],
                "nearest_heavy_system_index": owner, "nearest_heavy_role": None if owner is None else "substrate" if owner < n else "adsorbate",
                "nearest_heavy_distance_angstrom": float(h_distances[0, nearest]) if nearest is not None else None,
                "nearest_heavy_radius_ratio": float(h_distances[0, nearest] / (radii[h]+covalent_radii[atomic_numbers[all_symbols[owner]]])) if owner is not None else None,
                "expected_owner_distances_angstrom": [float(pairs[h, j]) for j in owners]})
        if actual != expected:
            findings.append("molecular_connectivity_changed")
        if any(pairs[i, j] < .55 * (radii[i] + radii[j]) for i in range(len(ads)) for j in range(i + 1, len(ads))):
            findings.append("internal_atom_overlap")
        # The unwrapped molecule must not touch a different periodic copy.
        direct = np.linalg.norm(ads[:, None] - ads[None, :], axis=2)
        if np.any((pairs + .1 < direct) & (pairs < .75 * (radii[:, None] + radii[None, :]))):
            findings.append("periodic_copy_contact")
    initial = np.asarray(slab.cart_coords)
    delta, motion = find_mic(points[:n] - initial, cell, pbc=pbc)
    flags = slab.site_properties.get("selective_dynamics")
    if flags is not None:
        fractional_motion = delta @ np.linalg.inv(cell)
        fixed_components = np.array([[False] * 3 if f is None else np.logical_not(f) for f in flags])
        # FixScaled freezes fractional components; allow motion in other directions.
        fixed_error = np.linalg.norm((fractional_motion * fixed_components) @ cell, axis=1)
        if fixed_error.max(initial=0) > policy["fixed_tolerance_angstrom"]:
            findings.append("fixed_layer_moved")
    if motion.max(initial=0) > policy["surface_motion_angstrom"]:
        findings.append("large_surface_reconstruction")
    normal, _ = surface_frame(slab)
    mid = float((np.min(initial @ normal) + np.max(initial @ normal)) / 2)
    old_side = float(np.mean(np.asarray(initial_coords) @ normal) - mid)
    new_side = float(np.mean(ads @ normal) - mid)
    if any(pbc) and old_side * new_side < 0 and min(abs(old_side), abs(new_side)) > .5:
        findings.append("adsorption_side_changed")
    identity_events = {e["event"] for e in events} & {
        "internal_dissociation", "hydrogen_transfer", "desorption_trend"}
    findings.extend(sorted(identity_events))
    return {"version": VERSION, "passed": not findings, "policy": dict(policy),
            "internal_geometry_change": internal_geometry_change(initial_coords, ads, bonds, cell=cell, pbc=pbc),
            "identity_evidence": identity_evidence,
            "findings": sorted(set(findings)), "closest_eligible_contact": contact,
            "substrate_max_displacement_angstrom": float(motion.max(initial=0)),
            "identity": "preserved" if not set(findings) & {
                "molecular_connectivity_changed", "molecular_identity_unverified", "internal_dissociation", "hydrogen_transfer"}
                else "changed_or_unverified",
            "basis": "final_geometry_and_trajectory;radius_contacts_not_chemical_bond_proof"}
