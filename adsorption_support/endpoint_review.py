"""Versioned admission of ML endpoints; geometric contacts are not bond claims."""

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import find_mic, get_distances

from .geometry import surface_frame


VERSION = "intact-interface-admission-1.1"


def qualify_endpoint(relaxed, review, geometry_reason=None):
    geometry = geometry_reason is None and not set(review.get("findings", ())) & {
        "invalid_endpoint_coordinates", "extreme_interface_overlap", "internal_atom_overlap", "periodic_copy_contact"}
    converged = bool(relaxed.get("numerical_converged") and relaxed.get("status") == "converged")
    frames = relaxed.get("trajectory") or []
    energy = frames[-1].get("energy_eV") if frames else None
    reviewed = bool(geometry and converged and review.get("passed") and energy is not None and np.isfinite(energy))
    return {"version": "endpoint-evidence-levels-1", "geometry_valid": bool(geometry),
            "ML_converged": converged, "ML_reviewed": reviewed, "DFT_validated": False,
            "recommendable_endpoint": reviewed,
            "level": "ML_reviewed" if reviewed else "ML_converged" if converged else "geometry_valid" if geometry else "geometry_rejected"}


def internal_geometry_change(initial, final, bonds):
    """Atom-mapped geometric changes; no strain energy or universal cutoff."""
    if bonds is None:
        return {"status": "graph_unknown", "strain_energy_calculated": False}
    initial, final = np.asarray(initial, dtype=float), np.asarray(final, dtype=float)
    neighbors = [set() for _ in initial]
    stretches, angles, torsions = [], [], []
    for bond in bonds:
        i, j = int(bond["i"]), int(bond["j"])
        neighbors[i].add(j)
        neighbors[j].add(i)
        old = np.linalg.norm(initial[i]-initial[j])
        new = np.linalg.norm(final[i]-final[j])
        stretches.append(abs(new-old)/max(old, 1e-12))
    from itertools import combinations
    def angle(points, i, j, k):
        first, second = points[i]-points[j], points[k]-points[j]
        return float(np.rad2deg(np.arccos(np.clip(np.dot(first, second)/max(np.linalg.norm(first)*np.linalg.norm(second), 1e-12), -1., 1.))))
    for j, adjacent in enumerate(neighbors):
        for i, k in combinations(sorted(adjacent), 2):
            angles.append(abs(angle(final, i, j, k)-angle(initial, i, j, k)))
    def dihedral(points, i, j, k, last):
        axis = points[k]-points[j]
        axis /= max(np.linalg.norm(axis), 1e-12)
        first, second = points[i]-points[j], points[last]-points[k]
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
    radii = covalent_radii[[atomic_numbers[s] for s in symbols]]
    metal_radii = covalent_radii[[atomic_numbers[str(s.specie)] for s in slab]]
    ads = points[n:]
    _, distances = get_distances(ads, points[:n], cell=cell, pbc=[True, True, False])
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
    if bonds is None and len(symbols) > 1:
        findings.append("molecular_identity_unverified")
    elif bonds is not None:
        expected = {tuple(sorted((int(b["i"]), int(b["j"])))) for b in bonds}
        _, pairs = get_distances(ads, cell=cell, pbc=[True, True, False])
        actual = {(i, j) for i in range(len(ads)) for j in range(i + 1, len(ads))
                  if pairs[i, j] <= 1.25 * (radii[i] + radii[j])}
        if actual != expected:
            findings.append("molecular_connectivity_changed")
        if any(pairs[i, j] < .55 * (radii[i] + radii[j]) for i in range(len(ads)) for j in range(i + 1, len(ads))):
            findings.append("internal_atom_overlap")
        # The unwrapped molecule must not touch a different periodic copy.
        direct = np.linalg.norm(ads[:, None] - ads[None, :], axis=2)
        if np.any((pairs + .1 < direct) & (pairs < .75 * (radii[:, None] + radii[None, :]))):
            findings.append("periodic_copy_contact")
    initial = np.asarray(slab.cart_coords)
    delta, motion = find_mic(points[:n] - initial, cell, pbc=[True, True, False])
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
    if old_side * new_side < 0 and min(abs(old_side), abs(new_side)) > .5:
        findings.append("adsorption_side_changed")
    identity_events = {e["event"] for e in events} & {
        "internal_dissociation", "hydrogen_transfer", "desorption_trend"}
    findings.extend(sorted(identity_events))
    return {"version": VERSION, "passed": not findings, "policy": dict(policy),
            "internal_geometry_change": internal_geometry_change(initial_coords, ads, bonds),
            "findings": sorted(set(findings)), "closest_eligible_contact": contact,
            "substrate_max_displacement_angstrom": float(motion.max(initial=0)),
            "identity": "preserved" if not set(findings) & {
                "molecular_connectivity_changed", "molecular_identity_unverified", "internal_dissociation", "hydrogen_transfer"}
                else "changed_or_unverified",
            "basis": "final_geometry_and_trajectory;radius_contacts_not_chemical_bond_proof"}
