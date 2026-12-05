"""Bounded contact fitting in rigid-body and molecular torsion coordinates."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from rdkit import Chem
from .runtime_budget import count_fit_work


def anchor_span_bound(coords, graph, first, second):
    """Bond-path upper bound; flexible reach cannot use only current chord."""
    points = np.asarray(coords)
    chord = float(np.linalg.norm(points[first] - points[second]))
    if graph is None:
        return chord
    path = Chem.GetShortestPath(graph, int(first), int(second))
    if not path:
        return chord
    return max(chord, sum(float(np.linalg.norm(points[i] - points[j])) for i, j in zip(path, path[1:])))


def rotatable_groups(graph):
    """Non-ring, non-conjugated internal heavy-atom single bonds only."""
    if graph is None:
        return []
    groups = []
    for bond in graph.GetBonds():
        if bond.GetBondTypeAsDouble() != 1 or bond.IsInRing() or bond.GetIsConjugated():
            continue
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        atoms = (graph.GetAtomWithIdx(first), graph.GetAtomWithIdx(second))
        if any(a.GetSymbol() == "H" or sum(n.GetSymbol() != "H" for n in a.GetNeighbors()) < 2 for a in atoms):
            continue
        seen, queue = {second}, deque([second])
        while queue:
            i = queue.popleft()
            for neighbor in graph.GetAtomWithIdx(i).GetNeighbors():
                j = neighbor.GetIdx()
                if {i, j} == {first, second} or j in seen:
                    continue
                seen.add(j)
                queue.append(j)
        if first not in seen:
            groups.append((first, second, tuple(sorted(seen))))
    return groups


def terminal_hydrogen_groups(graph):
    """Explicit H branches about one heavy-atom bond; no heavy atom moves."""
    if graph is None:
        return []
    groups = []
    for atom in graph.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        heavy = [a for a in atom.GetNeighbors() if a.GetAtomicNum() > 1]
        hydrogens = tuple(a.GetIdx() for a in atom.GetNeighbors() if a.GetAtomicNum() == 1)
        if len(heavy) == 1 and hydrogens and graph.GetBondBetweenAtoms(atom.GetIdx(), heavy[0].GetIdx()).GetBondTypeAsDouble() == 1:
            groups.append((heavy[0].GetIdx(), atom.GetIdx(), hydrogens))
    return groups


def fit_contact_torsions(coords, graph, contacts, slab, normal, *, max_evaluations=80,
                         cancel_event=None, diagnostics=None):
    """Preserve bond lengths and angles while jointly fitting interface distances.

    This is a geometric local fit, not an internal or adsorption energy.
    Multiple reference conformers and orientations remain separate starts.
    """
    groups = rotatable_groups(graph)
    def count(key):
        if cancel_event is not None and cancel_event.is_set():
            if diagnostics is not None:
                diagnostics["torsion_cancel_checks_triggered"] = diagnostics.get("torsion_cancel_checks_triggered", 0) + 1
            raise InterruptedError("柔性接触拟合已取消。")
        count_fit_work(diagnostics, key)
    count("torsion_attempts")
    original = np.asarray(coords, dtype=float)
    if not groups or len(contacts) < 2:
        return original.copy(), {"status": "not_applicable", "torsions": []}
    targets = np.asarray([slab[int(edge["surface_index"])].coords + np.array(edge["image"]) @ slab.lattice.matrix
                          for edge in contacts])
    indices = np.asarray([int(edge["molecule_index"]) for edge in contacts])
    distances = np.asarray([float(edge["target_distance"]) for edge in contacts])
    pivot = original[indices].mean(axis=0)
    normal = np.asarray(normal) / np.linalg.norm(normal)
    def transform(parameters):
        placed = original.copy()
        for angle, (first, second, moving) in zip(parameters[6:], groups, strict=True):
            axis = placed[second] - placed[first]
            axis /= np.linalg.norm(axis)
            origin = placed[first].copy()
            rotation = Rotation.from_rotvec(angle * axis).as_matrix()
            moving = list(moving)
            placed[moving] = (placed[moving] - origin) @ rotation.T + origin
        return (placed - pivot) @ Rotation.from_rotvec(parameters[3:6]).as_matrix().T + pivot + parameters[:3]
    def residuals(parameters):
        count("torsion_residual_evaluations")
        vectors = transform(parameters)[indices] - targets
        return np.r_[np.linalg.norm(vectors, axis=1) - distances,
                     np.minimum(0, vectors @ normal), .001 * parameters]
    initial = np.zeros(6 + len(groups))
    before = float(np.max(np.abs(residuals(initial)[:len(contacts)])))
    fit = least_squares(residuals, initial, max_nfev=int(max_evaluations),
                        bounds=(np.r_[[-2.] * 3, [-np.pi] * (3 + len(groups))],
                                np.r_[[2.] * 3, [np.pi] * (3 + len(groups))]))
    after = float(np.max(np.abs(residuals(fit.x)[:len(contacts)])))
    use_fit = after < before - 1e-9
    count("torsion_improved" if use_fit else "torsion_reference_retained")
    if not fit.success:
        count("torsion_optimizer_failures")
    return (transform(fit.x) if use_fit else original.copy()), {
        "status": "improved" if use_fit else "reference_retained", "method": "bounded_rigid_and_single_bond_torsions",
        "max_contact_residual_before_A": before, "max_contact_residual_after_A": after if use_fit else before,
        "evaluations": int(fit.nfev), "optimizer_converged": bool(fit.success),
        "input_coords": original.tolist(), "pivot": pivot.tolist(),
        "translation_angstrom": fit.x[:3].tolist() if use_fit else [0., 0., 0.],
        "rigid_rotation_vector_radians": fit.x[3:6].tolist() if use_fit else [0., 0., 0.],
        "transform_order": "listed_torsions_then_rigid_rotation_about_pivot_then_translation",
        "torsions": [{"bond": [first, second], "moving_atoms": list(moving),
                      "change_degrees": float(np.rad2deg(angle)) if use_fit else 0.}
                     for angle, (first, second, moving) in zip(fit.x[6:], groups, strict=True)],
        "internal_energy_calculated": False}


def internal_training_motions(coords, graph, anchors, fraction):
    """Cut acyclic bonds; only move branches without a protected contact atom.

    Stretch and bend use the actual bond length. Torsions use only the
    non-conjugated heavy-atom rotors used by the contact fitter. Rings are
    preserved and no force-field qualification is implied.
    """
    if graph is None or fraction <= 0:
        return
    points = np.asarray(coords, dtype=float)
    protected = set(anchors)
    rotors = {frozenset((i, j)) for i, j, _ in rotatable_groups(graph)}
    for bond in graph.GetBonds():
        if bond.IsInRing():
            continue
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        seen, queue = {second}, deque([second])
        while queue:
            i = queue.popleft()
            for neighbor in graph.GetAtomWithIdx(i).GetNeighbors():
                j = neighbor.GetIdx()
                if {i, j} == {first, second} or j in seen:
                    continue
                seen.add(j)
                queue.append(j)
        if seen & protected:
            other = set(range(len(points))) - seen
            if other & protected:
                continue
            first, second, seen = second, first, other
        moving = sorted(seen)
        vector = points[second] - points[first]
        length = float(np.linalg.norm(vector))
        if length < 1e-8:
            continue
        axis = vector / length
        perpendicular = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        perpendicular /= np.linalg.norm(perpendicular)
        for sign in (1, -1):
            yield {"kind": "bond_stretch", "moving_atoms": moving, "bond": [first, second],
                   "translation_cartesian": (sign * fraction * vector).tolist(),
                   "reference_bond_length_A": length, "fraction": sign * fraction}
            if any(n.GetIdx() != second for n in graph.GetAtomWithIdx(first).GetNeighbors()):
                yield {"kind": "bond_angle", "moving_atoms": moving, "bond": [first, second],
                       "pivot_cartesian": points[first].tolist(),
                       "rotation_vector_radians": (sign * fraction * perpendicular).tolist(),
                       "reference_bond_length_A": length, "fraction": sign * fraction}
            if frozenset((first, second)) in rotors:
                yield {"kind": "torsion", "moving_atoms": moving, "bond": [first, second],
                       "pivot_cartesian": points[first].tolist(),
                       "rotation_vector_radians": (sign * fraction * axis).tolist(),
                       "reference_bond_length_A": length, "fraction": sign * fraction}
