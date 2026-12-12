"""Bounded contact fitting in rigid-body and molecular torsion coordinates."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.optimize import OptimizeResult, least_squares, minimize
from scipy.spatial.transform import Rotation
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Geometry import Point3D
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


def molecular_freedoms(graph):
    """One atom-mapped description for gas conformers and surface proposals."""
    from rdkit.Chem import rdMolDescriptors
    if graph is None:
        return {"version": "molecular-freedoms-1", "status": "unknown_graph",
                "rotatable_groups": [], "terminal_hydrogen_groups": [], "flexible_rings": [],
                "conventional_rotatable_bonds": 0}
    heavy = Chem.RemoveHs(graph)
    rings = [list(ring) for ring in graph.GetRingInfo().AtomRings() if len(ring) >= 5
             and not all(graph.GetAtomWithIdx(i).GetIsAromatic() for i in ring)]
    return {"version": "molecular-freedoms-1", "status": "explicit_graph",
            "conventional_rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(heavy),
            "rotatable_groups": [[a, b, list(group)] for a, b, group in rotatable_groups(graph)],
            "terminal_hydrogen_groups": [[a, b, list(group)] for a, b, group in terminal_hydrogen_groups(graph)],
            "flexible_rings": rings,
            "restricted_conjugated_bonds": [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in graph.GetBonds() if b.GetIsConjugated()],
            "stereochemical_double_bonds": [[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetStereo())]
                                            for b in graph.GetBonds() if b.GetBondTypeAsDouble() == 2],
            "identity_preserved": "specified_stereochemistry_protonation_and_resonance_graph_not_changed",
            "coverage": "finite_local_freedoms;not_exhaustive_surface_induced_conformers"}


def constrained_internal_samples(coords, graph, anchors, count, *, seed, max_evaluations=80,
                                 cancel_event=None, diagnostics=None, molecule=None):
    """Finite ring/torsion proposals with exact fixed contacts and molecular FF diagnostics.

    Only explicit-H, neutral closed-shell graphs with full MMFF/UFF parameters
    qualify. Energies are intramolecular, never adsorption energies or a cutoff.
    Every embedding and energy/gradient evaluation shares the fit-work budget.
    """
    def record(key):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("锚点约束内部构象搜索已取消。")
        count_fit_work(diagnostics, key)

    def unavailable(reason):
        if diagnostics is not None:
            reasons = diagnostics.setdefault("constrained_internal_skipped", {})
            reasons[reason] = reasons.get(reason, 0) + 1

    original = np.asarray(coords, dtype=float)
    anchors = sorted(set(int(i) for i in anchors))
    if not count:
        return
    record("constrained_internal_requests")
    if graph is None or graph.GetNumAtoms() != len(original):
        unavailable("molecular_graph_unknown")
        return
    if not anchors or len(original) < 3 or len(anchors) == len(original):
        unavailable("no_internal_freedom_or_no_anchor")
        return
    if any(i < 0 or i >= len(original) for i in anchors) or not np.isfinite(original).all():
        raise ValueError("锚点约束内部搜索需要有效原子编号和有限坐标。")
    from .conformers import force_field_qualification
    qualification = force_field_qualification(graph, molecule)
    if (not qualification["electronic_eligible"] or
            any(a.GetNumImplicitHs() or a.GetNumExplicitHs() for a in graph.GetAtoms())):
        unavailable("requires_neutral_closed_shell_explicit_H_graph")
        return
    if len(original) > 256:
        unavailable("bounded_internal_sampler_atom_limit_256")
        return
    freedoms = molecular_freedoms(graph)
    if not any(freedoms[key] for key in ("rotatable_groups", "flexible_rings", "terminal_hydrogen_groups")):
        unavailable("no_rotatable_bond_flexible_ring_or_terminal_hydrogen")
        return
    reference = Chem.Mol(graph)
    reference.RemoveAllConformers()
    conformer = Chem.Conformer(len(original))
    for i, point in enumerate(original):
        conformer.SetAtomPosition(i, Point3D(*map(float, point)))
    reference.AddConformer(conformer)
    if AllChem.MMFFHasAllMoleculeParams(reference):
        properties = AllChem.MMFFGetMoleculeProperties(reference)
        field = AllChem.MMFFGetMoleculeForceField(reference, properties)
        force_field = "MMFF94"
    elif AllChem.UFFHasAllMoleculeParams(reference):
        field = AllChem.UFFGetMoleculeForceField(reference)
        force_field = "UFF"
    else:
        unavailable("molecular_force_field_parameters_unavailable")
        return
    if field is None:
        unavailable("molecular_force_field_construction_failed")
        return
    record("constrained_field_residual_evaluations")
    reference_energy = float(field.CalcEnergy(tuple(original.ravel())))
    if not np.isfinite(reference_energy):
        unavailable("nonfinite_reference_molecular_energy")
        return
    free = np.asarray([i for i in range(len(original)) if i not in anchors], dtype=int)
    heavy = [(a.GetIdx(), a.GetIdx()) for a in graph.GetAtoms() if a.GetAtomicNum() > 1]
    for attempt in range(int(count)):
        record("constrained_embedding_residual_evaluations")
        trial = Chem.Mol(reference)
        trial.RemoveAllConformers()
        parameters = AllChem.ETKDGv3()
        parameters.randomSeed = int((seed + 104729*attempt) % 2147483647)
        parameters.numThreads = 1
        parameters.maxIterations = 100
        if hasattr(parameters, "timeout"):
            parameters.timeout = 2
        parameters.SetCoordMap({i: Point3D(*map(float, original[i])) for i in anchors})
        if AllChem.EmbedMolecule(trial, parameters) < 0:
            unavailable("constrained_embedding_failed")
            continue
        rdMolAlign.AlignMol(trial, reference, atomMap=heavy)
        start = np.asarray(trial.GetConformer().GetPositions())
        start[anchors] = original[anchors]
        evaluations = 0
        best = None

        class EvaluationLimit(Exception):
            pass

        def objective(values):
            nonlocal evaluations, best
            if evaluations >= max_evaluations:
                raise EvaluationLimit
            record("constrained_field_residual_evaluations")
            evaluations += 1
            points = original.copy()
            points[free] = values.reshape((-1, 3))
            flat = tuple(points.ravel())
            energy = float(field.CalcEnergy(flat))
            gradient = np.asarray(field.CalcGrad(flat)).reshape((-1, 3))[free].ravel()
            if not np.isfinite(energy) or not np.isfinite(gradient).all():
                raise ValueError("分子力场返回非有限能量或梯度。")
            if best is None or energy < best[0]:
                best = (energy, values.copy())
            return energy, gradient

        try:
            result = minimize(objective, start[free].ravel(), jac=True, method="L-BFGS-B",
                              options={"maxiter": int(max_evaluations), "maxfun": int(max_evaluations), "maxls": 8})
        except EvaluationLimit:
            result = OptimizeResult(x=best[1], fun=best[0], success=False, nfev=evaluations)
        points = original.copy()
        points[free] = result.x.reshape((-1, 3))
        for i, point in enumerate(points):
            trial.GetConformer().SetAtomPosition(i, Point3D(*map(float, point)))
        Chem.AssignStereochemistryFrom3D(trial, replaceExistingTags=True)
        changed = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED and
                      a.GetChiralTag() != trial.GetAtomWithIdx(a.GetIdx()).GetChiralTag() for a in graph.GetAtoms())
        changed |= any(b.GetStereo() not in {Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY} and
                       b.GetStereo() != trial.GetBondWithIdx(b.GetIdx()).GetStereo() for b in graph.GetBonds())
        if changed:
            unavailable("specified_stereochemistry_changed")
            continue
        record("constrained_internal_proposals")
        yield points, {"version": "anchor-constrained-internal-1", "anchors_fixed": anchors,
            "method": "ETKDG_then_fixed_anchor_molecular_force_field", "force_field": force_field,
            "molecular_energy_kcal_mol": float(result.fun), "reference_molecular_energy_kcal_mol": reference_energy,
            "molecular_energy_change_kcal_mol": float(result.fun)-reference_energy,
            "energy_reference": "same_graph_input_geometry;not_global_minimum_or_adsorption_energy",
            "force_field_optimizer_converged": bool(result.success), "optimizer_evaluations": int(result.nfev),
            "embedding_seed": parameters.randomSeed, "ring_atoms": [a.GetIdx() for a in graph.GetAtoms() if a.IsInRing()],
            "scope": "finite_fixed_anchor_proposals;not_exhaustive_joint_flexibility;not_ML_relaxation"}


def fit_contact_torsions(coords, graph, contacts, slab, normal, *, max_evaluations=80,
                         cancel_event=None, diagnostics=None, allow_rigid=False, freedoms=None):
    """Preserve bond lengths and angles while jointly fitting interface distances.

    This is a geometric local fit, not an internal or adsorption energy.
    Multiple reference conformers and orientations remain separate starts.
    """
    groups = freedoms["rotatable_groups"] if freedoms is not None else rotatable_groups(graph)
    def count(key):
        if cancel_event is not None and cancel_event.is_set():
            if diagnostics is not None:
                diagnostics["torsion_cancel_checks_triggered"] = diagnostics.get("torsion_cancel_checks_triggered", 0) + 1
            raise InterruptedError("柔性接触拟合已取消。")
        count_fit_work(diagnostics, key)
    count("torsion_attempts")
    original = np.asarray(coords, dtype=float)
    if not contacts or (not allow_rigid and (not groups or len(contacts) < 2)):
        return original.copy(), {"status": "not_applicable", "torsions": []}
    targets = np.asarray([slab[int(edge["surface_index"])].coords + np.array(edge["image"]) @ slab.lattice.matrix
                          for edge in contacts])
    indices = np.asarray([int(edge["molecule_index"]) for edge in contacts])
    distances = np.asarray([float(edge["target_distance"] if "target_distance" in edge
                                  else np.mean(edge["interval"])) for edge in contacts])
    pivot = original[indices].mean(axis=0)
    normal = np.asarray(normal) / np.linalg.norm(normal)
    if allow_rigid and not groups and len(contacts) == 1:
        # One distance constraint has an exact radial projection. Avoid a
        # six-variable optimizer while retaining the same evaluation ledger.
        count("single_contact_residual_evaluations")
        vector = original[indices[0]] - targets[0]
        length = float(np.linalg.norm(vector))
        direction = vector / length if length > 1e-12 else normal
        shift = targets[0] + distances[0] * direction - original[indices[0]]
        placed = original + shift
        count("single_contact_residual_evaluations")
        after = abs(float(np.linalg.norm(placed[indices[0]] - targets[0])) - distances[0])
        return placed, {"status": "improved", "method": "analytic_single_contact_projection",
            "max_contact_residual_before_A": abs(length-distances[0]), "max_contact_residual_after_A": after,
            "evaluations": 2, "optimizer_converged": None, "input_coords": original.tolist(),
            "pivot": pivot.tolist(), "translation_angstrom": shift.tolist(),
            "rigid_rotation_vector_radians": [0., 0., 0.], "torsions": [],
            "transform_order": "rigid_translation", "internal_energy_calculated": False}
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
        return np.concatenate((np.linalg.norm(vectors, axis=1) - distances,
                               np.minimum(0, vectors @ normal), .001 * parameters))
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
        "status": "improved" if use_fit else "reference_retained", "method": "bounded_rigid_and_single_bond_torsions" if groups else "bounded_rigid_contact_fit",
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
