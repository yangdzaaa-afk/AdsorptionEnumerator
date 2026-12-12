"""Rigid, geometry-only adsorption contact hypotheses and finite pose streams.

Surface atom images, molecular anchors, and intended contacts remain separate.
Radius-based distances are candidate priors, never evidence of bonding or
stability. Chemistry affects priority, not a rule that deletes other anchors.
Optional internal proposals use qualified molecular force fields; interface
energies and scientific stability remain outside geometric placement.
"""

from __future__ import annotations

from collections import defaultdict, deque, OrderedDict
from copy import copy, deepcopy
from .coverage_assessment import direction_key
from itertools import chain, combinations, islice, product, zip_longest
from hashlib import sha256
import json
import math

from ase.data import atomic_numbers, covalent_radii
import numpy as np
from rdkit import Chem
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from adsorption_support.orientation import contact_reference_rotations, progressive_rotations, repaired_orientation, rigid_orientation, sampling_seed
from adsorption_support.matching import match_site
from adsorption_support.contact_distances import distance_prior
from adsorption_support.runtime_budget import count_fit_work

from adsorption_support.geometry import orient_coordinates, select_anchors, boundary_conditions


_EPS = 1e-10
_HBOND_ELEMENTS = {"N", "O", "F", "S"}


def _option(options, key, default):
    return options.get(key, default) if isinstance(options, dict) else getattr(options, key, default)


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length < _EPS:
        raise ValueError("binding geometry requires a finite nonzero direction")
    return vector / length


def _frame(normal):
    z = _unit(normal)
    x = np.eye(3)[int(np.argmin(np.abs(z)))]
    x = _unit(x - np.dot(x, z) * z)
    return np.column_stack((x, np.cross(z, x), z))


def _radius(symbol):
    return float(covalent_radii[atomic_numbers[str(symbol)]])


def _graph(molecule):
    block = molecule.properties.get("source_molblock")
    graph = Chem.MolFromMolBlock(block, removeHs=False) if block else None
    if graph is None and molecule.properties.get("molecular_bonds") is not None:
        builder = Chem.RWMol()
        for site in molecule:
            atom = Chem.Atom(site.specie.symbol)
            atom.SetNoImplicit(True)
            builder.AddAtom(atom)
        kinds = {1.0: Chem.BondType.SINGLE, 1.5: Chem.BondType.AROMATIC,
                 2.0: Chem.BondType.DOUBLE, 3.0: Chem.BondType.TRIPLE}
        for bond in molecule.properties["molecular_bonds"]:
            i, j = int(bond["i"]), int(bond["j"])
            builder.AddBond(i, j, kinds.get(float(bond.get("order", 1)), Chem.BondType.SINGLE))
            if float(bond.get("order", 1)) == 1.5:
                builder.GetAtomWithIdx(i).SetIsAromatic(True)
                builder.GetAtomWithIdx(j).SetIsAromatic(True)
        graph = builder.GetMol()
        try:
            Chem.SanitizeMol(graph)
        except (ValueError, RuntimeError):
            graph.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(graph)
    if graph is None:
        smiles = molecule.properties.get("canonical_smiles")
        if smiles:
            possible = Chem.MolFromSmiles(smiles)
            if possible is not None:
                possible = Chem.AddHs(possible)
                if [atom.GetSymbol() for atom in possible.GetAtoms()] == [s.specie.symbol for s in molecule]:
                    graph = possible
    if graph is not None and [atom.GetSymbol() for atom in graph.GetAtoms()] != [s.specie.symbol for s in molecule]:
        raise ValueError("molecular graph atom order differs from reference coordinates")
    return graph


def enumerate_binding_modes(molecule, anchors="heavy", *, max_denticity=2,
                            binding_kinds=None, required_anchor_indices=(), include_donor_hydrogens=False):
    """Propose single/pair/π/ring/free modes, using chemistry only to rank.

    ``max_denticity`` bounds explicit atom-anchor groups (1–3). A π bond or
    ring face is a cooperative geometric descriptor, not a claim of that
    many independent covalent interface bonds. They remain separate modes.
    """
    if int(max_denticity) != max_denticity or not 1 <= int(max_denticity) <= 3:
        raise ValueError("max_denticity must be 1, 2, or 3")
    selected = select_anchors(molecule, anchors)
    required = tuple(int(index) - 1 for index in required_anchor_indices)
    if required and (len(required) > max_denticity or len(required) > 3 or
                     min(required) < 0 or max(required) >= len(molecule) or
                     len(required) != len(set(required))):
        raise ValueError(f"必需同时结合的锚点应为 1–{min(3, max_denticity)} 个不重复编号，介于 1 和 {len(molecule)}。")
    selected = list(dict.fromkeys([*selected, *required]))
    allowed = set(selected)
    graph = _graph(molecule)
    priorities = {}
    for index in selected:
        symbol = molecule[index].specie.symbol
        score = 1.0 + (2.0 if symbol in {"N", "O", "S", "P", "Se"} else 0.0)
        if graph is not None:
            atom = graph.GetAtomWithIdx(index)
            score += min(2, abs(atom.GetFormalCharge())) + min(2, atom.GetNumRadicalElectrons())
            score += 0.5 * any(b.GetBondTypeAsDouble() > 1 for b in atom.GetBonds())
        priorities[index] = score
    modes = [{"kind": "single", "anchors": (i,), "priority": priorities[i], "denticity": 1}
             for i in selected]
    if graph is not None:
        hydrogen_indices = list(selected)
        if include_donor_hydrogens:
            hydrogen_indices = list(dict.fromkeys([*hydrogen_indices, *(
                atom.GetIdx() for atom in graph.GetAtoms() if atom.GetSymbol() == "H"
                and any(neighbor.GetSymbol() in {"N", "O"} for neighbor in atom.GetNeighbors()))]))
        for index in hydrogen_indices:
            atom = graph.GetAtomWithIdx(index)
            if atom.GetSymbol() == "H":
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetSymbol() in _HBOND_ELEMENTS:
                        modes.append({"kind": "single", "anchors": (index,),
                                      "priority": priorities.get(index, 1.) + 0.5, "denticity": 1,
                                      "interaction_type": "hydrogen_bond",
                                      "donor_index": neighbor.GetIdx()})
    if max_denticity >= 2:
        modes.extend({"kind": "pair", "anchors": pair,
                      "priority": sum(priorities[i] for i in pair) / 2,
                      "denticity": 2} for pair in combinations(selected, 2))
    if max_denticity >= 3:
        modes.extend({"kind": "triple", "anchors": triple,
                      "priority": sum(priorities[i] for i in triple) / 3,
                      "denticity": 3} for triple in combinations(selected, 3))
    if graph is not None:
        if max_denticity >= 2:
            for bond in graph.GetBonds():
                pair = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
                if set(pair) <= allowed and bond.GetBondTypeAsDouble() > 1 and not bond.GetIsAromatic():
                    modes.append({"kind": "pi", "anchors": pair, "priority": 3.5,
                                  "denticity": 2, "bond_order": bond.GetBondTypeAsDouble()})
        for ring in graph.GetRingInfo().AtomRings():
            if set(ring) <= allowed:
                modes.append({"kind": "ring", "anchors": tuple(ring), "priority": 3.5,
                              "denticity": 1, "cooperative_face": True})
    modes.append({"kind": "free", "anchors": (), "priority": 0.5, "denticity": 0})
    kinds = set(binding_kinds or ("single", "chelate_same_center", "cross_center", "pi", "ring", "free", "triple"))
    filtered = []
    for mode in modes:
        if required and (set(mode["anchors"]) != set(required)
                         or mode["kind"] != {1: "single", 2: "pair", 3: "triple"}[len(required)]):
            continue
        if mode["kind"] == "pair":
            patterns = kinds & {"chelate_same_center", "cross_center"}
            if not patterns:
                continue
            if len(patterns) == 1:
                mode = {**mode, "requested_contact_pattern": next(iter(patterns))}
        elif mode["kind"] not in kinds:
            continue
        filtered.append(mode)
    modes = filtered
    return sorted(modes, key=lambda mode: (-mode["priority"], mode["kind"], mode["anchors"]))


def solve_contact_position(surface_points, target_distances, normal, reference=None, *, lateral_limit=None):
    """Place one anchor outside a local surface at requested pair distances.

    Symmetric bridge geometry is solved as a distance constraint, rather than
    confusing the target atom-pair distance with the normal height. Unequal
    centers may use a lateral shift. ``lateral_limit=0`` locks the reference
    ray for area-sampled off-symmetry points; a finite positive limit bounds
    that motion. Infeasible constraints return the best
    geometry and an explicit residual, leaving its treatment to the caller.
    """
    points = np.asarray(surface_points, dtype=float)
    targets = np.asarray(target_distances, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(targets) or not len(points):
        raise ValueError("contact points and target distances must have matching nonempty sizes")
    if not np.isfinite(points).all() or not np.isfinite(targets).all() or np.any(targets <= 0):
        raise ValueError("contact geometry must be finite with positive target distances")
    if lateral_limit is not None and (not math.isfinite(lateral_limit) or lateral_limit < 0):
        raise ValueError("lateral_limit must be None or finite and nonnegative")
    basis = _frame(normal)
    origin = points.mean(axis=0) if reference is None else np.asarray(reference, dtype=float)
    local = (points - origin) @ basis
    upper = float(np.max(np.linalg.norm(local, axis=1)) + 3 * targets.max() + 1)

    def height_error(height):
        return float(np.sum((np.linalg.norm(local - [0, 0, height], axis=1) - targets) ** 2))

    height = minimize_scalar(height_error, bounds=(0, upper), method="bounded",
                             options={"xatol": 1e-12}).x
    initial = np.array([0.0, 0.0, height])
    # Exact local-normal solutions, including the symmetric bridge, retain
    # their reference lateral position without a second optimizer.
    if lateral_limit != 0 and np.max(np.abs(np.linalg.norm(local - initial, axis=1) - targets)) > 1e-7:
        lateral = upper if lateral_limit is None else min(upper, float(lateral_limit))
        result = least_squares(
            lambda q: np.r_[np.linalg.norm(local - q, axis=1) - targets, 1e-6 * q[:2]],
            initial, bounds=([-lateral, -lateral, 0], [lateral, lateral, upper]),
            ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=300,
        )
        initial = result.x
    position = origin + basis @ initial
    residual = float(np.max(np.abs(np.linalg.norm(points - position, axis=1) - targets)))
    return position, residual


def _atom_key(atom):
    return int(atom["index"]), tuple(int(x) for x in atom.get("image", (0, 0, 0)))


def _surface_atoms(sites):
    unique = {}
    for site in sites:
        for atom in site.get("surface_atoms", []):
            unique.setdefault(_atom_key(atom), atom)
    return list(unique.values())


class _PeriodicSurfaceSearch:
    """Query true in-plane periodic images of exposed substrate atoms only."""

    def __init__(self, slab, sites):
        self.slab = slab
        from .geometry import GeometryLattice
        self.lattice = GeometryLattice(slab.lattice.matrix, pbc=tuple(boundary_conditions(slab)["geometry_search_pbc"]))
        self.exposed_by_side = defaultdict(set)
        for site in sites:
            exposed = site.get("exposed_surface_indices")
            if exposed is None:
                exposed = [atom["index"] for atom in site.get("surface_atoms", [])]
            self.exposed_by_side[site.get("side", "top")].update(int(index) for index in exposed)
        if any(index < 0 or index >= len(slab) for indices in self.exposed_by_side.values() for index in indices):
            raise ValueError("exposed surface indices must refer to slab atoms")

    def neighbors(self, first, radius, site):
        exposed = site.get("exposed_surface_indices")
        indices = sorted(self.exposed_by_side[site.get("side", "top")] if exposed is None else set(exposed))
        if not indices:
            return []
        fractions = np.ascontiguousarray(self.slab.frac_coords[indices])
        result = []
        for _, distance, local, image in self.lattice.get_points_in_sphere(
            fractions, first["coordinate"], radius
        ):
            index = indices[int(local)]
            image = np.rint(image).astype(int)
            result.append({"index": index, "image": image.tolist(),
                           "coordinate": self.slab[index].coords + image @ self.slab.lattice.matrix,
                           "element": self.slab[index].specie.symbol,
                           "_neighbor_distance": float(distance)})
        return result

    def largest_radius(self, site):
        indices = site.get("exposed_surface_indices", self.exposed_by_side[site.get("side", "top")])
        return max((_radius(self.slab[int(index)].specie.symbol) for index in indices), default=0.0)


def _spread_values(values, circular=False):
    """Yield distant grid values early while preserving the full finite grid."""
    values = list(dict.fromkeys(float(value) for value in values))
    if len(values) <= 1:
        return values
    if len(values) > 256:
        # Bounded planning for unusually dense user grids; dyadic index order
        # avoids quadratic work while preserving every requested angle.
        order = [0]
        remaining = deque([(1, len(values))])
        while remaining:
            start, stop = remaining.popleft()
            if start >= stop:
                continue
            middle = (start + stop) // 2
            order.append(middle)
            remaining.extend(((start, middle), (middle + 1, stop)))
        return [values[index] for index in order]
    selected = [values.pop(0)]
    while values:
        def separation(value):
            differences = [abs(value - other) for other in selected]
            if circular:
                differences = [min(difference % 360, 360 - difference % 360) for difference in differences]
            return min(differences)
        next_value = max(values, key=separation)
        selected.append(next_value)
        values.remove(next_value)
    return selected


def _distance(symbol, atom, site, scale, weak=False, interaction="chemical"):
    # Explicit target distances are optional priors, not hidden adjustments.
    override = atom.get("target_distance", site.get("target_distance"))
    if interaction == "hydrogen_bond":
        return (float(override) if override is not None else 1.9) * float(scale)
    base = float(override) if override is not None else _radius(symbol) + _radius(atom["element"])
    return base * float(scale) * (1.45 if weak else 1.0)


def _prior(conformer, index, atom, site, mode, options, scale, *, weak=False, interaction=None):
    analysis = _option(options, "_molecular_analysis", {})
    molecular_atoms = analysis.get("atoms", [])
    molecular = ({**molecular_atoms[index], "trusted": analysis.get("hard_filter_active", False)}
                 if index < len(molecular_atoms) else {})
    surface_atoms = _option(options, "_surface_analysis", {}).get("atoms", [])
    surface = surface_atoms[atom["index"]] if atom["index"] < len(surface_atoms) else {}
    return distance_prior(conformer[index].specie.symbol, atom, site, scale, weak=weak,
        interaction=interaction or mode.get("interaction_type", "chemical"),
        policy=_option(options, "distance_policy", "auto"), molecular=molecular, surface=surface)


def _contact(molecule_index, atom, distance, kind, contact_class="chemical", interval=None, prior=None):
    return {"molecule_index": int(molecule_index), "surface_index": int(atom["index"]),
            "image": [int(x) for x in atom.get("image", (0, 0, 0))],
            "target_distance": float(distance),
            "interval": [0.8 * float(distance), 1.2 * float(distance)] if interval is None else list(interval),
            "contact_class": prior["contact_class"] if prior is not None else contact_class,
            "contact_type": kind, **({"distance_prior": prior} if prior is not None else {})}


def _axis_rotation(source, target):
    source, target = _unit(source), _unit(target)
    cross = np.cross(source, target)
    sine, cosine = np.linalg.norm(cross), float(np.dot(source, target))
    if sine < _EPS:
        if cosine > 0:
            return np.eye(3)
        axis = _frame(source)[:, 0]
        return Rotation.from_rotvec(np.pi * axis).as_matrix()
    return Rotation.from_rotvec(math.atan2(sine, cosine) * cross / sine).as_matrix()


def _rigid_pair(coords, anchors, targets, roll):
    first, second = anchors
    source_axis = coords[second] - coords[first]
    target_axis = targets[1] - targets[0]
    rotation = _axis_rotation(source_axis, target_axis)
    twist = Rotation.from_rotvec(np.deg2rad(roll) * _unit(target_axis)).as_matrix()
    return (coords - coords[first]) @ rotation.T @ twist.T + targets[0]


def _is_linear(coords):
    if len(coords) < 3:
        return True
    singular = np.linalg.svd(coords - coords.mean(axis=0), compute_uv=False)
    return singular[1] <= max(1e-7, singular[0] * 1e-5)


def _angles(options, linear=False, atom=False, phase=0):
    if atom:
        yield 0.0, 0.0, 0.0
        return
    azimuths = _spread_values(_option(options, "azimuths", (0, 90, 180, 270)), circular=True)
    tilts = _spread_values(_option(options, "tilts", (0, 45, 90, 135, 180)))
    rolls = (0.0,) if linear else _spread_values(_option(options, "rolls", (0, 90, 180, 270)), circular=True)
    # Complete broad direction coverage before spending budget on each
    # direction's residual axial rotation. At a pole, azimuth is the same
    # degree of freedom as roll and needs just one reference value.
    def directions():
        for tilt in tilts:
            pole = abs(np.sin(np.deg2rad(tilt))) < 1e-10
            for azimuth in azimuths[:1] if pole else azimuths:
                yield azimuth, tilt

    count = sum(1 if abs(np.sin(np.deg2rad(tilt))) < 1e-10 else len(azimuths) for tilt in tilts)
    offset = int(phase) % count if count else 0
    for roll in rolls:
        for azimuth, tilt in chain(islice(directions(), offset, None), islice(directions(), offset)):
            yield azimuth, tilt, roll


def _result(coords, site, mode, contacts, normal, scale, angles=None, flags=(), score=0.0):
    return {"coords": np.asarray(coords, dtype=float), "site": site, "mode": mode,
            "contacts": contacts, "normal": _unit(normal),
            "azimuth": None if angles is None else float(angles[0]),
            "tilt": None if angles is None else float(angles[1]),
            "roll": None if angles is None else float(angles[2]),
            "distance_scale": float(scale), "placement_score": float(score),
            "distance_plan": {"versions": sorted({c["distance_prior"]["version"] for c in contacts if "distance_prior" in c}),
                              "bases": sorted({c["distance_prior"]["basis"] for c in contacts if "distance_prior" in c})},
            "approach_label": site.get("approach_label", "unspecified"),
            "flags": list(flags)}


def _round_robin(generators):
    pending = deque(iter(generator) for generator in generators)
    while pending:
        generator = pending.popleft()
        try:
            value = next(generator)
        except StopIteration:
            continue
        yield value
        pending.append(generator)


def _progressive_samples(conformer, options, count, *, reference_coords=None, anchored=False):
    count = min(count, int(_option(options, "budget_per_stratum", count)),
                int(_option(options, "max_candidates", count)))
    manifold = "identity" if len(conformer) == 1 else "sphere" if _is_linear(conformer.cart_coords) else "so3"
    identity = _option(options, "orientation_seed", {"root_seed": 61453})
    seed = sampling_seed(identity, _option(options, "orientation_site_rank", 0))
    if manifold == "identity":
        return progressive_rotations(count, seed, manifold=manifold)
    points = np.asarray(conformer.cart_coords if reference_coords is None else reference_coords)
    heavy = [i for i, atom in enumerate(conformer) if atom.specie.symbol != "H"]
    points = points[heavy] if len(heavy) >= 3 else points

    def samples():
        references = contact_reference_rotations(points, anchored=anchored, linear=manifold == "sphere")
        phase = 2 * np.pi * (seed % 2**53) / 2**53
        azimuth = Rotation.from_rotvec([0., 0., phase]).as_matrix()
        prefix_length = min(count, len(references))
        for index, (matrix, label) in enumerate(references[:prefix_length]):
            yield azimuth @ matrix, {"schema_version": "progressive-orientation-1", "manifold": manifold,
                "sampler": "geometry_reference", "sequence_index": index, "reference_pose": label,
                "seed_hex": hex(seed), "azimuth_phase_radians": float(phase),
                "policy": "contact_references_then_sobol-1", "rotation_discrepancy_guarantee": False}
        for matrix, metadata in progressive_rotations(count - prefix_length, seed, manifold=manifold):
            yield matrix, {**metadata, "sobol_sequence_index": metadata["sequence_index"],
                           "sequence_index": prefix_length + metadata["sequence_index"],
                           "policy": "contact_references_then_sobol-1"}
    return samples()


def _single_poses(conformer, site, mode, options, normal):
    atoms = site.get("surface_atoms", [])
    interaction = mode.get("interaction_type", "chemical")
    if interaction == "surface_hydrogen_bond":
        yield from _surface_hbond_poses(conformer, site, mode, options, normal)
        return
    if interaction == "hydrogen_bond":
        atoms = [atom for atom in atoms if atom["element"] in _HBOND_ELEMENTS]
    if not atoms:
        return
    anchor = mode["anchors"][0]
    linear = _is_linear(conformer.cart_coords)
    frame = _frame(normal)
    off_symmetry = site.get("site_type") == "off_symmetry" or "area_sample" in site.get("flags", [])
    if _option(options, "search_strategy", "stratified") == "adaptive":
        body = orient_coordinates(conformer, anchor, np.eye(3), 0., 0., 0.)
        orientations = ((body @ rotation.T @ frame.T, None, metadata)
                        for rotation, metadata in _progressive_samples(
                            conformer, options, int(_option(options, "budget_per_stratum", 24)),
                            reference_coords=body, anchored=True))
    else:
        orientations = ((orient_coordinates(conformer, anchor, frame, *angles), angles, None)
                        for angles in _angles(options, linear=linear, atom=len(conformer) == 1,
                                              phase=_option(options, "orientation_phase", 0)))
    # The anchor target depends on the site and distance scale, not the
    # orientation. Resolve it once per opened site generator.
    targets = []
    orbits = []
    symmetry = _option(options, "_substrate_symmetry", None)
    for scale in _option(options, "distance_scales", (0.85, 1.0, 1.15)):
        priors = [_prior(conformer, anchor, atom, site, mode, options, scale) for atom in atoms]
        distances = [prior["target_distance"] for prior in priors]
        target, residual = solve_contact_position(
            [atom["coordinate"] for atom in atoms], distances, normal,
            np.mean([atom["coordinate"] for atom in atoms], axis=0)
            if interaction == "hydrogen_bond" and not off_symmetry else site["coordinate"],
            lateral_limit=0 if off_symmetry else None,
        )
        kind = "single_center" if len(atoms) == 1 else "one_anchor_many_centers"
        contacts = [_contact(anchor, atom, d, kind,
                             contact_class="weak" if interaction == "weak_atomic_contact" else interaction,
                             interval=prior["interval"], prior=prior)
                    for atom, d, prior in zip(atoms, distances, priors, strict=True)]
        if interaction == "hydrogen_bond":
            for contact in contacts:
                contact["donor_index"] = int(mode["donor_index"])
        targets.append((scale, target, residual, kind, contacts))
        orbit = None
        if (symmetry is not None and symmetry.slab_tolerance <= 1e-5
                and _option(options, "site_sampling_policy", "all") == "representative_first_v1"):
            from .equivalence import OrientationOrbit
            orbit = OrientationOrbit(conformer, symmetry, target, contacts, anchor, normal,
                                     _option(options, "_orientation_reduction_work", {}))
        orbits.append(orbit)
    for relative, angles, orientation_metadata in orientations:
        for (scale, target, residual, kind, contacts), orbit in zip(targets, orbits, strict=True):
            if orbit is not None and orbit.redundant(relative):
                audit = _option(options, "_direction_visits", None)
                if audit is not None:
                    audit.record("strict_reduced", site, proof={"kind": "strict_target_stabilizer",
                        "representative_direction": list(direction_key(site)),
                        **orbit.last_match})
                continue
            pose = _result(relative + target, site, {**mode, "contact_pattern": kind}, deepcopy(contacts),
                           normal, scale, angles,
                           ["contact_prior_residual"] if residual > 0.05 else [], residual)
            if orientation_metadata is not None:
                pose["_orientation_sampling"] = orientation_metadata
            yield pose


def _surface_hbond_poses(conformer, site, mode, options, normal):
    records = _option(options, "_surface_analysis", {}).get("atoms", [])
    anchor = mode["anchors"][0]
    slab_matrix = np.asarray(_option(options, "_surface_cell", np.eye(3)))
    for atom in site.get("surface_atoms", []):
        record = records[atom["index"]]
        if record.get("role") != "polar_donor_h":
            continue
        image = np.asarray(atom["image"], dtype=int)
        parent = np.asarray(record["donor_coordinate"]) + image @ slab_matrix
        hydrogen = np.asarray(atom["coordinate"])
        direction = _unit(hydrogen - parent)
        if np.dot(direction, normal) < -1e-6:
            continue
        for azimuth, tilt, roll in _angles(options, linear=_is_linear(conformer.cart_coords),
                                          atom=len(conformer) == 1, phase=_option(options, "orientation_phase", 0)):
            relative = orient_coordinates(conformer, anchor, _frame(direction), azimuth, tilt, roll)
            for scale in _option(options, "distance_scales", (1.,)):
                prior = _prior(conformer, anchor, atom, site, mode, options, scale)
                distance = prior["target_distance"]
                placed = relative + hydrogen + distance * direction
                edge = _contact(anchor, atom, distance, "surface_donor_hydrogen_bond", "hydrogen_bond",
                                interval=prior["interval"], prior=prior)
                edge.update(surface_donor_index=record["donor_index"],
                            surface_donor_image=(np.asarray(record["donor_image"]) + image).tolist())
                yield _result(placed, site, {**mode, "contact_pattern": "surface_donor_hydrogen_bond"},
                              [edge], direction, scale, (azimuth, tilt, roll), flags=["surface_donor_geometry_inferred"])


def _generation_work(options, key=None):
    cancel = _option(options, "_cancel_event", None)
    if cancel is not None and cancel.is_set():
        raise InterruptedError("接触拟合已取消。")
    diagnostics = _option(options, "_generation_work", None)
    if key is not None:
        count_fit_work(diagnostics, key)


def _pair_targets(coords, anchors, centers, distances, normal, azimuth, *, options=None):
    _generation_work(options, "pair_target_attempts")
    """Construct external target points, keeping the anchor separation exact."""
    first, second = [np.asarray(atom["coordinate"], dtype=float) for atom in centers]
    length = float(np.linalg.norm(coords[anchors[1]] - coords[anchors[0]]))
    if length < _EPS:
        raise ValueError("two molecular anchors must have distinct coordinates")
    d1, d2 = distances
    if _atom_key(centers[0]) == _atom_key(centers[1]):
        tangent = _frame(normal)[:, 0]
        tangent = Rotation.from_rotvec(np.deg2rad(azimuth) * _unit(normal)).apply(tangent)
        x = (d1 * d1 - d2 * d2 - length * length) / (2 * length)
        height = math.sqrt(max(0.0, d1 * d1 - x * x))
        return np.array([first + x * tangent + height * normal,
                         first + (x + length) * tangent + height * normal])
    separation = float(np.linalg.norm(second - first))
    axis = _unit(second - first)
    outward = normal - np.dot(normal, axis) * axis
    if np.linalg.norm(outward) < 1e-8:
        outward = _frame(axis)[:, 0]
    outward = _unit(outward)
    shift = length - separation
    if abs(shift) > 1e-8:
        x = (d2 * d2 - d1 * d1 - shift * shift) / (2 * shift)
    else:
        x = 0.0
    # An analytic lateral solution can be far away for unequal priors and a
    # nearly matching span; start the rigid distance fit near each center.
    if abs(x) > max(d1, d2):
        x = (separation - length) / 2
    height = math.sqrt(max(0.0, d1 * d1 - x * x))
    targets = np.array([first + x * axis + height * outward,
                        first + (x + length) * axis + height * outward])
    residual = np.linalg.norm(targets - np.array([first, second]), axis=1) - distances
    if np.max(np.abs(residual)) <= 1e-7:
        return targets
    # Solve only an external rigid-body transform. Internal distances and
    # chirality cannot change, including when the contact prior is infeasible.
    initial = targets.copy()
    center = initial.mean(axis=0)

    def transformed(parameters):
        return (initial - center) @ Rotation.from_rotvec(parameters[3:]).as_matrix().T + center + parameters[:3]

    def errors(parameters):
        _generation_work(options, "pair_residual_evaluations")
        placed = transformed(parameters)
        contact_errors = np.linalg.norm(placed - np.array([first, second]), axis=1) - distances
        outside = np.minimum(0.0, (placed - np.array([first, second])) @ normal)
        return np.r_[contact_errors, outside, 1e-7 * parameters]

    _generation_work(options, "pair_numerical_fits")
    fit = least_squares(errors, np.zeros(6), max_nfev=200, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success:
        _generation_work(options, "pair_optimizer_failures")
    return transformed(fit.x)


def _combination_class(site, mode, centers, options, normal):
    symmetry = _option(options, "_substrate_symmetry", None)
    if symmetry is None:
        return None
    from .site_symmetry import combination_id
    label = combination_id(centers, mode["anchors"], normal, symmetry, side=site.get("side", "top"))
    registry = _option(options, "_combination_registry", {})
    registry[label] = registry.get(label, 0) + 1
    work = _option(options, "_generation_work", {})
    work["contact_combination_classes"] = len(registry)
    work["contact_combination_proposals"] = sum(registry.values())
    work["combination_policy"] = "exact_labeled_contacts_before_fit;orientation_samples_retained"
    return label


def _pair_pattern(conformer, site, mode, centers, options, normal):
    pool = _option(options, "_selected_endpoint_pool", None)
    if pool is not None and _option(options, "site_selection_mode", "pool") != "reference":
        from .site_constraints import atoms_in_pool, endpoint_key
        if not atoms_in_pool([endpoint_key(a) for a in centers], pool):
            _generation_work(options, "pair_assignments_outside_pool")
            return
    anchors = mode["anchors"]
    label = _combination_class(site, mode, centers, options, normal)
    same = _atom_key(centers[0]) == _atom_key(centers[1])
    pattern = "chelate_same_center" if same else "cross_center"
    linear = _is_linear(conformer.cart_coords)
    rolls = (0.0,) if linear else _spread_values(_option(options, "rolls", (0, 90, 180, 270)), circular=True)
    azimuths = _spread_values(_option(options, "azimuths", (0, 90, 180, 270)), circular=True) if same else [0.0]
    offset = int(_option(options, "orientation_phase", 0)) % len(azimuths)
    azimuths = azimuths[offset:] + azimuths[:offset]
    targets_cache = {}
    for roll, azimuth, scale in product(rolls, azimuths, _option(options, "distance_scales", (0.85, 1, 1.15))):
        priors = [_prior(conformer, index, atom, site, mode, options, scale)
                  for index, atom in zip(anchors, centers, strict=True)]
        distances = np.array([prior["target_distance"] for prior in priors])
        key = (float(azimuth), float(scale))
        if key not in targets_cache:
            targets_cache[key] = _pair_targets(conformer.cart_coords, anchors, centers, distances, normal, azimuth, options=options)
        targets = targets_cache[key]
        placed = _rigid_pair(conformer.cart_coords, anchors, targets, roll)
        actual = [np.linalg.norm(placed[index] - atom["coordinate"])
                  for index, atom in zip(anchors, centers, strict=True)]
        residual = float(np.max(np.abs(np.array(actual) - distances)))
        yield _result(
            placed, site, {**mode, "contact_pattern": pattern, "combination_equivalence_id": label},
            [_contact(index, atom, distance, pattern, interval=prior["interval"], prior=prior)
             for index, atom, distance, prior in zip(anchors, centers, distances, priors, strict=True)], normal, scale,
            (azimuth, 0, roll), ["contact_prior_residual"] if residual > 0.05 else [], residual,
        )


def _maximum_contact_distance(conformer, anchors, site, mode, options, atoms, periodic):
    """Bound neighbour searches using the same priors as actual placement."""
    records = _option(options, "_surface_analysis", {}).get("atoms", [])
    pool = list(atoms)
    if periodic is not None:
        indices = site.get("exposed_surface_indices", periodic.exposed_by_side[site.get("side", "top")])
        pool.extend({"index": int(i), "element": periodic.slab[int(i)].specie.symbol} for i in indices)
    unique = {}
    for atom in pool:
        role = records[atom["index"]].get("role") if atom["index"] < len(records) else None
        unique.setdefault((atom["element"], role, atom.get("target_distance")), atom)
    scale = max(_option(options, "distance_scales", (.85, 1., 1.15)))
    return max((_prior(conformer, i, atom, site, mode, options, scale)["target_distance"]
                for i in anchors for atom in unique.values()), default=0.)


def _pair_poses(conformer, site, mode, options, normal, surface_atoms, tree, periodic=None):
    local = site.get("surface_atoms", [])
    if not local:
        return
    anchors = mode["anchors"]
    span = float(np.linalg.norm(conformer[anchors[1]].coords - conformer[anchors[0]].coords))
    if _option(options, "joint_torsions", False):
        from .flexible import anchor_span_bound
        span = anchor_span_bound(conformer.cart_coords, _graph(conformer), *anchors)
    maximum_contact = _maximum_contact_distance(conformer, anchors, site, mode, options, surface_atoms, periodic)
    patterns = []
    seen = set()
    requested = mode.get("requested_contact_pattern")
    basis = _frame(normal)
    local = sorted(local, key=lambda atom: (atom["element"], *np.round(
        (np.asarray(atom["coordinate"]) - site["coordinate"]) @ basis, 8)))
    for atom in local:
        if requested in (None, "chelate_same_center"):
            patterns.append(_pair_pattern(conformer, site, mode, (atom, atom), options, normal))
        if requested == "chelate_same_center":
            continue
        # The reach criterion includes both external contacts. No restriction
        # to adjacent centers is used; nonnearest centers remain candidates.
        radius = span + 2 * maximum_contact + 1e-8
        neighbors = (periodic.neighbors(atom, radius, site) if periodic is not None else
                     [surface_atoms[j] for j in tree.query_ball_point(atom["coordinate"], radius)])
        # Distance, chemistry and relative geometry determine early-budget
        # order. Global atom numbers and absolute images do not define it.
        neighbors = sorted(neighbors, key=lambda other: (
            round(float(np.linalg.norm(np.asarray(other["coordinate"]) - atom["coordinate"])), 8),
            other["element"], *np.round((np.asarray(other["coordinate"]) - atom["coordinate"]) @ basis, 8)))
        for other in neighbors:
            key = (_atom_key(atom), _atom_key(other))
            if key[0] == key[1] or key in seen:
                continue
            seen.add(key)
            patterns.append(_pair_pattern(conformer, site, mode, (atom, other), options, normal))
    yield from _round_robin(patterns)


def _record_distance_search(options, status, iterations=0):
    """Observe evaluated auto/free proposals without changing sampling counts."""
    diagnostics = _option(options, "_distance_search_diagnostics", None)
    if diagnostics is None:
        return
    if not isinstance(diagnostics, dict):
        raise ValueError("_distance_search_diagnostics 必须为字典。")
    diagnostics.setdefault("scope", "generator_evaluated_auto_free_proposals")
    diagnostics["evaluated"] = diagnostics.get("evaluated", 0) + 1
    diagnostics["verified"] = diagnostics.get("verified", 0) + int(status == "verified")
    diagnostics["total_iterations"] = diagnostics.get("total_iterations", 0) + int(iterations)
    skipped = diagnostics.setdefault("skipped_by_reason", {})
    if status != "verified":
        skipped[status] = skipped.get(status, 0) + 1


def _periodic_free_clearance(conformer, oriented, site, mode, options, normal, periodic,
                             radius, scale, initial_height, limiting):
    """Verify the output position, advancing past any newly reached images.

    A finite sphere around the reference ray cannot enumerate all later images
    when the direction has an in-plane component. Query each proposed output
    instead. Pure lateral channels have only an engineering search budget, not
    an assumed physically complete finite neighbourhood.
    """
    reference = np.asarray(site["coordinate"], dtype=float)
    initial = reference + oriented
    matrix = np.asarray(periodic.slab.lattice.matrix)
    outward = _unit(np.cross(matrix[0], matrix[1]))
    if site.get("side", "top") == "bottom":
        outward = -outward
    component = float(np.dot(normal, outward))
    indices = site.get("exposed_surface_indices", periodic.exposed_by_side[site.get("side", "top")])
    if component > 1e-10 and len(indices):
        highest = max(float(periodic.slab[int(i)].coords @ outward) for i in indices)
        maximum_shift = max(0., (highest + radius - float(np.min(initial @ outward))) / component)
        bound = "outside_exposed_slab_plane"
    else:
        diameter = float(np.max(np.linalg.norm(oriented[:, None] - oriented[None, :], axis=-1)))
        maximum_shift = max(10., 4 * (np.linalg.norm(matrix[0]) + np.linalg.norm(matrix[1]) + diameter + radius))
        bound = "engineering_lateral_search_budget_not_physical_threshold"
    height = max(0., float(initial_height))
    diagnostic = {"method": "periodic_output_recheck", "status": "searching", "steps": 0,
                  "shift": height, "max_steps": 64, "max_shift": float(maximum_shift),
                  "bound_basis": bound, "pairs_checked": 0, "max_distance_violation": None,
                  "coordinate_scope": "generated_pose_before_any_rigid_repair"}
    for step in range(diagnostic["max_steps"]):
        _generation_work(options)
        if height > maximum_shift + 1e-7:
            diagnostic.update(status="shift_budget_exhausted", shift=height)
            return None, limiting, diagnostic
        placed = initial + height * normal
        next_height, violation = height, 0.
        for i, position in enumerate(placed):
            neighbors = periodic.neighbors({"coordinate": position}, radius + 1e-7, site)
            partners = {_atom_key(atom): atom for atom in neighbors}
            partners.update({_atom_key(atom): atom for atom in site.get("surface_atoms", [])})
            for atom in partners.values():
                diagnostic["pairs_checked"] += 1
                prior = _prior(conformer, i, atom, site, mode, options, scale, weak=True, interaction="free")
                target = prior["target_distance"]
                actual = float(np.linalg.norm(position - atom["coordinate"]))
                if limiting is None and abs(actual - target) <= 1e-8:
                    limiting = {"molecule_index": i, "surface_index": atom["index"],
                                "image": atom.get("image", [0, 0, 0]), "distance_prior": prior}
                if actual >= target - 1e-8:
                    continue
                violation = max(violation, target - actual)
                delta = initial[i] - atom["coordinate"]
                vertical = float(np.dot(delta, normal))
                lateral_squared = max(0., float(np.dot(delta, delta)) - vertical * vertical)
                root = math.sqrt(max(0., target * target - lateral_squared)) - vertical
                if root > next_height:
                    next_height = root
                    limiting = {"molecule_index": i, "surface_index": atom["index"],
                                "image": atom.get("image", [0, 0, 0]), "distance_prior": prior}
        diagnostic.update(steps=step + 1, shift=height, max_distance_violation=violation)
        if violation == 0.:
            diagnostic["status"] = "verified" if limiting is not None else "no_contact_constraint"
            return (height if limiting is not None else None), limiting, diagnostic
        if next_height <= height:
            diagnostic["status"] = "numerical_stall"
            return None, limiting, diagnostic
        height = next_height
    diagnostic.update(status="iteration_budget_exhausted", shift=height)
    return None, limiting, diagnostic


def _face_poses(conformer, site, mode, options, normal, rng, surface_atoms=None, periodic=None):
    coords = np.asarray(conformer.cart_coords)
    chosen = list(mode["anchors"]) if mode["anchors"] else list(range(len(conformer)))
    center = coords[chosen].mean(axis=0)
    relative = coords - center
    is_free = mode["kind"] == "free"
    atoms = site.get("surface_atoms", [])
    if not atoms:
        return
    auto_free = is_free
    actual_surface = surface_atoms if surface_atoms is not None else atoms
    clearance_radius = 0.
    if auto_free:
        clearance_radius = _maximum_contact_distance(
            conformer, chosen, site, {**mode, "interaction_type": "free"}, options, actual_surface, periodic)
    if is_free:
        count = int(_option(options, "free_orientations", 4))
        if count == 0:
            return
        if len(conformer) == 1:
            count = min(count, 1)
        if _option(options, "search_strategy", "stratified") == "adaptive":
            align = np.eye(3)
            if len(conformer) > 1 and _is_linear(coords):
                axis = relative[np.argmax(np.linalg.norm(relative, axis=1))]
                align = _axis_rotation(axis, [0., 0., 1.])
            rotations = ((_frame(normal) @ rotation @ align, None, metadata)
                         for rotation, metadata in _progressive_samples(
                             conformer, options, count, reference_coords=relative @ align.T))
        else:
            rotations = ((rotation, None, None) for rotation in Rotation.random(count, random_state=rng).as_matrix())
    else:
        _, _, vectors = np.linalg.svd(coords[chosen] - center, full_matrices=True)
        # A two-atom π bond defines a side-on axis. A ring defines a plane.
        if len(chosen) == 2:
            align = _axis_rotation(vectors[0], _frame(normal)[:, 0])
        else:
            align = _axis_rotation(vectors[-1], normal)
        faces = (mode["requested_ring_face"],) if "requested_ring_face" in mode else (1, -1)
        if mode["kind"] != "ring":
            faces = (None,)
        flip = Rotation.from_rotvec(np.pi * _frame(normal)[:, 0]).as_matrix()
        azimuths = _spread_values(_option(options, "azimuths", (0, 90, 180, 270)), circular=True)
        offset = int(_option(options, "orientation_phase", 0)) % len(azimuths)
        azimuths = azimuths[offset:] + azimuths[:offset]
        rotations = [(Rotation.from_rotvec(np.deg2rad(angle) * normal).as_matrix()
                      @ (flip if face == -1 else np.eye(3)) @ align, face, None)
                     for angle, face in product(azimuths, faces)]
    for rotation_index, (rotation, face, orientation_metadata) in enumerate(rotations):
        placed_mode = {**mode, "ring_face": face} if face is not None else mode
        oriented = relative @ rotation.T
        for scale in _option(options, "distance_scales", (0.85, 1, 1.15)):
            if is_free:
                lower_bounds = []
                limiting = None
                maximum_lower = -math.inf
                pairs_checked = 0
                for i in chosen:
                    partners = atoms
                    if auto_free:
                        if periodic is None:
                            partners = actual_surface
                    for atom in partners:
                        pairs_checked += 1
                        delta = np.asarray(site["coordinate"]) + oriented[i] - atom["coordinate"]
                        vertical = float(np.dot(delta, normal))
                        lateral_squared = max(0., float(np.dot(delta, delta)) - vertical * vertical)
                        prior = _prior(conformer, i, atom, site, mode, options, scale, weak=True, interaction="free")
                        target = prior["target_distance"]
                        if lateral_squared < target * target:
                            lower = math.sqrt(target * target - lateral_squared) - vertical
                            lower_bounds.append(lower)
                            if lower > maximum_lower:
                                maximum_lower = lower
                                limiting = {"molecule_index": i, "surface_index": atom["index"],
                                            "image": atom.get("image", [0, 0, 0]), "distance_prior": prior}
                height = max(0., max(lower_bounds, default=0.))
                diagnostic = None
                if auto_free and periodic is not None:
                    height, limiting, diagnostic = _periodic_free_clearance(
                        conformer, oriented, site, mode, options, normal, periodic,
                        clearance_radius, scale, height, limiting)
                    pairs_checked += diagnostic["pairs_checked"]
                    if height is None:
                        _record_distance_search(options, diagnostic["status"], diagnostic["steps"])
                        continue
                elif auto_free and limiting is None:
                    # No translation reaches a provided weak-contact sphere.
                    _record_distance_search(options, "no_contact_constraint")
                    continue
                if auto_free:
                    _record_distance_search(options, "verified", diagnostic["steps"] if diagnostic is not None else 0)
                placed = oriented + np.asarray(site["coordinate"]) + height * normal
                pose = _result(placed, site, placed_mode, [], normal, scale,
                               flags=["unanchored_weak_contact_prior"])
                pose["distance_plan"] = {"policy": _option(options, "distance_policy", "auto"),
                                         "limiting_clearance": limiting,
                                         "pairs_checked": pairs_checked,
                                         "scope": "periodic_exposed_neighborhood" if auto_free and periodic is not None
                                                  else "all_provided_surface_endpoints" if auto_free else "reference_site_endpoints"}
                if diagnostic is not None:
                    pose["distance_plan"]["clearance_solver"] = diagnostic
                pose["orientation"] = rigid_orientation(
                    rotation, center, np.asarray(site["coordinate"]) + height * normal,
                    _frame(normal), sampling=orientation_metadata if orientation_metadata is not None else {
                        **_option(options, "orientation_seed", {}),
                        "site_rank": _option(options, "orientation_site_rank", 0),
                        "random_sample_index": rotation_index,
                        "distribution": "SO(3) Haar",
                    },
                )
                yield pose
            else:
                # Cooperative face candidates keep one explicit geometric
                # contact edge per face atom to the nearest surface center.
                reference = np.asarray(site["coordinate"])
                assignments = [min(atoms, key=lambda atom: np.linalg.norm(
                    reference + oriented[i] - atom["coordinate"])) for i in chosen]
                weak_face = mode.get("interaction_type") == "weak_face"
                priors = [_prior(conformer, i, atom, site, mode, options, scale, weak=weak_face)
                          for i, atom in zip(chosen, assignments, strict=True)]
                distances = [prior["target_distance"] for prior in priors]
                upper = max(distances) + np.ptp(oriented @ normal) + 5

                def error(height):
                    return sum((np.linalg.norm(reference + oriented[i] + height * normal - atom["coordinate"]) - d) ** 2
                               for i, atom, d in zip(chosen, assignments, distances, strict=True))

                fitted = minimize_scalar(error, bounds=(0, upper), method="bounded")
                placed = oriented + reference + fitted.x * normal
                contacts = [_contact(i, atom, d, f"{mode['kind']}_face", "weak" if weak_face else "chemical",
                                     interval=prior["interval"], prior=prior)
                            for i, atom, d, prior in zip(chosen, assignments, distances, priors, strict=True)]
                residual = math.sqrt(float(fitted.fun) / len(chosen))
                yield _result(placed, site, placed_mode, contacts, normal, scale,
                              flags=["cooperative_face_prior", *( ["contact_prior_residual"] if residual > 0.05 else [])],
                              score=residual)


def _triple_poses(conformer, site, mode, options, normal, periodic=None):
    atoms = site.get("surface_atoms", [])
    if not atoms:
        return
    anchors = list(mode["anchors"])
    source = conformer.cart_coords[anchors]
    if np.linalg.matrix_rank(source - source.mean(axis=0), tol=1e-6) < 1:
        return
    span = float(np.max(np.linalg.norm(source[:, None] - source[None, :], axis=2)))
    pair_bounds = np.linalg.norm(source[:, None] - source[None, :], axis=2)
    if _option(options, "joint_torsions", False):
        from .flexible import anchor_span_bound
        graph = _graph(conformer)
        for i, j in combinations(range(3), 2):
            pair_bounds[i, j] = pair_bounds[j, i] = anchor_span_bound(conformer.cart_coords, graph, anchors[i], anchors[j])
        span = float(pair_bounds.max())
    reach = span + 2 * _maximum_contact_distance(conformer, anchors, site, mode, options, atoms, periodic)
    pattern = mode.get("requested_contact_pattern")
    def assignments():
        for first in atoms:
            if pattern in (None, "three_same_center"):
                yield first, first, first
            if pattern == "three_same_center":
                continue
            neighbors = periodic.neighbors(first, reach, site) if periodic is not None else atoms
            neighbors = sorted(neighbors, key=lambda a: (float(np.linalg.norm(np.asarray(a["coordinate"]) - first["coordinate"])),
                                                          a["element"], *_atom_key(a)))
            for second in neighbors:
                if _atom_key(first) == _atom_key(second):
                    continue
                if pattern in (None, "three_two_plus_one"):
                    yield first, first, second
                    yield first, second, first
                    yield first, second, second
                if pattern == "three_two_plus_one":
                    continue
                for third in neighbors:
                    if _atom_key(third) not in {_atom_key(first), _atom_key(second)}:
                        yield first, second, third
    for centers, scale in ((centers, scale) for centers in assignments()
                           for scale in _option(options, "distance_scales", (0.85, 1, 1.15))):
        pool = _option(options, "_selected_endpoint_pool", None)
        if pool is not None and _option(options, "site_selection_mode", "pool") != "reference":
            from .site_constraints import atoms_in_pool, endpoint_key
            if not atoms_in_pool([endpoint_key(a) for a in centers], pool):
                _generation_work(options, "triple_assignments_outside_pool")
                continue
        _generation_work(options, "triple_mapping_attempts")
        label = _combination_class(site, mode, centers, options, normal)
        priors = [_prior(conformer, i, atom, site, mode, options, scale)
                  for i, atom in zip(anchors, centers, strict=True)]
        distances = np.array([prior["target_distance"] for prior in priors])
        target = np.array([atom["coordinate"] for atom in centers]) + distances[:, None] * normal
        centers_xyz = np.array([atom["coordinate"] for atom in centers])
        if any(np.linalg.norm(centers_xyz[i] - centers_xyz[j]) > pair_bounds[i, j] + distances[i] + distances[j] + 1e-8
               for i, j in combinations(range(3), 2)):
            continue
        source_center = source.mean(axis=0)
        u, _, vt = np.linalg.svd((source - source_center).T @ (target - target.mean(axis=0)))
        rotation = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
        initial = (conformer.cart_coords - source_center) @ rotation.T + target.mean(axis=0)
        pivot = initial[anchors].mean(axis=0)

        def transform(parameters):
            return (initial - pivot) @ Rotation.from_rotvec(parameters[3:]).as_matrix().T + pivot + parameters[:3]

        def errors(parameters):
            _generation_work(options, "triple_residual_evaluations")
            placed = transform(parameters)[anchors]
            centers_xyz = np.array([atom["coordinate"] for atom in centers])
            return np.r_[np.linalg.norm(placed - centers_xyz, axis=1) - distances,
                         np.minimum(0, (placed - centers_xyz) @ normal), 1e-7 * parameters]

        _generation_work(options, "triple_numerical_fits")
        fit = least_squares(errors, np.zeros(6), max_nfev=200)
        if not fit.success:
            _generation_work(options, "triple_optimizer_failures")
        placed = transform(fit.x)
        residual = float(np.max(np.abs(errors(fit.x)[:3])))
        contacts = [_contact(i, atom, distance, "three_anchor", interval=prior["interval"], prior=prior)
                    for i, atom, distance, prior in zip(anchors, centers, distances, priors, strict=True)]
        yield _result(placed, site, {**mode, "combination_equivalence_id": label}, contacts, normal, scale,
                      flags=["contact_prior_residual"] if residual > 0.05 else [], score=residual)


def _prefit_duplicate(conformer, pose, options, *, fitted=False):
    registry = _option(options, "_prefit_registry", None)
    symmetry = _option(options, "_substrate_symmetry", None)
    if registry is None or symmetry is None or symmetry.slab_tolerance > 1e-5:
        return False
    from .equivalence import ContactEquivalence, graph_permutations
    # This is only an archive index. Every edge's values must also match
    # its actual endpoint under the same molecular/substrate operation.
    contract = tuple(sorted((e.get("contact_class", "chemical"), e.get("contact_type", ""),
                             float(e.get("target_distance", 0.)), tuple(float(v) for v in e["interval"])) for e in pose["contacts"]))
    key = (id(conformer), pose["mode"]["kind"], contract, fitted,
           bool(_option(options, "joint_torsions", False)), int(_option(options, "torsion_max_evaluations", 80)))
    archives, work = registry["archives"], registry["work"]
    work["proposed"] += 1
    if key not in archives:
        if len(archives) >= 64 or registry["count"] >= 512:
            work["archive_limit_retained"] += 1
            return False
        molecular = registry.setdefault("molecular_symmetries", {})
        conformer_key = id(conformer)
        if conformer_key not in molecular:
            molecular[conformer_key] = graph_permutations(conformer)
        archives[key] = ContactEquivalence(symmetry.slab, conformer, 1e-7,
            approximate=True, substrate_symmetry=symmetry, contact_tolerance=1e-7,
            edge_contract=True, molecular_symmetry=molecular[conformer_key])
    matcher = archives[key]
    can_add = registry["count"] < 512
    match = matcher.match_or_add(pose["coords"], pose["contacts"], side=pose["site"].get("side", "top"),
                                 normal=pose["normal"], add=can_add)
    if match is not None:
        pose["_strict_reduction_proof"] = {"kind": "fitted_contact_contract" if fitted else "rigid_contact_contract",
            "representative_direction": matcher.entries[match["index"]].get("search_direction"),
            "operation_index": match["operation_index"], "permutation": match["permutation"],
            "max_displacement_A": match["max_displacement"]}
        work["omitted"] += 1
        if fitted:
            work["postfit_omitted"] = work.get("postfit_omitted", 0) + 1
        return True
    if can_add:
        matcher.entries[-1]["search_direction"] = list(direction_key(pose["site"]))
        registry["count"] += 1
    else:
        work["archive_limit_retained"] += 1
    return False


def _observed_direction_poses(generator, site, options):
    audit = _option(options, "_direction_visits", None)
    if audit is not None:
        audit.record("generation_started", site)
    yield from generator
    if audit is not None:
        audit.record("generation_exhausted", site)


def _site_poses(conformer, site, mode, options, rng, surface_atoms, tree, periodic=None):
    streams = []
    members = site.get("_direction_members", [site])
    audit = _option(options, "_direction_visits", None)
    if audit is not None and len(members) > 1:
        members = sorted(members, key=lambda member: audit.direction_priority(member, mode))
    for member, raw_normal in ((member, normal) for member in members
                              for normal in member.get("normals", [member.get("normal", [0, 0, 1])])):
        normal = _unit(raw_normal)
        if mode["kind"] == "single":
            streams.append(_single_poses(conformer, member, mode, options, normal))
        elif mode["kind"] == "pair":
            streams.append(_pair_poses(conformer, member, mode, options, normal, surface_atoms, tree, periodic))
        elif mode["kind"] == "triple":
            streams.append(_triple_poses(conformer, member, mode, options, normal, periodic))
        else:
            streams.append(_face_poses(conformer, member, mode, options, normal, rng, surface_atoms, periodic))
        streams[-1] = _observed_direction_poses(streams[-1], member, options)
    for pose in _round_robin(streams):
        if mode["kind"] in {"pair", "triple"}:
            from .site_constraints import pose_allowed
            if not pose_allowed(pose, options):
                _generation_work(options, "poses_outside_selected_sites")
                continue
            selected = _option(options, "_prefit_region_indices", ())
            if selected and not pose_matches_region(pose, set(selected), _option(options, "surface_region_rule", "any")):
                continue
        fitting_enabled = (_option(options, "joint_torsions", False) and mode["kind"] in {"pair", "triple"}
                           and periodic is not None)
        fit_context = None
        registry = _option(options, "_prefit_registry", None)
        if fitting_enabled and registry is not None:
            cache = registry.setdefault("fit_contexts", {})
            if id(conformer) not in cache:
                from .flexible import rotatable_groups
                graph = _graph(conformer)
                freedoms = conformer.properties.get("molecular_freedoms")
                freedoms = freedoms if freedoms is not None else {"rotatable_groups": rotatable_groups(graph)}
                cache[id(conformer)] = graph, freedoms
            fit_context = cache[id(conformer)]
        verify_fit = fitting_enabled and fit_context is not None and bool(fit_context[1]["rotatable_groups"])
        if mode["kind"] in {"pair", "triple"}:
            if audit is not None:
                audit.record("rigid_seed_generated", pose["site"])
            duplicate = _prefit_duplicate(conformer, pose, options)
            if duplicate and not verify_fit:
                audit = _option(options, "_direction_visits", None)
                if audit is not None:
                    audit.record("strict_reduced", pose["site"], proof=pose.pop("_strict_reduction_proof"))
                continue
            if duplicate and verify_fit:
                work = _option(options, "_prefit_registry", {})["work"]
                work["omitted"] -= 1
                work["fit_verification_required"] = work.get("fit_verification_required", 0) + 1
        if pose.get("orientation") is None:
            source_center = conformer.cart_coords.mean(axis=0)
            target_center = pose["coords"].mean(axis=0)
            u, _, vt = np.linalg.svd((conformer.cart_coords - source_center).T @ (pose["coords"] - target_center))
            matrix = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
            pose["orientation"] = rigid_orientation(matrix, source_center, target_center, _frame(pose["normal"]),
                                                      sampling=pose.pop("_orientation_sampling", None)
                                                      or {"method": "actual_rigid_contact_transform"})
        if fitting_enabled:
            if audit is not None:
                audit.record("flexible_fit_started", pose["site"])
            from .flexible import fit_contact_torsions
            placed, fitting = fit_contact_torsions(pose["coords"], fit_context[0] if fit_context else _graph(conformer), pose["contacts"], periodic.slab,
                pose["normal"], max_evaluations=_option(options, "torsion_max_evaluations", 80),
                cancel_event=_option(options, "_cancel_event", None), diagnostics=_option(options, "_generation_work", None),
                freedoms=fit_context[1] if fit_context else conformer.properties.get("molecular_freedoms"))
            pose = {**pose, "coords": placed, "torsion_fit": fitting}
            if fitting["status"] == "improved":
                fitting["input_rigid_orientation"] = pose.get("orientation")
                fitting["input_sampling_angles"] = {key: pose.get(key) for key in ("azimuth", "tilt", "roll")}
                pose["orientation"] = None
                for key in ("azimuth", "tilt", "roll"):
                    pose[key] = None
                pose["placement_score"] = fitting["max_contact_residual_after_A"]
                if pose["placement_score"] <= .05:
                    pose["flags"] = [flag for flag in pose.get("flags", []) if flag != "contact_prior_residual"]
                pose["flags"] = [*pose.get("flags", []), "joint_torsion_contact_fit"]
            if verify_fit and _prefit_duplicate(conformer, pose, options, fitted=True):
                audit = _option(options, "_direction_visits", None)
                if audit is not None:
                    audit.record("strict_reduced", pose["site"], proof=pose.pop("_strict_reduction_proof"))
                continue
            if duplicate and verify_fit:
                work = _option(options, "_prefit_registry", {})["work"]
                work["fitted_distinct_retained"] = work.get("fitted_distinct_retained", 0) + 1
        pose.pop("_strict_reduction_proof", None)
        yield pose


def pose_matches_region(pose, selected_surface_indices, rule="any"):
    """Check actual contact centres, preserving distinct periodic endpoints.

    The selected set uses expanded-slab zero-based atom identities. Different
    images of one selected atom remain selected. Free orientations have no
    intended contacts and are placed in the selected reference-site region.
    """
    selected = set(selected_surface_indices)
    if not selected:
        return True
    centers = {int(edge["surface_index"]) for edge in pose.get("contacts", [])}
    if not centers:
        centers = {int(atom["index"]) for atom in pose["site"].get("surface_atoms", [])}
    membership = [index in selected for index in centers]
    return bool(membership) and (all(membership) if rule == "all" else any(membership))


def _region_poses(poses, selected, rule):
    for pose in poses:
        if pose_matches_region(pose, selected, rule):
            yield pose


def _constrained_site_poses(poses, options):
    from .site_constraints import pose_allowed
    for pose in poses:
        if pose_allowed(pose, options):
            yield pose
        else:
            _generation_work(options, "poses_outside_selected_sites")


def _site_orientation_key(site):
    # Slab atom identities and relative endpoint geometry survive a uniform
    # translation and its coordinate wrapping. Absolute positions, ordering
    # and cell-image labels must not decide finite-budget orientation phases.
    origin = np.asarray(site["coordinate"], dtype=float)
    endpoints = tuple(sorted(
        (int(atom["index"]), *np.round(np.asarray(atom["coordinate"]) - origin, 8))
        for atom in site.get("surface_atoms", [])
    ))
    return (tuple(sorted({endpoint[0] for endpoint in endpoints})),
            str(site.get("site_type", "")), endpoints)


def _lazy_site_poses(conformer, sites, mode, options, rng, atoms, tree, periodic,
                     selected_surface, region, seed_identity, diagnostics):
    """Materialize site generators only on their first round-robin visit.

    The phase advances in stream opening order. The physical site order
    reacts to other streams' actual draws, never to planned allocations.
    """
    active = deque()
    cancel = _option(options, "_cancel_event", None)

    def check():
        if cancel is not None and cancel.is_set():
            raise InterruptedError("位点生成已取消。")

    try:
        visits = _option(options, "_direction_visits", None)
        depth = None
        if visits is not None and _option(options, "site_sampling_policy", "all") == "depth_v1":
            depth = (conformer.properties.get("conformer_id", 0), _option(options, "distance_scales", (1.,))[0])
        order = visits.site_order(sites, mode, cancel, depth=depth) if visits is not None else sites
        first_draws = 0
        for site_rank, site in enumerate(order):
            check()
            site_options = copy(options)
            values = {"orientation_phase": int(_option(options, "orientation_phase", 0)) + site_rank,
                      "orientation_seed": seed_identity, "orientation_site_rank": site_rank,
                      "_prefit_region_indices": tuple(selected_surface) if region else ()}
            if isinstance(site_options, dict):
                site_options.update(values)
            else:
                for key, value in values.items():
                    setattr(site_options, key, value)
            generator = _site_poses(conformer, site, mode, site_options, rng, atoms, tree, periodic)
            if (_option(site_options, "_selected_endpoint_pool", None) is not None
                    and _option(site_options, "site_selection_mode", "pool") != "reference"):
                generator = _constrained_site_poses(generator, site_options)
            if region:
                generator = _region_poses(generator, selected_surface,
                                          _option(options, "surface_region_rule", "any"))
            diagnostics["constructed"] += 1
            try:
                first = next(generator)
            except StopIteration:
                generator.close()
                continue
            active.append((generator, first["site"] if depth is not None else None))
            diagnostics["active"] = len(active)
            diagnostics["peak_active"] = max(diagnostics["peak_active"], len(active))
            yield first
            first_draws += 1
            # No speculative draws or fitting. Resume one open generator
            # after two successful openings, then return to the global order.
            if depth is not None and first_draws % 2 == 0:
                window = list(islice(active, 4))
                chosen = min(window, key=lambda pair: visits.depth_rank(pair[1], mode, *depth))
                active.remove(chosen)
                try:
                    extra = next(chosen[0])
                except StopIteration:
                    chosen[0].close()
                    diagnostics["active"] = len(active)
                else:
                    active.append((chosen[0], extra["site"]))
                    yield extra
        while active:
            check()
            generator, _ = active.popleft()
            try:
                pose = next(generator)
            except StopIteration:
                generator.close()
                diagnostics["active"] = len(active)
                continue
            active.append((generator, None))
            yield pose
    finally:
        for generator, _ in active:
            generator.close()
        diagnostics["active"] = 0


def _representative_site_poses(conformer, sites, mode, options, rng, atoms, tree, periodic,
                               selected_surface, region, seed_identity, diagnostics):
    """Three representative draws per one supplement; never discard members."""
    field = "approximate_equivalence_id" if _option(options, "_site_representative_approximate", True) else "exact_equivalence_id"
    seen, first, rest = set(), [], []
    for site in sites:
        group = site.get(field, site.get("site_id", id(site)))
        (rest if group in seen else first).append(site)
        seen.add(group)
    diagnostics.update(representative_sites=len(first), supplemental_sites=len(rest), representative_draw_weight=3,
                       supplement_draw_weight=1, complete_sites_retained=True)
    counters = [{"constructed": 0, "active": 0, "peak_active": 0} for _ in range(2)]
    generators = [_lazy_site_poses(conformer, pool, mode, options, rng, atoms, tree, periodic,
        selected_surface, region, seed_identity, counter) for pool, counter in zip((first, rest), counters, strict=True)]
    live = [True, bool(rest)]
    try:
        while any(live):
            for index in (0, 0, 0, 1):
                if live[index]:
                    try:
                        pose = next(generators[index])
                        diagnostics["constructed"] = sum(c["constructed"] for c in counters)
                        diagnostics["active"] = sum(c["active"] for c in counters)
                        diagnostics["peak_active"] = max(diagnostics["peak_active"], diagnostics["active"])
                        yield pose
                    except StopIteration:
                        live[index] = False
    finally:
        for generator in generators:
            generator.close()
        diagnostics["active"] = 0


def replay_local_coords(parent_coords, proposal):
    """Replay a proposal in source Cartesian coordinates, before any repair."""
    coords = np.asarray(parent_coords, dtype=float)
    digest = sha256(np.asarray(coords, dtype="<f8").tobytes()).hexdigest()
    if proposal.get("parent_coords_sha256") != digest:
        raise ValueError("局部采样父构型坐标散列不匹配。")
    matrix = np.asarray(proposal["rotation_matrix_cartesian"], dtype=float)
    pivot = np.asarray(proposal["pivot_cartesian"], dtype=float)
    shift = np.asarray(proposal["translation_cartesian"], dtype=float)
    if (matrix.shape != (3, 3) or pivot.shape != (3,) or shift.shape != (3,)
            or not np.isfinite(matrix).all() or not np.isfinite(pivot).all() or not np.isfinite(shift).all()
            or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(matrix), 1., atol=1e-8, rtol=0)):
        raise ValueError("局部采样需要有限且保持手性的刚体旋转、旋转中心和位移。")
    return (coords - pivot) @ matrix.T + pivot + shift


TRAINING_PRODUCTION_VERSION = "constrained-training-perturbations-1.0"


def replay_training_coords(parent_coords, proposal):
    points = np.asarray(parent_coords, dtype=float)
    if sha256(np.asarray(points, dtype="<f8").tobytes()).hexdigest() != proposal["parent_coords_sha256"]:
        raise ValueError("非平衡采样父构型坐标散列不匹配。")
    motion = proposal["motion"]
    moving = np.asarray(motion.get("moving_atoms", list(range(len(points)))), dtype=int)
    if len(set(moving.tolist())) != len(moving) or np.any(moving < 0) or np.any(moving >= len(points)):
        raise ValueError("扰动原子编号无效。")
    result = points.copy()
    if "displacements_cartesian" in motion:
        displacements = np.asarray(motion["displacements_cartesian"], dtype=float)
        if displacements.shape != (len(moving), 3) or not np.isfinite(displacements).all():
            raise ValueError("内部构象位移记录无效。")
        result[moving] += displacements
    if "rotation_vector_radians" in motion:
        pivot = np.asarray(motion["pivot_cartesian"], dtype=float)
        rotation = Rotation.from_rotvec(motion["rotation_vector_radians"]).as_matrix()
        result[moving] = (result[moving] - pivot) @ rotation.T + pivot
    result[moving] += np.asarray(motion.get("translation_cartesian", [0., 0., 0.]))
    if not np.isfinite(result).all():
        raise ValueError("非平衡采样产生非有限坐标。")
    protected = proposal.get("protected_anchor_indices", ())
    if motion.get("kind") in {"terminal_hydrogen_rotation", "constrained_internal"} and protected and not np.array_equal(result[list(protected)], points[list(protected)]):
        raise ValueError("内部构象重放改变了受保护的接触锚点。")
    return result


def terminal_hydrogen_poses(parent, candidate_id, molecule, rotations):
    from .flexible import molecular_freedoms
    freedoms = molecule.properties.get("molecular_freedoms") or molecular_freedoms(_graph(molecule))
    points = np.asarray(parent["coords"], dtype=float)
    protected = set(parent["mode"].get("anchors", ())) | {int(edge["molecule_index"]) for edge in parent.get("contacts", ())}
    for first, second, hydrogens in freedoms["terminal_hydrogen_groups"]:
        if protected.intersection(hydrogens):
            continue
        axis = _unit(points[second] - points[first])
        for step in range(1, rotations):
            motion = {"kind": "terminal_hydrogen_rotation", "moving_atoms": list(hydrogens),
                      "bond": [first, second], "pivot_cartesian": points[second].tolist(),
                      "rotation_vector_radians": (2*np.pi*step/rotations*axis).tolist()}
            proposal = {"version": "surface-hydrogen-rotations-1", "parent_candidate_id": candidate_id,
                        "parent_coords_sha256": sha256(np.asarray(points, dtype="<f8").tobytes()).hexdigest(),
                        "motion": motion, "protected_anchor_indices": sorted(protected),
                        "constraint": "all_heavy_atoms_and_contact_H_fixed", "energy_validated": False,
                        "stage": "raw_proposal_before_screen_repair"}
            result = deepcopy(parent)
            result.update(coords=replay_training_coords(points, proposal), internal_proposal=proposal,
                          orientation=None, azimuth=None, tilt=None, roll=None, repair=None,
                          internal_deformation={"motion": motion["kind"], "max_bond_length_change_A": 0.,
                                                "reference": "parent_candidate"})
            yield result


def surface_internal_poses(parent, candidate_id, molecule, options, seed, *, cancel_event=None, diagnostics=None):
    """Interleave finite H and anchor-constrained proposals in one parent queue."""
    from .flexible import constrained_internal_samples
    points = np.asarray(parent["coords"], dtype=float)
    anchors = sorted(set(parent["mode"].get("anchors", ())) |
                     {int(edge["molecule_index"]) for edge in parent.get("contacts", ())})

    def constrained():
        if not _option(options, "constrained_internal_samples", 0):
            return
        if molecule.charge != 0 or molecule.spin_multiplicity != 1:
            if diagnostics is not None:
                reasons = diagnostics.setdefault("constrained_internal_skipped", {})
                reasons["molecular_charge_or_spin_not_qualified"] = reasons.get("molecular_charge_or_spin_not_qualified", 0) + 1
            return
        for coords, audit in constrained_internal_samples(points, _graph(molecule), anchors,
                _option(options, "constrained_internal_samples", 0), seed=seed + 7919*candidate_id,
                max_evaluations=_option(options, "torsion_max_evaluations", 80),
                cancel_event=cancel_event, diagnostics=diagnostics, molecule=molecule):
            moving = [i for i in range(len(points)) if i not in anchors]
            proposal = {"version": "anchor-constrained-internal-1", "parent_candidate_id": candidate_id,
                "parent_coords_sha256": sha256(np.asarray(points, dtype="<f8").tobytes()).hexdigest(),
                "protected_anchor_indices": anchors, "constraint": "contact_atoms_fixed_exactly",
                "motion": {"kind": "constrained_internal", "moving_atoms": moving,
                    "displacements_cartesian": (coords[moving]-points[moving]).tolist()},
                "stage": "raw_proposal_before_screen_repair", "molecular_field": audit,
                "energy_validated": False}
            result = deepcopy(parent)
            result.update(coords=replay_training_coords(points, proposal), internal_proposal=proposal,
                orientation=None, azimuth=None, tilt=None, roll=None, repair=None,
                internal_deformation={"motion": "constrained_internal", "reference": "parent_candidate"})
            yield result

    active = deque([constrained(), terminal_hydrogen_poses(parent, candidate_id, molecule,
                                                          _option(options, "terminal_hydrogen_rotations", 0))])
    try:
        while active:
            generator = active.popleft()
            try:
                pose = next(generator)
            except StopIteration:
                generator.close()
                continue
            active.append(generator)
            yield pose
    finally:
        for generator in active:
            generator.close()


def training_contact_poses(parent, candidate_id, molecule, scales):
    """Finite, dimensionless, contact-constrained children; no recursive expansion."""
    from .flexible import internal_training_motions
    points = np.asarray(parent["coords"], dtype=float)
    anchors = list(parent["mode"].get("anchors", ()))
    normal = _unit(parent["normal"])
    frame = _frame(normal)
    contacts = parent.get("contacts", [])
    contact_length = float(np.median([edge["target_distance"] for edge in contacts])) if contacts else None
    if contact_length is None:
        numbers = [atomic_numbers[str(site.specie)] for site in molecule]
        contact_length = float(2 * np.median(covalent_radii[numbers]))
    # Both endpoints move together: multidentate internal anchor geometry is
    # preserved. The normal shift intentionally changes interface distances.
    motions = []
    for kind, fraction, axes in (("contact_distance", scales["contact"], (2,)),
                                  ("surface_position", scales["position"], (0, 1))):
        if fraction:
            motions.extend({"kind": kind, "translation_cartesian": (sign * fraction * contact_length * frame[:, axis]).tolist(),
                            "fraction": sign * fraction, "scale_basis_A": contact_length}
                           for axis in axes for sign in (1, -1))
    pivot = points[anchors].mean(axis=0) if anchors else points.mean(axis=0)
    rank = np.linalg.matrix_rank(points[anchors] - pivot, tol=1e-7) if anchors else 0
    axes = [frame[:, i] for i in (2, 0, 1)] if len(anchors) < 2 else ([ _unit(points[anchors[-1]] - points[anchors[0]]) ] if rank == 1 else [])
    if parent["mode"].get("interaction_type", "chemical") not in {"chemical", "weak_atomic_contact"}:
        axes = []
    lever = max(contact_length, float(np.linalg.norm(points - pivot, axis=1).max()))
    angle = scales["rotation"] * contact_length / lever
    if angle:
        motions.extend({"kind": "constrained_rotation", "rotation_vector_radians": (sign * angle * axis).tolist(),
                        "pivot_cartesian": pivot.tolist(), "scale_basis_A": contact_length,
                        "lever_arm_A": lever, "fraction": sign * scales["rotation"]}
                       for axis in axes for sign in (1, -1))
    internal = internal_training_motions(points, _graph(molecule), anchors, scales["internal"])
    digest = sha256(np.asarray(points, dtype="<f8").tobytes()).hexdigest()
    interleaved = (motion for pair in zip_longest(motions, internal) for motion in pair if motion is not None)
    for index, motion in enumerate(interleaved):
        proposal = {"version": TRAINING_PRODUCTION_VERSION, "parent_candidate_id": candidate_id,
                    "parent_coords_sha256": digest, "proposal_index": index, "motion": motion,
                    "protected_anchor_indices": anchors,
                    "constraint": "anchors_fixed_for_rotation_and_internal_motion;joint_translation_for_interface_scan",
                    "stage": "raw_proposal_before_screen_repair", "energy_validated": False}
        result = deepcopy(parent)
        coords = replay_training_coords(points, proposal)
        graph = _graph(molecule)
        changes = [abs(np.linalg.norm(coords[b.GetBeginAtomIdx()] - coords[b.GetEndAtomIdx()])
                       - np.linalg.norm(points[b.GetBeginAtomIdx()] - points[b.GetEndAtomIdx()]))
                   for b in graph.GetBonds()] if graph is not None else []
        result.update(coords=coords, training_proposal=proposal, repair=None, orientation=None,
                      azimuth=None, tilt=None, roll=None,
                      internal_deformation={"max_bond_length_change_A": max(changes, default=0.),
                                            "reference": "parent_candidate", "motion": motion["kind"]})
        yield result


def local_contact_poses(parent, candidate_id, *, policy="fixed"):
    """Finite rigid neighbourhood, admitted only through the usual screen.

    Single-anchor rotation fixes the anchor and all its contact distances.
    Free poses also explore small translations. Multi-anchor, directional
    hydrogen bonds and internal torsions are deliberately outside v1.
    No energy ranking or automatic strain judgement is involved.
    """
    mode = parent["mode"]
    kind = mode["kind"]
    if (kind not in {"single", "free"} or parent.get("orientation") is None
            or mode.get("interaction_type", "chemical") not in {"chemical", "weak_atomic_contact"}):
        return
    coords = np.asarray(parent["coords"], dtype=float)
    anchors = mode.get("anchors", ())
    if kind == "single" and len(anchors) != 1:
        return
    pivot = coords[int(anchors[0])] if kind == "single" and len(anchors) == 1 else coords.mean(axis=0)
    frame = _frame(parent["normal"])
    depth = int(parent.get("local_proposal", {}).get("generation", 0))
    angle_scale = 24. / (2 ** depth) if policy == "multiscale" else 12.
    shift_scale = .3 / (2 ** depth) if policy == "multiscale" else .15
    motions = [(Rotation.from_rotvec(np.deg2rad(angle) * frame[:, axis]).as_matrix(), np.zeros(3))
               for axis in (2, 0, 1) for angle in (angle_scale, -angle_scale)]
    if kind == "free":
        motions.extend((np.eye(3), shift_scale * sign * frame[:, axis]) for axis in (0, 1, 2) for sign in (1, -1))
    digest = sha256(np.asarray(coords, dtype="<f8").tobytes()).hexdigest()
    for index, (matrix, shift) in enumerate(motions):
        proposal = {"policy": "local-contact-neighbourhood-1", "parent_candidate_id": candidate_id,
                    "parent_coords_sha256": digest, "proposal_index": index,
                    "rotation_matrix_cartesian": matrix.tolist(), "pivot_cartesian": pivot.tolist(),
                    "translation_cartesian": shift.tolist(), "stage": "raw_proposal_before_screen_repair",
                    "constraint": "fixed_single_anchor" if kind == "single" else "free_rigid_body",
                    "reason": "structurally_novel_parent_neighbourhood_not_energy_selected"}
        if policy == "multiscale":
            proposal.update(policy="multiscale-contact-neighbourhood-1", generation=depth + 1,
                            rotation_scale_degrees=angle_scale, translation_scale_A=shift_scale,
                            parent_audit="unflagged_geometry_and_contact_screen;no_energy_validation")
        result = deepcopy(parent)
        orientation = repaired_orientation(parent["orientation"], matrix, pivot, shift)
        if not parent["orientation"].get("repair_applied"):
            orientation.pop("repair_applied", None)
        orientation["local_proposal_applied"] = True
        result.update(coords=replay_local_coords(coords, proposal), local_proposal=proposal,
                      orientation=orientation,
                      azimuth=None, tilt=None, roll=None, repair=None)
        yield result


class LocalSearchFrontier:
    """Bounded round-robin parent queue; proposals still spend the caller's raw budget."""

    def __init__(self, *, max_depth=3, limit=32, per_stream_limit=4):
        self.max_depth, self.limit, self.per_stream_limit = max_depth, limit, per_stream_limit
        self.parents = OrderedDict()
        self.enqueued = self.child_parents = self.proposals = self.evicted = self.peak = 0

    def add(self, stream, parent, candidate_id):
        depth = int(parent.get("local_proposal", {}).get("generation", 0))
        if (depth >= self.max_depth or parent.get("reason") is not None or parent.get("flags")
                or parent.get("orientation") is None or parent["mode"]["kind"] not in {"single", "free"}
                or parent["mode"].get("interaction_type", "chemical") not in {"chemical", "weak_atomic_contact"}):
            return False
        for key, (si, generator) in list(self.parents.items()):
            if si == stream and sum(p[0] == stream for p in self.parents.values()) >= self.per_stream_limit:
                self.parents.pop(key)
                generator.close()
                self.evicted += 1
                break
        if len(self.parents) >= self.limit:
            _, (_, generator) = self.parents.popitem(last=False)
            generator.close()
            self.evicted += 1
        self.parents[candidate_id] = (stream, local_contact_poses(parent, candidate_id, policy="multiscale"))
        self.enqueued += 1
        self.child_parents += depth > 0
        self.peak = max(self.peak, len(self.parents))
        return True

    def next(self, stream):
        for key, (si, generator) in list(self.parents.items()):
            if si != stream:
                continue
            self.parents.pop(key)
            pose = next(generator, None)
            if pose is None:
                generator.close()
                continue
            self.parents[key] = (si, generator)
            self.proposals += 1
            return pose
        return None

    def close(self):
        for _, generator in self.parents.values():
            generator.close()
        self.parents.clear()

    def summary(self):
        return {"policy": "multiscale-contact-neighbourhood-1", "max_depth": self.max_depth,
                "parent_limit": self.limit, "per_stream_parent_limit": self.per_stream_limit,
                "parents_enqueued": self.enqueued, "child_parents_enqueued": self.child_parents,
                "proposals_sampled": self.proposals, "parents_evicted": self.evicted,
                "peak_parent_count": self.peak, "remaining_parent_count": len(self.parents),
                "parent_audit": "unflagged_geometry_and_contact_screen;no_energy_validation"}


def _regional_site_poses(conformer, sites, mode, options, rng, atoms, tree, periodic,
                         selected_surface, region, seed_identity, diagnostics, *, factory):
    """Round-robin regions inside one existing budget, then sites/directions."""
    grouped = defaultdict(list)
    for site in sites:
        grouped[site["direction_budget_region"]].append(site)
    children, states = [], []
    for sector in rng.permutation(sorted(grouped)):
        sector = int(sector)
        state = {"constructed": 0, "active": 0, "peak_active": 0,
                 "available_sites": len(grouped[sector]), "region": sector}
        states.append(state)
        children.append(factory(conformer, grouped[sector], mode, options, rng, atoms, tree, periodic,
            selected_surface, region, {**seed_identity, "direction_region": sector}, state))
    diagnostics["regions"] = states

    def update():
        diagnostics["constructed"] = sum(s["constructed"] for s in states)
        diagnostics["active"] = sum(s["active"] for s in states)
        diagnostics["peak_active"] = max(diagnostics["peak_active"], diagnostics["active"])
    try:
        for pose in _round_robin(children):
            update()
            yield pose
    finally:
        for child in children:
            child.close()
        update()


def _direction_budget_groups(sites, policy="individual", slab=None):
    """Budget sectors are spherical Voronoi cells, never equivalence proofs.

    The 26 cube face/edge/vertex rays use the lattice frame, so rotating the
    structure and cell together preserves sectors. Within a sector each
    physical site has one lazy generator, interleaving its complete directions.
    Regions are internal children of the environment/mode/conformer budget;
    they never multiply the number of independently allocated strata.
    """
    from .geometry import surface_frame
    frame = surface_frame(slab)[1] if slab is not None else np.eye(3)
    rays = np.asarray([_unit(v) for v in product((-1., 0., 1.), repeat=3) if any(v)])
    grouped = defaultdict(list)
    for site_number, site in enumerate(sites):
        environment = site.get("budget_group", site.get("environment", "unspecified"))
        environment = environment if isinstance(environment, str) else json.dumps(environment, sort_keys=True, default=str)
        labels, occurrences = site.get("normal_labels", []), defaultdict(int)
        sectors = defaultdict(list)
        for index, normal in enumerate(site.get("normals", [site.get("normal", [0, 0, 1])])):
            label = str(labels[index]) if index < len(labels) else f"approach_{index}"
            occurrence = occurrences[label]
            occurrences[label] += 1
            actual = label if occurrence == 0 else f"{label}:{occurrence}"
            local = {**site, "normals": [normal], "normal_labels": [actual], "approach_label": actual,
                     "reference_direction_index": index}
            if site.get("direction_evidence"):
                local["direction_evidence"] = [site["direction_evidence"][index]]
            if policy == "individual":
                grouped[environment, actual].append(local)
            else:
                direction = _unit(normal) @ frame
                sector = int(np.argmax(rays @ direction))
                local["direction_budget_region"] = sector
                sectors[sector].append((tuple(np.round(direction, 12)), local))
        for sector, entries in sectors.items():
            members = [entry for _, entry in sorted(entries, key=lambda pair: pair[0])]
            grouped[environment, "direction_regions"].append({**members[0],
                "_budget_site_number": site_number, "_direction_members": members,
                "normals": [m["normals"][0] for m in members]})
    return grouped


def pose_streams(conformer, sites, modes, options, seed=61453, *, max_streams=None, slab=None):
    """Return streams separating environment/mode/conformer/approach/distance.

    Each ``{'key','environment','mode','site_count','generator'}`` stream
    round-robins its sites with one fixed approach branch and distance scale.
    Pair modes additionally split shared-center chelation and cross-center
    contacts, so short-distance candidates cannot consume their scan budget.
    No stream/candidate budget is
    silently imposed here: the caller owns budget and coverage accounting.
    Surface atom pairs include nonnearest centers within geometric reach.
    """
    sites = list(sites)
    molecular_analysis = _option(options, "_molecular_analysis", {})
    surface_analysis = _option(options, "_surface_analysis", {})
    joint_enabled = _option(options, "chemistry_policy", "geometry") == "chon" and bool(molecular_analysis)
    atoms = _surface_atoms(sites)
    if not atoms:
        return []
    tree = cKDTree(np.array([atom["coordinate"] for atom in atoms]))
    periodic = _PeriodicSurfaceSearch(slab, sites) if slab is not None else None
    region = set(int(index) for index in _option(options, "surface_region_indices", ()))
    if region:
        mapping = (_option(options, "_surface_input_indices", None)
                   or slab.site_properties.get("adsorption_input_index", list(range(1, len(slab) + 1)))
                   if slab is not None else None)
        selected_surface = ({index for index, original in enumerate(mapping) if int(original) in region}
                            if mapping is not None else {index - 1 for index in region})
    else:
        selected_surface = set()
    if region and not selected_surface:
        return []
    grouped = _direction_budget_groups(sites, _option(options, "direction_budget_policy", "individual"), slab)
    conformer_id = int(conformer.properties.get("conformer_id", 0))
    maximum = int(_option(options, "max_denticity", 2))
    streams = []
    for mode in modes:
        cancel = _option(options, "_cancel_event", None)
        if cancel is not None and cancel.is_set():
            raise InterruptedError("分层准备已取消。")
        if mode.get("denticity", len(mode["anchors"])) > maximum:
            continue
        if mode["kind"] == "free" and int(_option(options, "free_orientations", 4)) == 0:
            continue
        patterns = (mode.get("requested_contact_pattern"),)
        if mode["kind"] == "pair" and patterns == (None,):
            patterns = ("chelate_same_center", "cross_center")
        if mode["kind"] == "triple" and patterns == (None,):
            patterns = ("three_same_center", "three_two_plus_one", "three_distinct_centers")
        for (environment, approach), local_sites in sorted(grouped.items()):
            if mode.get("interaction_type") == "surface_hydrogen_bond":
                surface_records = surface_analysis.get("atoms", [])
                local_sites = [site for site in local_sites if any(
                    atom["index"] < len(surface_records)
                    and surface_records[atom["index"]].get("role") == "polar_donor_h"
                    for atom in site.get("surface_atoms", []))]
                if not local_sites:
                    continue
            if mode.get("interaction_type") == "hydrogen_bond":
                local_sites = [site for site in local_sites if any(
                    atom["element"] in _HBOND_ELEMENTS for atom in site.get("surface_atoms", []))]
                if not local_sites:
                    continue
            # Use consecutive ranks rather than raw atom indices as phases.
            # Sparse layer indices can share one residue modulo the angle
            # grid and otherwise make every site start at the same pole.
            matches = {id(site): match_site(mode, site, molecular_analysis, surface_analysis) for site in local_sites}
            ordered_sites = sorted(local_sites, key=lambda site: (
                -matches[id(site)]["factor"] if joint_enabled else 0, _site_orientation_key(site)))
            if _option(options, "site_sampling_policy", "all") == "representative_first_v1" and mode["kind"] not in {"pair", "triple"}:
                from .site_symmetry import representative_order
                ordered_sites = representative_order(ordered_sites,
                    approximate=_option(options, "_site_representative_approximate", True))
            physical_sites = {site.get("_budget_site_number", id(site)): site for site in local_sites}
            joint_factors = [matches[id(site)]["factor"] for site in physical_sites.values()]
            joint_factor = sum(joint_factors) / len(joint_factors) if joint_enabled else 1.
            joint = {
                "version": matches[id(ordered_sites[0])]["version"],
                "factor": joint_factor,
                "minimum_factor": min(joint_factors),
                "maximum_factor": max(joint_factors),
                "tier": "preferred" if joint_factor > 1 else "exploration",
                "rules": sorted({rule for site in local_sites for rule in matches[id(site)]["rules"]}),
                "basis": "mean_over_reference_site_endpoints",
                "site_count": len(physical_sites),
                "adsorption_energy_predicted": False,
            }
            faces = (mode.get("requested_ring_face"),)
            if mode["kind"] == "ring" and faces == (None,):
                faces = (1, -1)
            for scale, pattern, face in product(_option(options, "distance_scales", (0.85, 1, 1.15)), patterns, faces):
                if max_streams is not None and len(streams) >= max_streams:
                    raise ValueError("分层数超过总起点预算，无法为每层分配一个起点；请提高总预算或减少采样维度。")
                local_options = copy(options)
                if isinstance(local_options, dict):
                    local_options["distance_scales"] = (float(scale),)
                else:
                    local_options.distance_scales = (float(scale),)
                local_mode = {**mode}
                if pattern is not None:
                    local_mode["requested_contact_pattern"] = pattern
                if face is not None:
                    local_mode["requested_ring_face"] = face
                stream_key = (environment, mode["kind"], tuple(mode["anchors"]), conformer_id,
                              approach, float(scale), pattern, mode.get("interaction_type", "chemical"), face)
                digest = sha256(json.dumps(stream_key, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).digest()
                child_seed = np.random.SeedSequence(seed, spawn_key=tuple(
                    int.from_bytes(digest[offset:offset + 4], "big") for offset in range(0, 16, 4)))
                rng = np.random.default_rng(child_seed)
                diagnostics = {"version": "lazy-site-generators-1", "constructed": 0,
                               "active": 0, "peak_active": 0, "available_sites": len(physical_sites)}
                factory = (_representative_site_poses
                    if _option(options, "site_sampling_policy", "all") == "representative_first_v1"
                    and mode["kind"] not in {"pair", "triple"} else _lazy_site_poses)
                generator_args = (
                    conformer, ordered_sites, local_mode, local_options, rng, atoms, tree, periodic,
                    selected_surface, region, {"root_seed": int(seed),
                        "stream_spawn_key": list(child_seed.spawn_key), "identity_version": "stream-key-sha256-1"},
                    diagnostics)
                generator = (_regional_site_poses(*generator_args, factory=factory)
                    if _option(options, "direction_budget_policy", "individual") == "regions_v1"
                    else factory(*generator_args))
                close = generator.close
                streams.append({
                    "physical_directions": tuple(dict.fromkeys(direction_key(member)
                        for site in local_sites for member in site.get("_direction_members", [site]))),
                    "budget_weight": mode.get("chemistry_weight", 1.) * joint_factor,
                    "joint_match": joint,
                    "key": stream_key,
                    "environment": environment, "mode": local_mode,
                    "approach_label": approach, "distance_scale": float(scale),
                    "direction_budget_policy": _option(options, "direction_budget_policy", "individual"),
                    "direction_count": sum(len(s.get("_direction_members", [s])) for s in local_sites),
                    "contact_pattern": pattern, "site_count": len(physical_sites),
                    "preparation": diagnostics,
                    "close": close,
                    "generator": generator,
                })
    return streams


def iter_binding_poses(conformer, sites, modes, options, seed=61453, *, slab=None):
    """Interleave all lazy strata without silently truncating their coverage."""
    yield from _round_robin(stream["generator"]
                            for stream in pose_streams(conformer, sites, modes, options, seed, slab=slab))
