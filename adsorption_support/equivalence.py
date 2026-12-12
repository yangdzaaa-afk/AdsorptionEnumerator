"""Three-level equivalence: strict merge, approximate membership, motif label.

Matching is always referred to the fixed slab. Atom permutations must be
automorphisms of the supplied molecular graph; absent a graph only identity
is used. A bounded automorphism search can miss duplicates but cannot justify
merging chemically different atom assignments.
"""

from __future__ import annotations

from collections import defaultdict, OrderedDict
from copy import deepcopy
import hashlib
import json
from itertools import product

import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

from adsorption_support.geometry import (SurfaceDeduplicator, EXACT_SUBSTRATE_TOLERANCE,
                                         APPROXIMATE_SUBSTRATE_TOLERANCE)


def graph_permutations(molecule, limit=4096):
    identity = tuple(range(len(molecule)))
    block = molecule.properties.get("source_molblock")
    graph = Chem.MolFromMolBlock(block, removeHs=False) if block else None
    if graph is None or graph.GetNumAtoms() != len(molecule):
        return [identity], {"source": "identity_only_missing_graph", "exhaustive": False}
    matches = graph.GetSubstructMatches(graph, uniquify=False, useChirality=True,
                                       maxMatches=limit + 1)
    permutations = list(dict.fromkeys([identity, *matches[:limit]]))
    return permutations, {"source": "molecular_graph_automorphisms",
                          "exhaustive": len(matches) <= limit,
                          "count": len(permutations), "limit": limit}


class ContactEquivalence:
    def __init__(self, slab, molecule, tolerance=.002, *, approximate=False, slab_tolerance=None,
                 substrate_symmetry=None, contact_tolerance=None, edge_contract=False,
                 molecular_symmetry=None):
        species = [site.specie.symbol for site in molecule]
        self.base = SurfaceDeduplicator(
            slab, species, tolerance=tolerance,
            slab_tolerance=(APPROXIMATE_SUBSTRATE_TOLERANCE if approximate else EXACT_SUBSTRATE_TOLERANCE)
                           if slab_tolerance is None else slab_tolerance,
            substrate_symmetry=substrate_symmetry)
        self.tolerance = tolerance
        self.approximate = approximate
        self.contact_tolerance = contact_tolerance
        self.edge_contract = edge_contract
        self.permutations, self.graph_info = (graph_permutations(molecule) if molecular_symmetry is None
                                             else molecular_symmetry)
        self.entries = []
        self.fingerprints = []
        self.last_match = None
        self._fingerprint_buckets = defaultdict(list)
        self._index_dimensions = None
        self._index_width = self.tolerance + self.base.slab_tolerance + 1e-7
        self.index_stats = {"queries": 0, "bucket_candidates": 0, "fingerprints_checked": 0}

    def _bucket(self, fingerprint):
        if self._index_dimensions is None:
            self._index_dimensions = np.unique(np.linspace(0, len(fingerprint) - 1, min(3, len(fingerprint)), dtype=int))
        return tuple(np.floor(fingerprint[self._index_dimensions] / self._index_width).astype(np.int64))

    def _nearby(self, fingerprint):
        key = self._bucket(fingerprint)
        self.index_stats["queries"] += 1
        candidates = []
        for offset in product((-1, 0, 1), repeat=len(key)):
            candidates.extend(self._fingerprint_buckets.get(tuple(a + b for a, b in zip(key, offset, strict=True)), ()))
        self.index_stats["bucket_candidates"] += len(candidates)
        # Stable representative order, with no rebuilding/copying of the
        # complete N-representative by D-feature array for each new pose.
        for index in sorted(candidates):
            self.index_stats["fingerprints_checked"] += 1
            if np.max(np.abs(self.fingerprints[index] - fingerprint)) <= self._index_width:
                yield index

    @property
    def operations(self):
        return self.base.operations

    @property
    def operation_residuals(self):
        return self.base.operation_residuals

    def is_duplicate(self, coords, contacts=(), *, side="top"):
        return self.match_or_add(coords, contacts, side=side) is not None

    def _contact_match(self, new, old, permutation, rotation, translation, image_shift, *, tolerance=None):
        if len(new) != len(old):
            return False
        # permutation maps representative atom i to current atom p[i].
        inverse = {int(value): i for i, value in enumerate(permutation)}
        if not new:
            return True
        explicit_tolerance = tolerance is not None or self.contact_tolerance is not None
        padding = 1e-12 if explicit_tolerance else 1e-8
        tolerance = (self.contact_tolerance if tolerance is None else tolerance)
        tolerance = max(self.tolerance, self.base.slab_tolerance) if tolerance is None else tolerance
        costs = np.full((len(new), len(old)), np.inf)
        for ni, edge in enumerate(new):
            mi = inverse[int(edge["molecule_index"])]
            j = int(edge["surface_index"])
            position = self.base.slab[j].coords + np.array(edge.get("image", (0, 0, 0))) @ self.base.slab.lattice.matrix
            position = position @ rotation.T + translation + image_shift @ self.base.slab.lattice.matrix
            for k, target in enumerate(old):
                if (mi != int(target["molecule_index"])
                        or edge.get("contact_type") != target.get("contact_type")
                        or edge.get("contact_class", "chemical") != target.get("contact_class", "chemical")):
                    continue
                if self.edge_contract and (edge.get("target_distance") != target.get("target_distance")
                        or tuple(edge.get("interval", ())) != tuple(target.get("interval", ()))):
                    continue
                ti = int(target["surface_index"])
                if str(self.base.slab[j].specie) != str(self.base.slab[ti].specie):
                    continue
                if ((edge.get("donor_index") is None) != (target.get("donor_index") is None)
                        or (edge.get("donor_index") is not None and
                            inverse[int(edge["donor_index"])] != int(target["donor_index"]))):
                    continue
                if (edge.get("surface_donor_index") is None) != (target.get("surface_donor_index") is None):
                    continue
                if edge.get("surface_donor_index") is not None:
                    donor = self.base.slab[int(edge["surface_donor_index"])]
                    target_donor = self.base.slab[int(target["surface_donor_index"])]
                    donor_position = donor.coords + np.asarray(edge.get("surface_donor_image", (0, 0, 0))) @ self.base.slab.lattice.matrix
                    donor_position = donor_position @ rotation.T + translation + image_shift @ self.base.slab.lattice.matrix
                    target_donor_position = target_donor.coords + np.asarray(target.get("surface_donor_image", (0, 0, 0))) @ self.base.slab.lattice.matrix
                    if str(donor.specie) != str(target_donor.specie) or np.linalg.norm(donor_position - target_donor_position) > tolerance + padding:
                        continue
                target_position = self.base.slab[ti].coords + np.array(target.get("image", (0, 0, 0))) @ self.base.slab.lattice.matrix
                # The same image shift must apply to the entire contact
                # graph and molecule; never minimize each endpoint alone.
                costs[ni, k] = np.linalg.norm(position - target_position)
        tolerance += padding
        rows, columns = linear_sum_assignment((costs > tolerance).astype(int))
        return bool(np.all(costs[rows, columns] <= tolerance))

    def match_or_add(self, coords, contacts=(), *, side="top", file=None, add=True, normal=None):
        coords = np.asarray(coords, dtype=float)
        fingerprint = self.base._fingerprint(coords)
        self.last_match = None
        if self.fingerprints:
            for index in self._nearby(fingerprint):
                entry = self.entries[index]
                if entry["side"] != side:
                    continue
                target_frac = self.base.lattice.get_fractional_coords(entry["coords"])
                for oi, (rotation, translation) in enumerate(self.base.operations):
                    transformed = coords @ rotation.T + translation
                    transformed_frac = self.base.lattice.get_fractional_coords(transformed)
                    for permutation in self.permutations:
                        _, image_shift = self.base.lattice.get_distance_and_image(
                            target_frac[0], transformed_frac[permutation[0]])
                        image_shift = np.asarray(image_shift, dtype=int)
                        aligned = transformed[list(permutation)] + image_shift @ self.base.slab.lattice.matrix
                        distances = np.linalg.norm(entry["coords"] - aligned, axis=1)
                        maximum = float(distances.max())
                        rmsd = float(np.sqrt(np.mean(distances ** 2)))
                        if maximum > self.tolerance + (1e-12 if self.edge_contract else 1e-8) or rmsd > self.tolerance:
                            continue
                        if normal is not None and (entry.get("normal") is None or np.linalg.norm(
                                np.asarray(normal) @ rotation.T-entry["normal"]) > 1e-7):
                            continue
                        # A physically identical POSCAR can carry a different target
                        # hypothesis. Keep the coordinate representative once and
                        # record whether this witness also identifies the same edges.
                        partners_match = self._contact_match(
                            contacts, entry["contacts"], permutation, rotation, translation, image_shift)
                        if self.approximate and not partners_match:
                            continue
                        self.last_match = {
                            "index": int(index), "file": entry["file"],
                            "max_displacement": maximum, "rmsd": rmsd,
                            "slab_displacement": self.base.operation_residuals[oi],
                            "operation_index": oi, "permutation": list(permutation),
                            "target_partners_match": partners_match,
                            "coherent_image_shift": image_shift.tolist(),
                        }
                        return self.last_match
        if not add:
            return None
        self.entries.append({"coords": coords.copy(), "contacts": deepcopy(list(contacts)) if self.edge_contract else list(contacts),
                             "side": side, "file": file,
                             "normal": None if normal is None else np.asarray(normal).copy()})
        self.fingerprints.append(fingerprint)
        self._fingerprint_buckets[self._bucket(fingerprint)].append(len(self.entries) - 1)
        return None

    def replace(self, index, coords, contacts=(), *, side="top", file=None):
        """Replace one feedback representative while preserving its bucket index."""
        coords = np.asarray(coords, dtype=float)
        self._fingerprint_buckets[self._bucket(self.fingerprints[index])].remove(index)
        fingerprint = self.base._fingerprint(coords)
        self.entries[index] = {"coords": coords.copy(), "contacts": list(contacts), "side": side, "file": file}
        self.fingerprints[index] = fingerprint
        self._fingerprint_buckets[self._bucket(fingerprint)].append(index)


class OrientationOrbit:
    """Bounded strict stabilizer of a fixed target and labeled contact graph.

    Coordinates are compared before constructing/screening a pose. Molecular
    permutations come from the existing graph engine, with the anchor fixed.
    Missing graph evidence uses identity only; archive exhaustion keeps poses.
    """
    def __init__(self, molecule, symmetry, target, contacts, anchor, normal, work, limit=512):
        self.entries, self.actions = [], []
        self.limit, self.work, self.tolerance = limit, work, 1e-7
        matcher = ContactEquivalence(symmetry.slab, molecule, self.tolerance,
                                     approximate=True, substrate_symmetry=symmetry)
        target = np.asarray(target)
        for rotation, translation in symmetry.operations:
            if not np.allclose(rotation @ normal, normal, atol=1e-7):
                continue
            distance, shift = symmetry.lattice.get_distance_and_image(
                symmetry.lattice.get_fractional_coords(target),
                symmetry.lattice.get_fractional_coords(target @ rotation.T + translation))
            if distance > 1e-7:
                continue
            for permutation in matcher.permutations:
                if permutation[anchor] == anchor and matcher._contact_match(
                        contacts, contacts, permutation, rotation, translation, np.asarray(shift), tolerance=1e-7):
                    self.actions.append((rotation, list(permutation)))
        work["stabilizer_actions_max"] = max(work.get("stabilizer_actions_max", 0), len(self.actions))

    def redundant(self, relative):
        self.work["proposed"] = self.work.get("proposed", 0) + 1
        self.last_match = None
        for action_index, (rotation, permutation) in enumerate(self.actions):
            transformed = (relative @ rotation.T)[permutation]
            for index, old in enumerate(self.entries):
                maximum = float(np.max(np.linalg.norm(old-transformed, axis=1)))
                if maximum <= self.tolerance:
                    self.last_match = {"representative_index": index, "action_index": action_index,
                                       "max_displacement_A": maximum, "tolerance_A": self.tolerance}
                    self.work["omitted"] = self.work.get("omitted", 0) + 1
                    return True
        if len(self.entries) < self.limit:
            self.entries.append(relative.copy())
        else:
            self.work["archive_limit_retained"] = self.work.get("archive_limit_retained", 0) + 1
        return False


class StructuralNovelty:
    """Bounded, geometry-only feedback; never a filter or energy surrogate.

    A fixed-slab symmetry/graph/image-aware neighbour gets zero credit.
    A new geometry within an existing contact topology gets half credit;
    a new topology gets one. These experimental levels are not calibrated
    scientific value. Exhausting the archive gives unknown/zero credit,
    without deleting the candidate or modifying strict equivalence.
    """

    VERSION = "structural-interface-novelty-1"

    def __init__(self, slab, molecule, *, tolerance=.35, limit=512):
        self.equivalence = ContactEquivalence(slab, molecule, tolerance,
                                             approximate=True, slab_tolerance=1e-5)
        self.limit = limit
        self.observations = 0

    def _same_topology(self, contacts, side):
        eq = self.equivalence
        cell = eq.base.slab.lattice
        for old in eq.entries:
            if old["side"] != side or len(old["contacts"]) != len(contacts):
                continue
            if not contacts:
                return True
            edge = contacts[0]
            point = eq.base.slab[int(edge["surface_index"])].coords + np.asarray(edge.get("image", (0, 0, 0))) @ cell.matrix
            for rotation, translation in eq.operations:
                transformed = cell.get_fractional_coords(point @ rotation.T + translation)
                for target in old["contacts"]:
                    target_point = eq.base.slab[int(target["surface_index"])].coords + np.asarray(target.get("image", (0, 0, 0))) @ cell.matrix
                    _, shift = cell.get_distance_and_image(cell.get_fractional_coords(target_point), transformed)
                    for permutation in eq.permutations:
                        if eq._contact_match(contacts, old["contacts"], permutation, rotation, translation,
                                             np.asarray(shift), tolerance=1e-5):
                            return True
        return False

    def observe(self, coords, contacts=(), *, side="top", candidate_id=None):
        self.observations += 1
        eq = self.equivalence
        match = eq.match_or_add(coords, contacts, side=side, add=False)
        if match is not None:
            return {"policy": self.VERSION, "credit": 0., "level": "near_existing_interface",
                    "representative_candidate_id": match["file"], "match": match}
        if len(eq.entries) >= self.limit:
            return {"policy": self.VERSION, "credit": 0., "level": "archive_limit_unknown"}
        same = self._same_topology(contacts, side)
        eq.match_or_add(coords, contacts, side=side, file=candidate_id)
        return {"policy": self.VERSION, "credit": .5 if same else 1.,
                "level": "new_interface_geometry" if same else "new_contact_topology"}

    def summary(self):
        return {"policy": self.VERSION, "archive_limit": self.limit,
                "archive_size": len(self.equivalence.entries), "observations": self.observations,
                "maximum_displacement_A": self.equivalence.tolerance, "slab_symmetry_tolerance_A": 1e-5,
                "levels": {"near_existing_interface": 0., "new_interface_geometry": .5, "new_contact_topology": 1.},
                "energy_signal_used": False, "SOAP_signal_used": False, "used_to_delete_candidates": False}


class StratifiedStructuralNovelty(StructuralNovelty):
    """Bounded topology partitions with replacement rather than zero-credit saturation.

    Evict from the largest contact family, then its least recently seen
    representative. A bounded topology history survives geometry eviction.
    Forgotten geometries may earn credit again: this is finite-memory search
    feedback, never strict deduplication or a complete coverage estimate.
    """

    VERSION = "stratified-structural-archive-1"

    def __init__(self, slab, molecule, *, tolerance=.35, limit=512):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("分层新颖性档案容量必须为正整数。")
        super().__init__(slab, molecule, tolerance=tolerance, limit=limit)
        self.partitions = defaultdict(set)
        self._entry_partition, self._last_seen = [], []
        self._history, self._key_cache = OrderedDict(), OrderedDict()
        self.replacements = self.history_evictions = 0

    def _remember(self, key):
        self._history.pop(key, None)
        self._history[key] = None
        if len(self._history) > 4 * self.limit:
            self._history.popitem(last=False)
            self.history_evictions += 1

    def _topology_key(self, contacts, side):
        eq, slab = self.equivalence, self.equivalence.base.slab
        if not contacts:
            return f"{side}:no_expected_contacts"
        fields = ("molecule_index", "surface_index", "image", "contact_type", "contact_class",
                  "donor_index", "surface_donor_index", "surface_donor_image")
        cache = json.dumps([side, [{k: edge.get(k) for k in fields} for edge in contacts]], sort_keys=True)
        if cache in self._key_cache:
            self._key_cache.move_to_end(cache)
            return self._key_cache[cache]
        cell = slab.lattice
        points = np.array([slab[int(edge["surface_index"])].coords +
            np.asarray(edge.get("image", (0, 0, 0))) @ cell.matrix for edge in contacts])
        best = None
        def coordinate_key(point):
            rounded = np.round(point, 4)
            rounded[np.abs(rounded) < .00005] = 0.
            return rounded.tolist()
        for rotation, translation in eq.operations:
            transformed = points @ rotation.T + translation
            # One coherent cell shift for every endpoint and donor.
            shift = -np.floor(np.round(cell.get_fractional_coords(transformed).mean(axis=0), 5)) @ cell.matrix
            transformed += shift
            for permutation in eq.permutations:
                inverse = {int(value): i for i, value in enumerate(permutation)}
                rows = []
                for point, edge in zip(transformed, contacts, strict=True):
                    donor = None
                    if edge.get("surface_donor_index") is not None:
                        atom = slab[int(edge["surface_donor_index"])]
                        position = atom.coords + np.asarray(edge.get("surface_donor_image", (0, 0, 0))) @ cell.matrix
                        donor = [str(atom.specie), coordinate_key(position @ rotation.T + translation + shift)]
                    rows.append([inverse[int(edge["molecule_index"])], str(slab[int(edge["surface_index"])].specie),
                        edge.get("contact_type"), edge.get("contact_class", "chemical"), coordinate_key(point),
                        inverse[int(edge["donor_index"])] if edge.get("donor_index") is not None else None, donor])
                serialized = json.dumps([side, sorted(json.dumps(r, sort_keys=True) for r in rows)], sort_keys=True)
                best = serialized if best is None else min(best, serialized)
        key = hashlib.sha256(best.encode("utf-8")).hexdigest()
        self._key_cache[cache] = key
        if len(self._key_cache) > 4 * self.limit:
            self._key_cache.popitem(last=False)
        return key

    def observe(self, coords, contacts=(), *, side="top", candidate_id=None):
        self.observations += 1
        eq = self.equivalence
        match = eq.match_or_add(coords, contacts, side=side, add=False)
        if match is not None:
            index = match["index"]
            self._last_seen[index] = self.observations
            self._remember(self._entry_partition[index])
            return {"policy": self.VERSION, "credit": 0., "level": "near_existing_interface",
                    "representative_candidate_id": match["file"], "match": match}
        key = self._topology_key(contacts, side)
        seen = key in self._history or key in self.partitions
        self._remember(key)
        replacement = None
        if len(eq.entries) < self.limit:
            index = len(eq.entries)
            eq.match_or_add(coords, contacts, side=side, file=candidate_id)
            self._entry_partition.append(key)
            self._last_seen.append(self.observations)
        else:
            family = min(self.partitions, key=lambda p: (-len(self.partitions[p]),
                min(self._last_seen[i] for i in self.partitions[p]), p))
            index = min(self.partitions[family], key=lambda i: (self._last_seen[i], i))
            replacement = eq.entries[index]["file"]
            self.partitions[family].remove(index)
            if not self.partitions[family]:
                del self.partitions[family]
            eq.replace(index, coords, contacts, side=side, file=candidate_id)
            self._entry_partition[index] = key
            self._last_seen[index] = self.observations
            self.replacements += 1
        self.partitions[key].add(index)
        return {"policy": self.VERSION, "credit": .5 if seen else 1.,
                "level": "new_interface_geometry" if seen else "new_contact_topology",
                "topology_partition": key, "replaced_candidate_id": replacement,
                "geometry_memory_is_bounded": True}

    def summary(self):
        return {**super().summary(), "policy": self.VERSION, "replacements": self.replacements,
                "partition_sizes": sorted(len(v) for v in self.partitions.values()),
                "topology_history_size": len(self._history), "topology_history_limit": 4 * self.limit,
                "topology_history_evictions": self.history_evictions,
                "topology_coordinate_rounding_A": .0001,
                "replacement_policy": "largest_partition_then_least_recent_representative",
                "forgotten_geometry_may_reearn_credit": True, "complete_coverage_estimated": False}
