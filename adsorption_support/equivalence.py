"""Three-level equivalence: strict merge, approximate membership, motif label.

Matching is always referred to the fixed slab. Atom permutations must be
automorphisms of the supplied molecular graph; absent a graph only identity
is used. A bounded automorphism search can miss duplicates but cannot justify
merging chemically different atom assignments.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

from adsorption_support.geometry import SurfaceDeduplicator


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
    def __init__(self, slab, molecule, tolerance=.002, *, approximate=False):
        species = [site.specie.symbol for site in molecule]
        self.base = SurfaceDeduplicator(
            slab, species, tolerance=tolerance,
            slab_tolerance=tolerance if approximate else min(tolerance, 1e-5))
        self.tolerance = tolerance
        self.approximate = approximate
        self.permutations, self.graph_info = graph_permutations(molecule)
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

    def _contact_match(self, new, old, permutation, rotation, translation, image_shift):
        if len(new) != len(old):
            return False
        # permutation maps representative atom i to current atom p[i].
        inverse = {int(value): i for i, value in enumerate(permutation)}
        if not new:
            return True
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
                ti = int(target["surface_index"])
                if str(self.base.slab[j].specie) != str(self.base.slab[ti].specie):
                    continue
                target_position = self.base.slab[ti].coords + np.array(target.get("image", (0, 0, 0))) @ self.base.slab.lattice.matrix
                # The same image shift must apply to the entire contact
                # graph and molecule; never minimize each endpoint alone.
                costs[ni, k] = np.linalg.norm(position - target_position)
        tolerance = max(self.tolerance, self.base.slab_tolerance) + 1e-8
        rows, columns = linear_sum_assignment((costs > tolerance).astype(int))
        return bool(np.all(costs[rows, columns] <= tolerance))

    def match_or_add(self, coords, contacts=(), *, side="top", file=None, add=True):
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
                        if maximum > self.tolerance + 1e-8 or rmsd > self.tolerance:
                            continue
                        if self.approximate and not self._contact_match(
                                contacts, entry["contacts"], permutation, rotation, translation, image_shift):
                            continue
                        self.last_match = {
                            "index": int(index), "file": entry["file"],
                            "max_displacement": maximum, "rmsd": rmsd,
                            "slab_displacement": self.base.operation_residuals[oi],
                            "operation_index": oi, "permutation": list(permutation),
                            "coherent_image_shift": image_shift.tolist(),
                        }
                        return self.last_match
        if not add:
            return None
        self.entries.append({"coords": coords.copy(), "contacts": list(contacts),
                             "side": side, "file": file})
        self.fingerprints.append(fingerprint)
        self._fingerprint_buckets[self._bucket(fingerprint)].append(len(self.entries) - 1)
        return None
