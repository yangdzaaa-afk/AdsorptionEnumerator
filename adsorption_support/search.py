"""Seeded, identity-preserving local mutations for bounded model feedback."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from .flexible import rotatable_groups


def mutate_candidate(parent, graph, rng, candidate_id, round_index):
    coords = np.array(parent["coords"], dtype=float, copy=True)
    torsions = []
    for first, second, moving in rotatable_groups(graph):
        angle = float(rng.uniform(-np.pi / 3, np.pi / 3))
        axis = coords[second] - coords[first]
        axis /= np.linalg.norm(axis)
        origin = coords[first].copy()
        coords[list(moving)] = (coords[list(moving)] - origin) @ Rotation.from_rotvec(angle * axis).as_matrix().T + origin
        torsions.append({"bond": [first, second], "moving_atoms": list(moving), "angle_radians": angle})
    rotation = Rotation.from_rotvec(rng.normal(0., .12, 3)).as_matrix()
    shift = rng.normal(0., .15, 3)
    pivot = coords.mean(axis=0)
    coords = (coords - pivot) @ rotation.T + pivot + shift
    result = deepcopy(parent)
    result.update(coords=coords.tolist(), candidate_id=candidate_id,
                  parent_candidate_id=parent["candidate_id"], adaptive_round=round_index,
                  mutation={"torsions": torsions, "pivot": pivot.tolist(),
                            "rotation_matrix": rotation.tolist(), "translation": shift.tolist(),
                            "method": "seeded_internal_torsion_and_rigid_perturbation"})
    result.pop("orientation", None)
    return result
