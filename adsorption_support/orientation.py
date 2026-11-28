"""Replayable proper rigid rotations, independent of Euler-angle conventions."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation


def rigid_orientation(matrix, reference_center, translation, local_frame, *, sampling=None):
    """Record x_out = R @ (x_reference - center) + translation in Cartesian Å."""
    matrix = np.asarray(matrix, dtype=float)
    return {
        "schema_version": "rigid-orientation-1",
        "rotation_matrix_cartesian": matrix.tolist(),
        "quaternion_xyzw": Rotation.from_matrix(matrix).as_quat(canonical=True).tolist(),
        "reference_center": np.asarray(reference_center, dtype=float).tolist(),
        "translation_cartesian": np.asarray(translation, dtype=float).tolist(),
        "local_frame_columns": np.asarray(local_frame, dtype=float).tolist(),
        "convention": "x_out = R @ (x_reference - reference_center) + translation_cartesian",
        "sampling": deepcopy(sampling or {}),
    }


def repaired_orientation(record, matrix, pivot, displacement):
    """Compose the actual repair, retaining the original reference coordinates."""
    if record is None:
        return None
    matrix, pivot, displacement = map(np.asarray, (matrix, pivot, displacement))
    previous = np.asarray(record["rotation_matrix_cartesian"])
    translation = np.asarray(record["translation_cartesian"])
    result = rigid_orientation(
        matrix @ previous, record["reference_center"],
        matrix @ (translation - pivot) + pivot + displacement,
        record["local_frame_columns"], sampling=record.get("sampling"),
    )
    result["repair_applied"] = True
    return result
