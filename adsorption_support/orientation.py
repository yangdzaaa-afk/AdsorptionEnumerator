"""Replayable proper rigid rotations, independent of Euler-angle conventions."""

from copy import deepcopy
import hashlib
import json
from numbers import Integral

import numpy as np
from scipy import __version__ as scipy_version
from scipy.spatial.transform import Rotation


_SOBOL_BITS = 30
_SAMPLING_SCHEMA = "progressive-orientation-1"


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a nonnegative integer")
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def sampling_seed(identity, site_rank=0):
    """Derive a stable 128-bit seed from a JSON stream identity and site rank."""
    if not isinstance(identity, dict):
        raise TypeError("identity must be a JSON object")
    site_rank = _nonnegative_integer(site_rank, "site_rank")
    payload = json.dumps(
        {"schema": "orientation-sampling-seed-1", "identity": identity, "site_rank": site_rank},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def _shortest_z_rotation(direction):
    """Map +z onto a unit direction, with no independently sampled axial roll."""
    axis = np.array([-direction[1], direction[0], 0.0])
    sine = np.linalg.norm(axis)
    if sine == 0:
        return np.eye(3) if direction[2] >= 0 else np.diag([1.0, -1.0, -1.0])
    angle = np.arctan2(sine, direction[2])
    return Rotation.from_rotvec(axis * (angle / sine)).as_matrix()


def _rotation_from_cube(point, manifold):
    if manifold == "so3":
        # Shoemake's unit-quaternion map, in SciPy's xyzw component order.
        u1, u2, u3 = point
        a, b = np.sqrt(1.0 - u1), np.sqrt(u1)
        quaternion = [a * np.sin(2 * np.pi * u2), a * np.cos(2 * np.pi * u2),
                      b * np.sin(2 * np.pi * u3), b * np.cos(2 * np.pi * u3)]
        return Rotation.from_quat(quaternion).as_matrix()
    z = 1.0 - 2.0 * point[0]
    radius = np.sqrt(max(0.0, 1.0 - z * z))
    azimuth = 2.0 * np.pi * point[1]
    return _shortest_z_rotation([radius * np.cos(azimuth), radius * np.sin(azimuth), z])


def _progressive_rotation_samples(count, seed, manifold):
    if count == 0:
        return
    common = {"schema_version": _SAMPLING_SCHEMA, "manifold": manifold, "seed_hex": hex(seed)}
    if manifold == "identity":
        yield np.eye(3), {**common, "sampler": "identity", "sequence_index": 0}
        return
    from scipy.stats import qmc

    dimension = 3 if manifold == "so3" else 2
    # A private Generator accepts the 128-bit derived seed on SciPy >= 1.11.
    engine = qmc.Sobol(d=dimension, scramble=True, bits=_SOBOL_BITS, seed=np.random.default_rng(seed))
    common.update({
        "sampler": "scipy.stats.qmc.Sobol", "scipy_version": scipy_version,
        "scramble": True, "sobol_bits": _SOBOL_BITS, "balance_scope": "unit_cube_only",
        "rotation_discrepancy_guarantee": False,
        "mapping": "shoemake_xyzw" if manifold == "so3" else "uniform_area_s2_shortest_z_rotation",
        "target_measure": "haar_so3" if manifold == "so3" else "uniform_area_s2",
    })
    if manifold == "sphere":
        common.update({"reference_axis": [0.0, 0.0, 1.0], "axial_roll_sampled": False})
    drawn = emitted = 0
    while emitted < count:
        # Cumulative totals 1, 2, 4, 8, ... keep random_base2's balance contract.
        exponent = 0 if drawn == 0 else drawn.bit_length() - 1
        batch = engine.random_base2(exponent)
        drawn += len(batch)
        for point in batch:
            prefix_length = emitted + 1
            metadata = {
                **common, "sequence_index": emitted, "unit_cube_coordinate": point.tolist(),
                "unit_cube_prefix_length": prefix_length,
                "unit_cube_prefix_power_of_two": prefix_length & (prefix_length - 1) == 0,
            }
            yield _rotation_from_cube(point, manifold), metadata
            emitted += 1
            if emitted == count:
                return


def progressive_rotations(count, seed, *, manifold="so3"):
    """Yield reproducible proper rotations and count-independent replay metadata.

    ``so3`` maps consecutive scrambled Sobol cube points through Shoemake's
    Haar-measure quaternion map. ``sphere`` samples uniform-area directions and
    takes the shortest rotation from +z, without axial roll. ``identity`` yields
    at most one rotation, suitable for a single atom. No initial points are
    skipped or thinned, and no global NumPy random state is used.

    Any requested count is a prefix of the same cube sequence. Sobol balance
    applies to power-of-two cube prefixes; it is not an SO(3) discrepancy bound.
    Replay metadata records the SciPy version because scramble reproducibility
    is not promised across library versions. At most 2**30 Sobol points are
    available per seed; increasing count never changes an earlier sample.
    """
    count = _nonnegative_integer(count, "count")
    seed = _nonnegative_integer(seed, "seed")
    if not isinstance(manifold, str) or manifold not in ("so3", "sphere", "identity"):
        raise ValueError("manifold must be 'so3', 'sphere', or 'identity'")
    if manifold != "identity" and count > 2**_SOBOL_BITS:
        raise ValueError(f"count exceeds the {2**_SOBOL_BITS} point Sobol sequence")
    return _progressive_rotation_samples(count, seed, manifold)


def _reference_axis_rotation(source, target):
    """Return a deterministic shortest proper rotation between unit axes."""
    source, target = np.asarray(source), np.asarray(target)
    cross = np.cross(source, target)
    sine, cosine = np.linalg.norm(cross), np.clip(np.dot(source, target), -1.0, 1.0)
    if sine <= 1e-14:
        if cosine >= 0:
            return np.eye(3)
        transverse = np.eye(3)[np.argmin(np.abs(source))]
        axis = np.cross(source, transverse)
        return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_matrix()
    return Rotation.from_rotvec(np.arctan2(sine, cosine) * cross / sine).as_matrix()


def _positive_reference_axis(axis):
    # Tied largest components are common crystal directions. Choose the first
    # significant component instead, so translation roundoff cannot flip them.
    axis = axis.copy()
    first = np.flatnonzero(np.abs(axis) > 1e-12)[0]
    return axis if axis[first] >= 0 else -axis


def contact_reference_rotations(points, *, anchored=False, linear=False):
    """Offer two geometry reference poses before a caller's progressive stream.

    Matrices act on Cartesian column vectors (row coordinates use ``R.T``).
    The caller supplies selected molecular points and prealigns a linear
    molecule's axis to +z. An anchored input already has its anchor-to-centroid
    reference axis along +z. Translations never enter the returned rotations.
    Planarity uses the maximum SVD-plane deviation of 0.15 Å, matching the
    geometry summary. Free near-linear inputs use that summary's principal-axis
    criterion only to choose references; their coordinates are never straightened.
    These poses convey geometry, not energetic preference.
    """
    try:
        if np.iscomplexobj(points):
            raise ValueError("points must be finite, nonempty N-by-3 Cartesian coordinates")
        coords = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("points must be finite, nonempty N-by-3 Cartesian coordinates") from error
    if coords.ndim != 2 or coords.shape[0] == 0 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        raise ValueError("points must be finite, nonempty N-by-3 Cartesian coordinates")
    if len(coords) == 1:
        return [(np.eye(3), "identity")]
    parallel = Rotation.from_rotvec([0., np.pi / 2, 0.]).as_matrix()
    if linear:
        return [(np.eye(3), "axis_normal"), (parallel, "axis_parallel")]
    centered = coords - coords.mean(axis=0)
    _, singular, vectors = np.linalg.svd(centered, full_matrices=True)
    normal = _positive_reference_axis(vectors[-1])
    planar = np.max(np.abs(centered @ normal)) <= 0.15
    if anchored:
        second = _reference_axis_rotation(normal, [0., 0., 1.]) if planar else parallel
        return [(np.eye(3), "anchor_axis_normal"),
                (second, "plane_parallel" if planar else "anchor_axis_parallel")]
    near_linear = len(singular) < 2 or singular[1] < max(1e-5, singular[0] * .05)
    plane_references = planar and not near_linear
    axis = normal if plane_references else _positive_reference_axis(vectors[0])
    return [(_reference_axis_rotation(axis, [0., 0., 1.]), "flat" if plane_references else "principal_axis_normal"),
            (_reference_axis_rotation(axis, [1., 0., 0.]), "upright" if plane_references else "principal_axis_parallel")]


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
