"""Experimental rigid CO proposals. Only initial geometry enters local inference.

The compact response coefficients are derived by tools/fit_pose_response.py.
No candidate in the original run is edited or selected by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from ase.data import atomic_numbers
from ase.geometry import find_mic
import numpy as np
from scipy.spatial.distance import cdist

from .contact_distances import distance_prior
from .geometry import SamplingOptions
from .screening import ContactScreen


VERSION = "co-local-pose-1.1"
METALS = frozenset("Cr Mn Fe Co Ni Cu Mo Tc Ru Rh Pd Ag W Re Os Ir Pt Au".split())
ACTIONS = ("translation", "rotation", "joint")
REFERENCE = Path(__file__).with_name("reference_data") / "co_pose_response.json"
NEIGHBORS = 12
SUPPORT_RADIUS = 3.


@dataclass(frozen=True)
class Environment:
    pos: np.ndarray
    n: np.ndarray
    scalar: np.ndarray
    basis: np.ndarray
    contacts: tuple
    metal: str
    nearest: float
    surface_cn: float


def norm(a):
    return np.linalg.norm(a, axis=-1)


def unit(a):
    return a / np.maximum(norm(a)[..., None], 1e-12)


def angle(a, b):
    return np.rad2deg(np.arctan2(norm(np.cross(a, b)), (a * b).sum(axis=-1)))


def rms(delta):
    return np.sqrt(np.mean(norm(delta)**2, axis=-1))


def image_vectors(vec, cell):
    return find_mic(vec, cell, pbc=(True, True, False))[0]


def _sphere(sites, center, cell):
    """All actual partners, including every periodic image for small oblique cells."""
    inv = np.linalg.inv(cell)
    frac = (sites - center) @ inv
    origin = -np.rint(frac).astype(int)
    origin[:, 2] = 0
    cap = np.floor(4.5 * norm(inv.T[:2]) + .5 + 1e-9)
    if (2 * cap + 1).prod() * len(sites) > 2_000_000:
        raise ValueError("晶胞过于倾斜或原子过多，超出 CO 局部分析范围。")
    a, b = cap.astype(int)
    ij = np.mgrid[-a:a+1, -b:b+1].reshape(2, -1).T
    offsets = origin[:, None, :] + np.column_stack((ij, np.zeros(len(ij), dtype=int)))
    vec = (frac[:, None, :] + offsets) @ cell
    i, j = np.nonzero(norm(vec) <= 4.5)
    return vec[i, j], i, offsets[i, j]


def _shell(sites, carbon, cell):
    v, indices, offsets = _sphere(sites, carbon, cell)
    d = norm(v)
    if not len(d) or d.min() >= 4.35 or d.min() < 1e-8:
        raise ValueError("C 远离或重合于表面，无法判断近邻。")
    hits = np.flatnonzero(d <= d.min() + .15 + 1e-9)
    keys = tuple(sorted((int(indices[i]), *offsets[i].tolist()) for i in hits))
    return v, keys


def _metal_coordination(sites, cell, keys):
    # The first metal-metal shell of each C partner, counting its periodic copies.
    counts = []
    for i, *_ in keys:
        vectors, _, _ = _sphere(sites, sites[i], cell)
        d = norm(vectors)
        d = d[d > 1e-6]
        if not len(d) or d.min() * 1.18 > 4.5:
            raise ValueError("表面金属近邻不足，无法估计局部配位。")
        counts.append(np.count_nonzero(d <= d.min() * 1.18 + 1e-9))
    return np.asarray(counts)


def features(metal, initial, cell):
    """Surface-normal and tangent vectors rotate with the input, scalars do not."""
    if metal not in METALS:
        raise ValueError("CO 位姿对照仅支持参考集覆盖的 18 种纯金属表面。")
    v, keys = _shell(initial[:-2], initial[-2], cell)
    d = norm(v)
    n = unit(np.cross(cell[0], cell[1]))
    if np.dot(n, initial[-2] - initial[:-2].mean(axis=0)) < 0:
        n = -n
    bond = image_vectors(initial[-1] - initial[-2], cell)
    u = unit(bond)
    pos = np.stack([initial[-2], initial[-2] + bond])

    def tangent(a):
        return a - (a @ n) * n

    # The tangent basis vanishes continuously at exact in-plane symmetry.
    def direction(a):
        t = tangent(a)
        return t / np.sqrt(.04 + t @ t)

    z = atomic_numbers[metal]
    start = next(i for i in (75, 43, 25) if z >= i-1)
    group = z - start + 7
    period = {25: 4, 43: 5, 75: 6}[start]
    radius = distance_prior("C", {"element": metal}, {}, 1.)["target_distance"]
    scalar = [group / 2., period / 1.5, radius / .18, d.min() / .25,
              norm(bond) / .04, (u @ n) / .2]
    basis = [n, direction(u)]
    first = d <= d.min() + .15 + 1e-9
    heights = -v @ n
    scalar += [first.sum() / 1.5, heights[first].mean() / .4, heights[first].std() / .3]
    cutoff = .5 + .5 * np.cos(np.pi * d / 4.5)
    for width in (.16, .5, 1.):
        w = np.exp(-(d - d.min()) / width) * cutoff
        scalar.append(w.sum() / 2.)
        w /= w.sum()
        basis.append(direction(w @ unit(v)))
        basis.append(direction((w * (unit(v) @ u)) @ unit(v)))

    # Additional invariants distinguish a symmetric bridge from a stepped edge,
    # and hollow sites of equal multiplicity over differently coordinated metals.
    counts = _metal_coordination(initial[:-2], cell, keys)
    rays = unit(v[first])
    planar = rays - np.outer(rays @ n, n)
    tensor = planar.T @ planar / len(rays)
    anisotropy = np.sqrt(max(0., 2 * np.sum(tensor**2) - np.trace(tensor)**2))
    scalar += [counts.mean() / 3., counts.std() / 2.,
               norm(planar.mean(axis=0)) / .4, anisotropy / .5]
    return Environment(pos, n, np.asarray(scalar), np.array(basis).T, keys,
                       metal, float(d.min()), float(counts.mean()))


def distances(x, y, *, adaptive=True):
    """Squared effective kernel distance. Mixed RBF and local specialists."""
    if not adaptive:
        return cdist(x[:, :12], y[:, :12], metric="sqeuclidean")
    shared = cdist(x, y, metric="sqeuclidean")
    same_coord = np.isclose(x[:, None, 6], y[None, :, 6])
    same_family = x[:, None, 0] == y[None, :, 0]
    return shared - 2 * np.log(.50 + .35 * same_coord + .15 * same_family)


def decompose(pred, bond):
    """Batch of (sample, action, atom, xyz) offsets. Rotation fixes the midpoint."""
    half = bond / 2.
    proposed = half + pred[:, :, 1]
    # Keep input bond length. The singular zero-vector proposal leads to no turn.
    v = np.where((norm(proposed) < 1e-10)[:, None], half, unit(proposed) * norm(half)[:, None])
    rotation = np.stack((half - v, v - half), axis=1)
    translation = np.repeat(pred[:, None, :, 0], 2, axis=1)
    return np.stack((translation, rotation, translation + rotation), axis=1)


def _guard(screen, env, delta, shift, turn):
    if not np.isfinite(delta).all():
        return "位移无效"
    if shift > .25 + 1e-10:
        return "平移超限"
    if turn > 15. + 1e-9:
        return "转角超限"
    trial = env.pos + delta
    if (trial[1] - trial[0]) @ env.n <= 0:
        return "C 端朝向改变"
    slab = screen.slab
    try:
        _, contacts = _shell(slab.cart_coords, trial[0], slab.lattice.matrix)
    except ValueError:
        return "近邻缺失"
    if contacts != env.contacts:
        return "伙伴或镜像变化"
    reason = screen.evaluate(trial, ["C", "O"], [])[0]
    return f"几何拒绝（{reason}）" if reason else ""


def support_veto(supported, gain, votes):
    """Shared evidence gate for independent and action-restricted comparisons."""
    if not supported:
        return "相近环境不足"
    if gain < .01:
        return "预计收益不足"
    if votes < 8:
        return "邻例支持不足"
    return ""


def coordination_review(scalar, reference, suggestion):
    """Separate workbench caution, using initial features only, never fitted labels.

    These are marginal bounds, not proof of a specific defect or facet. The
    original model suggestion remains available for frozen comparisons.
    """
    # Reverse the scaling of contact count and the two coordination moments
    # from features(). Use only rows from the same C contact multiplicity.
    same = reference[np.isclose(reference[:, 6], scalar[6], rtol=0, atol=1e-10)]
    moments = scalar[12:14] * [3., 2.]
    bounds = None
    within = False
    if len(same):
        peers = same[:, 12:14] * [3., 2.]
        low, high = peers.min(axis=0), peers.max(axis=0)
        within = bool(np.all((low - 1e-10 <= moments) & (moments <= high + 1e-10)))
        bounds = {"mean": [float(low[0]), float(high[0])], "std": [float(low[1]), float(high[1])]}
    return dict(version="co-coordination-review-1", references=len(same), bounds=bounds,
                mean=float(moments[0]), std=float(moments[1]), within_bounds=within,
                model_suggestion=suggestion, review_suggestion=suggestion if within else "original")


def assess(slab, env, offsets, gains, votes, support_distance, support_count=NEIGHBORS):
    """Gate each complete geometry independently. Never clip or combine decisions."""
    screen = ContactScreen(slab, SamplingOptions())
    bond = env.pos[1] - env.pos[0]
    supported = bool(support_count == NEIGHBORS and support_distance <= SUPPORT_RADIUS)
    variants, eligible = {}, {}
    distinct = [np.zeros_like(env.pos)]
    for key, delta, gain, count in zip(ACTIONS, offsets, gains, votes, strict=True):
        shift = float(norm(delta.mean(axis=0)))
        turn = float(angle(bond, bond + delta[1] - delta[0]))
        reason = _guard(screen, env, delta, shift, turn)
        duplicate = not reason and np.min(rms(delta - distinct)) <= 1e-6
        if duplicate:
            reason = "与原位或其他版本重合"
        allowed = not reason
        if allowed:
            distinct.append(delta)
            reason = support_veto(supported, gain, count)
            if not reason:
                eligible[key] = float(gain)
                reason = "通过建议条件"
        variants[key] = dict(delta=delta.tolist(), shift=shift, angle=turn,
                             allowed=allowed, duplicate=bool(duplicate), reason=reason,
                             gain=float(gain) if support_count else None, votes=int(count))
    suggestion = "original"
    if eligible:
        best = max(eligible, key=eligible.get)
        suggestion = best
        if best == "joint" and len(eligible) > 1:
            simpler = max((k for k in eligible if k != best), key=eligible.get)
            if eligible[best] - eligible[simpler] <= .001:
                suggestion = simpler

    environment = dict(metal=env.metal, coordination=len(env.contacts), nearest=env.nearest,
                       surface_cn=env.surface_cn, tilt=float(angle(bond, env.n)),
                       partners=[list(k) for k in env.contacts], supported=supported, support_count=support_count,
                       support_distance=float(support_distance) if np.isfinite(support_distance) else None)
    return dict(version=VERSION, environment=environment, suggestion=suggestion, variants=variants)


def evidence(d2, gains, matching):
    """Only same-coordination references inside the radius can vote."""
    pool = np.flatnonzero(matching & (d2 <= SUPPORT_RADIUS**2))
    near = pool[np.argsort(d2[pool], kind="stable")[:NEIGHBORS]]
    support_distance = np.sqrt(d2[matching].min(initial=np.inf))
    mean = gains[near].mean(axis=0) if len(near) else np.zeros(len(ACTIONS))
    return mean, (gains[near] > 1e-8).sum(axis=0), support_distance, len(near)


@lru_cache(maxsize=1)
def _response():
    content = REFERENCE.read_bytes()
    data = json.loads(content)
    x, coeff, gains = (np.asarray(data[key], dtype=float) for key in ("features", "response", "gains"))
    if (data["version"] != VERSION or len(x) < NEIGHBORS or x.shape != (len(x), 16)
            or coeff.shape != (len(x), 8, 2) or gains.shape != (len(x), 3)
            or not all(np.isfinite(a).all() for a in (x, coeff, gains))):
        raise ValueError("CO 位姿参数缺失或不匹配。")
    return x, coeff, gains, hashlib.sha256(content).hexdigest()


def predict_pose(slab, co):
    """Read only a pure slab and Cartesian C, O. Offsets apply to the original images."""
    co = np.asarray(co, dtype=float)
    if (co.shape != (2, 3) or not np.isfinite(co).all() or not slab.is_ordered or not len(slab)
            or len(slab.composition.elements) != 1 or not all(slab.lattice.pbc[:2])):
        raise ValueError("CO 位姿对照需要单个 CO 与面内周期的纯金属基底。")
    cell = slab.lattice.matrix
    if (not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1e-8
            or not np.isfinite(slab.cart_coords).all()):
        raise ValueError("无效基底坐标或晶胞。")
    env = features(slab[0].specie.symbol, np.vstack((slab.cart_coords, co)), cell)
    bond = env.pos[1] - env.pos[0]
    if not .95 < norm(bond) < 1.45 or bond @ env.n <= 0:
        raise ValueError("仅支持 C 端朝向表面且键长在 0.95 至 1.45 Å 内的 CO。")
    x, coeff, gains, digest = _response()
    d2 = distances(env.scalar[None], x)[0]
    raw = env.basis @ np.einsum("i,ijk->jk", np.exp(-.5 * d2), coeff)
    offsets = decompose(raw[None], bond[None])[0]
    result = assess(slab, env, offsets, *evidence(d2, gains, np.isclose(x[:, 6], env.scalar[6])))
    result["coordination_review"] = coordination_review(env.scalar, x, result["suggestion"])
    result["response_sha256"] = digest
    return result
