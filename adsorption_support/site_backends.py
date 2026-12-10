"""Union of periodic geometric proposals with coherent atom/image endpoints."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ase.geometry import minkowski_reduce
import numpy as np
from scipy.spatial import ConvexHull, QhullError, Voronoi, cKDTree

from .geometry import surface_frame, unwrap_slab
from .site_identity import topology_key  # noqa: F401 -- public compatibility export
from .sites import (_budget_features, _hollow_kind, _nearest_scale,
                    _stacking_environment, _unit, enumerate_periodic_sites)


SITE_BACKENDS_VERSION = "periodic-site-union-1.1"


def _worker(request, *, python=None, cancel_event=None, timeout=120):
    environment = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    root = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = root + os.pathsep + environment.get("PYTHONPATH", "")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        environment.setdefault(variable, "1")
    process = subprocess.Popen([python or sys.executable, "-B", "-m", "adsorption_support.site_worker"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", env=environment)
    start, payload = time.monotonic(), json.dumps(request, allow_nan=False)
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("CatKit 位点识别已取消。")
            if time.monotonic() - start > timeout:
                raise ValueError("CatKit 位点识别超过时间预算。")
            try:
                output, diagnostics = process.communicate(payload, timeout=.2)
                break
            except subprocess.TimeoutExpired:
                payload = None
        try:
            result = json.loads(output)
        except (ValueError, TypeError) as error:
            raise ValueError(f"CatKit 后端未返回有效数据：{diagnostics[-2000:]}") from error
        if process.returncode or not result.get("ok"):
            raise ValueError(f"CatKit 后端失败：{result.get('error', diagnostics[-2000:])}")
        return result
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


class _Context:
    def __init__(self, slab, native, sides=None):
        self.original = slab
        self.slab = unwrap_slab(slab)
        self.normal, self.frame = surface_frame(self.slab)
        self.cell = slab.lattice.matrix
        self.reduced, self.reduction = minkowski_reduce(self.cell, pbc=(True, True, False))
        self.reduced = np.asarray(self.reduced)
        self.reduction = np.asarray(self.reduction, dtype=int)
        self.inverse = np.linalg.inv(self.reduced)
        unwrapped = np.rint(self.slab.frac_coords - slab.frac_coords).astype(int)
        base = np.zeros((len(slab), 3), dtype=int)
        base[:, :2] = -np.floor(self.slab.cart_coords @ self.inverse[:, :2] + 1e-8).astype(int)
        self.base_images = unwrapped + base @ self.reduction
        self.centers = slab.cart_coords + self.base_images @ self.cell
        self.exposed = {side: sorted({i for site in native if site["side"] == side
                                     for i in site["exposed_surface_indices"]})
                        for side in (sides or {site["side"] for site in native})}
        self.cloud_atoms = self.cloud_records(range(len(slab)), 2)
        self.cloud = np.asarray([atom["coordinate"] for atom in self.cloud_atoms])
        self.tree = cKDTree(self.cloud)
        scales = _nearest_scale(self.cloud, self.centers)
        self.scale = float(np.median(scales))
        self.coordination = [len(self.tree.query_ball_point(center, 1.25 * scale)) - 1
                             for center, scale in zip(self.centers, scales, strict=True)]

    def cloud_records(self, indices, extent):
        records = []
        for x, y in product(range(-extent, extent + 1), repeat=2):
            shift = np.array([x, y, 0]) @ self.reduction
            for index in indices:
                image = self.base_images[index] + shift
                records.append({"index": int(index), "image": image.tolist(),
                                "coordinate": self.original[index].coords + image @ self.cell,
                                "element": self.original[index].specie.symbol})
        return records

    def central(self, coordinate):
        fractional = np.asarray(coordinate) @ self.inverse
        return bool(np.all(fractional[:2] >= -1e-7) and np.all(fractional[:2] < 1 - 1e-7))

    def record(self, coordinate, atoms, side, source, *, direction=None):
        coordinate = np.asarray(coordinate, dtype=float)
        outward = self.normal if side == "top" else -self.normal
        kind = "ontop" if len(atoms) == 1 else "bridge" if len(atoms) == 2 else "hollow"
        fractional = self.original.lattice.get_fractional_coords(coordinate)
        shift = np.r_[np.floor(fractional[:2] + 1e-8).astype(int), 0]
        coordinate = coordinate - shift @ self.cell
        endpoints = [{**a, "image": (np.asarray(a["image"]) - shift).tolist(),
                      "coordinate": np.asarray(a["coordinate"]) - shift @ self.cell} for a in atoms]
        if direction is None and len(endpoints) >= 3:
            positions = np.asarray([a["coordinate"] for a in endpoints])
            _, _, axes = np.linalg.svd(positions - positions.mean(axis=0), full_matrices=False)
            direction = axes[-1]
        direction = _unit(outward if direction is None else direction)
        if direction @ outward < 0:
            direction = -direction
        descriptor = coordinate - np.r_[np.floor((coordinate @ self.inverse)[:2] + 1e-8), 0] @ self.reduced
        hollow = _hollow_kind(len(atoms)) if kind == "hollow" else None
        flags = (["nonplanar_or_step_patch"] if np.ptp([np.dot(a["coordinate"], outward) for a in endpoints]) > .25 * self.scale else [])
        features = _budget_features(descriptor, endpoints, outward, self.scale, self.cloud,
                                    self.cloud_atoms, self.tree, kind=kind, face=side,
                                    hollow_kind=hollow, flags=flags, coordination=self.coordination)
        return {"site_type": kind, "site_index": 0, "coordinate": coordinate,
                "side": side, "surface_atoms": endpoints, "normals": [direction],
                "normal_labels": [f"{side}_patch"], "area": 0., "flags": flags,
                "hollow_kind": hollow,
                "environment": f"side={side};" + _stacking_environment(
                    descriptor, endpoints, outward, self.scale, self.cloud, self.cloud_atoms, self.tree),
                "budget_features": features,
                "budget_group": json.dumps(features, sort_keys=True, separators=(",", ":")),
                "exposed_surface_indices": self.exposed[side],
                "coverage": "finite_periodic_geometric_heuristic", "sources": [source]}


def _voronoi(context, side, extent):
    atoms = context.cloud_records(context.exposed[side], extent)
    outward = context.normal if side == "top" else -context.normal
    # Coincident projections use the outermost atom; side walls remain in the
    # native 3-D patch backend instead of being flattened into fictitious holes.
    unique = {}
    for atom in sorted(atoms, key=lambda a: -np.dot(a["coordinate"], outward)):
        key = tuple(np.round(atom["coordinate"] @ context.frame[:, :2], 7))
        unique.setdefault(key, atom)
    atoms = list(unique.values())
    xy = np.asarray([a["coordinate"] @ context.frame[:, :2] for a in atoms])
    try:
        diagram = Voronoi(xy)
    except QhullError as error:
        raise ValueError("周期 Voronoi 表面点集退化，无法构造有限平面分区。") from error
    result, adjacency = [], defaultdict(set)
    for edge, vertices in zip(diagram.ridge_points, diagram.ridge_vertices, strict=True):
        for vertex in vertices:
            if vertex >= 0:
                adjacency[vertex].update(int(i) for i in edge)
        endpoints = [atoms[int(i)] for i in edge]
        center = np.mean([a["coordinate"] for a in endpoints], axis=0)
        if context.central(center):
            result.append(context.record(center, endpoints, side, "voronoi"))
    for vertex, indices in adjacency.items():
        endpoints = [atoms[i] for i in sorted(indices)]
        center = diagram.vertices[vertex] @ context.frame[:, :2].T
        center += np.mean([np.dot(a["coordinate"], context.normal) for a in endpoints]) * context.normal
        if len(endpoints) >= 3 and context.central(center):
            result.append(context.record(center, endpoints, side, "voronoi"))
    return result


def _signature(records):
    return sorted((topology_key(s), tuple(np.round(s["coordinate"], 6))) for s in records)


def _catkit(context, side, *, python=None, path=None, cancel_event=None):
    frame = context.frame.copy()
    if side == "bottom":
        frame[:, 1:] *= -1
    response = _worker({"positions": (context.centers @ frame).tolist(),
                        "cell": (context.reduced @ frame).tolist(),
                        "symbols": [s.specie.symbol for s in context.slab],
                        "surface_indices": context.exposed[side], "catkit_path": path},
                       python=python, cancel_event=cancel_event)
    result = []
    for proposal in response["sites"]:
        endpoints = []
        for atom in proposal["endpoints"]:
            index = int(atom["index"])
            point = np.asarray(atom["coordinate"]) @ frame.T
            fractional = context.original.lattice.get_fractional_coords(point - context.original[index].coords)
            image = np.rint(fractional).astype(int)
            if np.linalg.norm((fractional - image) @ context.cell) > 1e-5:
                raise ValueError("CatKit 端点无法映射回原始原子与整数周期镜像。")
            endpoints.append({"index": index, "coordinate": point, "image": image.tolist(),
                              "element": context.original[index].specie.symbol})
        result.append(context.record(np.asarray(proposal["coordinate"]) @ frame.T, endpoints, side,
                                     "catkit", direction=np.asarray(proposal["normal"]) @ frame.T))
    return result, {k: v for k, v in response.items() if k != "sites"}


def merge_sites(slab, records, tolerance=1e-5):
    """Merge only coincident proposals with identical coherent topology."""
    result, groups = [], defaultdict(list)
    for value in records:
        site = deepcopy(value)
        key = topology_key(site)
        for prior in groups[key]:
            distance = slab.lattice.get_distance_and_image(
                slab.lattice.get_fractional_coords(prior["coordinate"]),
                slab.lattice.get_fractional_coords(site["coordinate"]),
                jimage=None)[0]
            if distance <= tolerance:
                prior["sources"] = sorted(set(prior["sources"]) | set(site["sources"]))
                for normal, label in zip(site["normals"], site["normal_labels"], strict=True):
                    if not any(np.dot(normal, n) > .999 for n in prior["normals"]):
                        prior["normals"].append(normal)
                        prior["normal_labels"].append(label)
                break
        else:
            groups[key].append(site)
            result.append(site)
    counts = Counter()
    for site in result:
        counts[site["site_type"]] += 1
        site["site_index"] = counts[site["site_type"]]
    return result


def _tessellation_artifact(proposal, polygons):
    """Do not reintroduce diagonals/triangles inside a real co-circular hole."""
    if proposal["site_type"] not in {"bridge", "hollow"}:
        return False
    endpoints = proposal["surface_atoms"]
    for polygon in polygons:
        if polygon["side"] != proposal["side"] or len(endpoints) >= len(polygon["surface_atoms"]):
            continue
        vertices = polygon["surface_atoms"]
        lookup = {(int(a["index"]), tuple(a["image"])): i for i, a in enumerate(vertices)}
        for vertex in vertices:
            if vertex["index"] != endpoints[0]["index"]:
                continue
            shift = np.asarray(vertex["image"]) - endpoints[0]["image"]
            mapped = [lookup.get((int(a["index"]), tuple(np.asarray(a["image"]) + shift))) for a in endpoints]
            if any(index is None for index in mapped):
                continue
            if proposal["site_type"] == "hollow":
                return True
            positions = np.asarray([a["coordinate"] for a in vertices])
            _, _, axes = np.linalg.svd(positions - positions.mean(axis=0), full_matrices=False)
            xy = positions @ axes[:2].T
            boundary = ConvexHull(xy).vertices.tolist()
            first, second = boundary.index(mapped[0]), boundary.index(mapped[1])
            if (first - second) % len(boundary) not in {1, len(boundary) - 1}:
                return True
    return False


def enumerate_joint_sites(slab, site_types=("ontop", "bridge", "hollow"), *,
                          backends=("native", "voronoi", "catkit"), off_symmetry=2,
                          seed=61453, side="top", catkit_python=None, catkit_path=None,
                          cancel_event=None, max_image_extent=4, allow_partial=False):
    backends = tuple(dict.fromkeys(backends))
    if not backends or set(backends) - {"native", "voronoi", "catkit", "pymatgen"}:
        raise ValueError("位点后端必须为 native / voronoi / catkit / pymatgen。")
    if isinstance(max_image_extent, bool) or int(max_image_extent) != max_image_extent or max_image_extent < 2:
        raise ValueError("周期 Voronoi 最大复制范围必须为至少 2 的整数。")
    native_issue = None
    try:
        native = enumerate_periodic_sites(slab, ("ontop", "bridge", "hollow"),
                                          off_symmetry=off_symmetry if "native" in backends else 0,
                                          seed=seed, side=side, cancel_event=cancel_event)
    except InterruptedError:
        raise
    except (ValueError, RuntimeError) as error:
        if not allow_partial or "pymatgen" not in backends:
            raise
        native, native_issue = [], str(error)
    records = [{**s, "sources": ["native"]} for s in native] if "native" in backends else []
    diagnostics = {"version": SITE_BACKENDS_VERSION, "requested": list(backends), "backends": {}}
    if "native" in backends:
        diagnostics["backends"]["native"] = ({"status": "failed", "reason": native_issue, "proposals": 0}
                                              if native_issue else {"status": "completed", "proposals": len(records)})
    if set(backends) - {"native"}:
        context = _Context(slab, native, sides=("top", "bottom") if side == "both" else (side,))
        default_path = Path(__file__).resolve().parents[1] / ".backends" / "catkit"
        path = str(Path(catkit_path).expanduser().resolve()) if catkit_path else (
            str(default_path) if default_path.is_dir() else None)
        for face in context.exposed:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("联合位点枚举已取消。")
            for name in ("pymatgen", "voronoi", "catkit"):
                if name not in backends:
                    continue
                try:
                    if name == "pymatgen":
                        from .pymatgen_sites import enumerate_asf
                        proposals, info = enumerate_asf(context, face, cancel_event=cancel_event)
                    elif name == "catkit":
                        proposals, info = _catkit(context, face, python=catkit_python, path=path,
                                                 cancel_event=cancel_event)
                    else:
                        previous = None
                        for extent in range(1, int(max_image_extent) + 1):
                            if cancel_event is not None and cancel_event.is_set():
                                raise InterruptedError("周期 Voronoi 已取消。")
                            proposals = _voronoi(context, face, extent)
                            signature = _signature(proposals)
                            if signature == previous:
                                break
                            previous = signature
                        else:
                            raise ValueError("周期 Voronoi 在复制预算内未稳定，请增大 max_image_extent。")
                        info = {"image_extent": extent, "stability": "coherent_topology_and_coordinates"}
                    records.extend(proposals)
                    diagnostics["backends"].setdefault(name, {})[face] = {
                        **info, "status": "completed", "proposals": len(proposals)}
                except InterruptedError:
                    raise
                except (ValueError, RuntimeError, ImportError, OSError) as error:
                    if not allow_partial:
                        raise
                    diagnostics["backends"].setdefault(name, {})[face] = {
                        "status": "failed", "reason": f"{type(error).__name__}: {error}", "proposals": 0}
    polygons = [s for s in native if s["site_type"] == "hollow" and len(s["surface_atoms"]) >= 4]
    filtered = [s for s in records if s.get("sources") == ["native"] or not _tessellation_artifact(s, polygons)]
    diagnostics["tessellation_artifacts_removed"] = len(records) - len(filtered)
    records = filtered
    selected = set(site_types) | ({"off_symmetry"} if off_symmetry and "native" in backends else set())
    records = [s for s in records if s["site_type"] in selected]
    sites = merge_sites(slab, records)
    diagnostics.update(proposals=len(records), union_sites=len(sites), merged=len(records) - len(sites),
        surface_selection={name: ("independent_ASF_height" if name == "pymatgen" else "native_exposure")
                           for name in backends})
    return sites, diagnostics
