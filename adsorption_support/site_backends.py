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

from .geometry import surface_frame, unwrap_slab, boundary_conditions, GeometryLattice
from .site_identity import topology_key
from .sites import (_budget_features, _hollow_kind, _nearest_scale,
                    _stacking_environment, _unit, enumerate_periodic_sites)


SITE_BACKENDS_VERSION = "periodic-site-union-1.1"


def _worker(request, *, python=None, cancel_event=None, timeout=120):
    environment = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    root = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = root + os.pathsep + environment.get("PYTHONPATH", "")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        environment[variable] = "1"
    process = subprocess.Popen([python or sys.executable, "-B", "-m", "adsorption_support.site_worker"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", env=environment)
    start, payload = time.monotonic(), json.dumps(request, allow_nan=False)
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("外部位点识别已取消。")
            if time.monotonic() - start > timeout:
                raise ValueError("外部位点识别超过时间预算。")
            try:
                output, diagnostics = process.communicate(payload, timeout=.2)
                break
            except subprocess.TimeoutExpired:
                payload = None
        try:
            result = json.loads(output)
        except (ValueError, TypeError) as error:
            raise ValueError(f"外部位点后端未返回有效数据：{diagnostics[-2000:]}") from error
        if process.returncode or not result.get("ok"):
            raise ValueError(f"外部位点后端失败：{result.get('error', diagnostics[-2000:])}")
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
        self.pbc = np.asarray(boundary_conditions(slab)["geometry_search_pbc"])
        self.particle = not self.pbc.any()
        self.reduced, self.reduction = minkowski_reduce(self.cell, pbc=self.pbc)
        self.reduced = np.asarray(self.reduced)
        self.reduction = np.asarray(self.reduction, dtype=int)
        self.inverse = np.linalg.inv(self.reduced)
        unwrapped = np.rint(self.slab.frac_coords - slab.frac_coords).astype(int)
        base = np.zeros((len(slab), 3), dtype=int)
        base[:, self.pbc] = -np.floor((self.slab.cart_coords @ self.inverse)[:, self.pbc] + 1e-8).astype(int)
        self.base_images = unwrapped + base @ self.reduction
        self.centers = slab.cart_coords + self.base_images @ self.cell
        self.exposed = {side: sorted({i for site in native if site["side"] == side
                                     for i in site["exposed_surface_indices"]})
                        for side in (("top",) if self.particle else sides or {site["side"] for site in native})}
        self.cloud_atoms = self.cloud_records(range(len(slab)), 2)
        self.cloud = np.asarray([atom["coordinate"] for atom in self.cloud_atoms])
        self.tree = cKDTree(self.cloud)
        scales = _nearest_scale(self.cloud, self.centers)
        self.scale = float(np.median(scales))
        self.coordination = [len(self.tree.query_ball_point(center, 1.25 * scale)) - 1
                             for center, scale in zip(self.centers, scales, strict=True)]

    def cloud_records(self, indices, extent):
        records = []
        for x, y in product(range(-extent, extent + 1) if self.pbc[0] else (0,),
                            range(-extent, extent + 1) if self.pbc[1] else (0,)):
            shift = np.array([x, y, 0]) @ self.reduction
            for index in indices:
                image = self.base_images[index] + shift
                records.append({"index": int(index), "image": image.tolist(),
                                "coordinate": self.original[index].coords + image @ self.cell,
                                "element": self.original[index].specie.symbol})
        return records

    def central(self, coordinate):
        fractional = np.asarray(coordinate) @ self.inverse
        return bool(np.all(fractional[self.pbc] >= -1e-7) and np.all(fractional[self.pbc] < 1 - 1e-7))

    def record(self, coordinate, atoms, side, source, *, direction=None):
        coordinate = np.asarray(coordinate, dtype=float)
        outward = self.normal if side == "top" else -self.normal
        kind = "ontop" if len(atoms) == 1 else "bridge" if len(atoms) == 2 else "hollow"
        fractional = self.original.lattice.get_fractional_coords(coordinate)
        shift = np.where(self.pbc, np.floor(fractional + 1e-8), 0).astype(int)
        coordinate = coordinate - shift @ self.cell
        endpoints = [{**a, "image": (np.asarray(a["image"]) - shift).tolist(),
                      "coordinate": np.asarray(a["coordinate"]) - shift @ self.cell} for a in atoms]
        if direction is None and len(endpoints) >= 3:
            positions = np.asarray([a["coordinate"] for a in endpoints])
            _, _, axes = np.linalg.svd(positions - positions.mean(axis=0), full_matrices=False)
            direction = axes[-1]
        direction = _unit(outward if direction is None else direction)
        if self.particle:
            outward = direction
        elif direction @ outward < 0:
            direction = -direction
        descriptor = coordinate - np.where(self.pbc, np.floor(coordinate @ self.inverse + 1e-8), 0) @ self.reduced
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


def _external(context, side, name, *, cancel_event=None):
    frame = context.frame.copy()
    if side == "bottom" and not context.particle:
        frame[:, 1:] *= -1
    path = Path(__file__).resolve().parents[1] / ".backends" / "site-tools"
    request = {"backend": name, "symbols": [s.specie.symbol for s in context.slab],
               "positions": (context.centers @ frame).tolist(), "cell": (context.cell @ frame).tolist(),
               "pbc": context.pbc.tolist(), "package_path": str(path) if path.is_dir() else None}
    reply = _worker(request, cancel_event=cancel_event)
    records, ambiguous = [], 0
    for raw in reply["sites"]:
        coordinate = np.asarray(raw["coordinate"]) @ frame.T
        if not context.central(coordinate):
            continue
        endpoints, used = [], set()
        for index in raw["indices"]:
            if not 0 <= index < len(context.slab):
                raise ValueError("外部算法改变了基底原子身份。")
            candidates = [(np.linalg.norm(a["coordinate"]-coordinate), a) for a in context.cloud_atoms
                          if a["index"] == index and (a["index"], tuple(a["image"])) not in used]
            candidates.sort(key=lambda entry: (entry[0], tuple(entry[1]["image"])))
            if not candidates:
                raise ValueError("外部位点缺少一致的周期端点。")
            if (len(candidates) > 1 and abs(candidates[0][0]-candidates[1][0]) < 1e-6
                    and raw["indices"].count(index) == 1):
                ambiguous += 1
                endpoints = []
                break
            atom = candidates[0][1]
            endpoints.append(atom)
            used.add((index, tuple(atom["image"])))
        if endpoints:
            record = context.record(coordinate, endpoints, side, name,
                                    direction=np.asarray(raw["normal"]) @ frame.T)
            record["external_site_label"] = raw.get("site_label")
            records.append(record)
    exposed = sorted({atom["index"] for record in records for atom in record["surface_atoms"]})
    for record in records:
        record["exposed_surface_indices"] = exposed
    return records, {key: value for key, value in {**reply, "ambiguous_image_proposals_skipped": ambiguous}.items()
                     if key not in {"sites", "ok"}}


def _evidence_key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item())


def _unique_evidence(values):
    unique = {_evidence_key(value): value for value in values}
    return [unique[key] for key in sorted(unique)]


def _prepare_evidence(site):
    """Keep actual per-source and per-direction observations, without recursion."""
    sources = sorted(site.get("sources", ["unspecified"]))
    if "exposed_surface_indices" not in site:
        site["exposed_surface_indices"] = sorted({a["index"] for a in site["surface_atoms"]})
        site["exposure_basis"] = "proposal_endpoints_without_independent_exposure_test"
    # Native's nonperiodic implementation uses the spatial routine internally.
    # This is one algorithm contribution, not independent corroboration.
    if site.get("site_evidence") and any(set(e["sources"])-set(sources) for e in site["site_evidence"]):
        for evidence in [*site["site_evidence"],
                         *(e for d in site.get("direction_evidence", []) for e in d["observations"])]:
            evidence["implementation_sources"] = evidence["sources"]
            evidence["sources"] = sources
    if not site.get("site_evidence"):
        ignored = {"site_evidence", "direction_evidence", "quality_summary", "normals", "normal_labels",
                   "site_index", "site_id", "evidence_version"}
        observation = {key: deepcopy(value) for key, value in site.items() if key not in ignored}
        observation["sources"] = sources
        site["site_evidence"] = [observation]
    if "direction_evidence" not in site:
        site["direction_evidence"] = [{"normal": list(normal), "observations": [{
            "sources": sources, "normal": list(normal), "label": label,
            "accessibility": deepcopy(site.get("accessibility")),
            "quality": deepcopy(site.get("quality")), "flags": sorted(site.get("flags", []))}]}
            for normal, label in zip(site["normals"], site["normal_labels"], strict=True)]
    site["evidence_version"] = "site-direction-evidence-1"
    return site


def site_quality(site):
    directions = site.get("direction_evidence") or [{"normal": n, "observations": []} for n in site.get("normals", [])]
    common = sum(any((e.get("quality") or {}).get("common_contact") == "verified_for_probe"
                     for e in d["observations"]) for d in directions)
    verified = sum(any(isinstance(e.get("accessibility"), dict) and
                       e["accessibility"].get("status") == "verified_accessible" for e in d["observations"])
                   for d in directions)
    finite = sum(any(isinstance(e.get("accessibility"), dict) and
                     e["accessibility"].get("status") == "finite_range_accessible" for e in d["observations"])
                 and not any(isinstance(e.get("accessibility"), dict) and
                             e["accessibility"].get("status") == "verified_accessible" for e in d["observations"])
                 for d in directions)
    return {"directions": len(directions), "common_probe_contact_directions": common,
            "verified_accessible_directions": verified, "finite_range_accessible_directions": finite,
            "scope": "probe_evidence;adsorbate_matching_and_energy_separate"}


def quality_label(site):
    quality = site_quality(site)
    return (f"共同探针接触 {quality['common_probe_contact_directions']}/{quality['directions']} 个方向；"
            f"路径已核验 {quality['verified_accessible_directions']}、有限范围 {quality['finite_range_accessible_directions']}。"
            f"其余 {quality['directions']-quality['verified_accessible_directions']-quality['finite_range_accessible_directions']} 个方向可达性未知。"
            "实际吸附物匹配及稳定性另行评价。")


def merge_sites(slab, records, tolerance=1e-5):
    """Merge only coincident proposals with identical coherent topology."""
    result, groups = [], defaultdict(list)
    lattice = GeometryLattice(slab.lattice.matrix, pbc=boundary_conditions(slab)["geometry_search_pbc"])
    priority = {name: i for i, name in enumerate(("native", "spatial", "pymatgen", "voronoi", "catkit", "acat", "autoadsorbate"))}
    ordered = sorted(records, key=lambda s: (min(priority.get(name, 100) for name in s.get("sources", ["unspecified"])),
                     repr(topology_key(s)), tuple(s["coordinate"]), _evidence_key(s)))
    for value in ordered:
        site = _prepare_evidence(deepcopy(value))
        key = topology_key(site)
        for prior in groups[key]:
            distance = lattice.get_distance_and_image(
                slab.lattice.get_fractional_coords(prior["coordinate"]),
                slab.lattice.get_fractional_coords(site["coordinate"]),
                jimage=None)[0]
            if distance <= tolerance:
                prior["sources"] = sorted(set(prior["sources"]) | set(site["sources"]))
                prior["flags"] = sorted(set(prior.get("flags", [])) | set(site.get("flags", [])))
                prior["exposed_surface_indices"] = sorted(set(prior.get("exposed_surface_indices", []))
                    | set(site.get("exposed_surface_indices", [])))
                prior["site_evidence"] = _unique_evidence(prior["site_evidence"]+site["site_evidence"])
                for normal, label, evidence in zip(site["normals"], site["normal_labels"], site["direction_evidence"], strict=True):
                    match = next((i for i, n in enumerate(prior["normals"])
                                  if np.linalg.norm(np.asarray(normal)-n) <= 1e-7), None)
                    if match is None:
                        prior["normals"].append(normal)
                        prior["normal_labels"].append(label)
                        prior["direction_evidence"].append(evidence)
                    else:
                        existing = prior["direction_evidence"][match]
                        existing["observations"] = _unique_evidence(existing["observations"]+evidence["observations"])
                break
        else:
            groups[key].append(site)
            result.append(site)
    counts = Counter()
    exposed_by_side = defaultdict(set)
    for site in result:
        exposed_by_side[site["side"]].update(site.get("exposed_surface_indices", []))
        if "exposed_surface_indices" not in site:
            exposed_by_side[site["side"]].update(a["index"] for a in site["surface_atoms"])
    for site in result:
        site["exposed_surface_indices"] = sorted(exposed_by_side[site["side"]])
        accessible = _unique_evidence([e["accessibility"] for d in site["direction_evidence"] for e in d["observations"]
                                      if e.get("accessibility") is not None])
        site["accessibility"] = {"status": "direction_dependent" if accessible else "unknown", "evidence": accessible}
        site["quality_summary"] = site_quality(site)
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
                          cancel_event=None, max_image_extent=4):
    backends = tuple(dict.fromkeys(backends))
    if not backends or set(backends) - {"native", "spatial", "voronoi", "catkit", "pymatgen", "acat", "autoadsorbate"}:
        raise ValueError("位点后端必须为 native / spatial / voronoi / catkit / pymatgen / acat / autoadsorbate。")
    if isinstance(max_image_extent, bool) or int(max_image_extent) != max_image_extent or max_image_extent < 2:
        raise ValueError("周期 Voronoi 最大复制范围必须为至少 2 的整数。")
    native_issue, native = None, []
    needs_native = bool(set(backends) & {"native", "voronoi", "catkit"})
    if needs_native:
        try:
            native = enumerate_periodic_sites(slab, ("ontop", "bridge", "hollow"),
                                              off_symmetry=off_symmetry if "native" in backends else 0,
                                              seed=seed, side=side, cancel_event=cancel_event)
        except InterruptedError:
            raise
        except Exception as error:
            native_issue = f"{type(error).__name__}: {error}"
    records = [{**s, "sources": ["native"]} for s in native] if "native" in backends else []
    diagnostics = {"version": SITE_BACKENDS_VERSION, "requested": list(backends), "backends": {}}
    if "native" in backends:
        diagnostics["backends"]["native"] = ({"status": "failed", "reason": native_issue, "proposals": 0}
                                              if native_issue else {"status": "completed", "proposals": len(records)})
    elif needs_native:
        diagnostics["dependencies"] = {"native": {"status": "failed" if native_issue else "completed",
                                                   "reason": native_issue, "proposals": len(native)}}
    if set(backends) - {"native"}:
        context = _Context(slab, native, sides=("top", "bottom") if side == "both" else (side,))
        default_path = Path(__file__).resolve().parents[1] / ".backends" / "catkit"
        path = str(Path(catkit_path).expanduser().resolve()) if catkit_path else (
            str(default_path) if default_path.is_dir() else None)
        for face in context.exposed:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("联合位点枚举已取消。")
            for name in ("spatial", "pymatgen", "voronoi", "catkit", "acat", "autoadsorbate"):
                if name not in backends:
                    continue
                if name in {"voronoi", "catkit"} and native_issue:
                    diagnostics["backends"].setdefault(name, {})[face] = {
                        "status": "dependency_missing", "dependency": "native_exposure", "reason": native_issue, "proposals": 0}
                    continue
                if context.particle and name in {"pymatgen", "voronoi", "catkit"}:
                    diagnostics["backends"].setdefault(name, {})[face] = {
                        "status": "unsupported", "reason": "periodic_slab_algorithm;particle_uses_3D_backends", "proposals": 0}
                    continue
                if name == "acat" and set(slab.symbol_set) & {"H", "C", "N", "O", "F", "S", "X"}:
                    diagnostics["backends"].setdefault(name, {})[face] = {
                        "status": "unsupported", "reason": "ACAT_filters_substrate_elements;use_native_spatial_or_AutoAdsorbate", "proposals": 0}
                    continue
                try:
                    if name == "spatial":
                        from .sites import enumerate_spatial_sites
                        proposals = enumerate_spatial_sites(slab, side=face, cancel_event=cancel_event)
                        info = {"accessibility": "straight_probe_paths;not_complete_pore_connectivity"}
                    elif name in {"acat", "autoadsorbate"}:
                        proposals, info = _external(context, face, name, cancel_event=cancel_event)
                    elif name == "pymatgen":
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
                except Exception as error:
                    diagnostics["backends"].setdefault(name, {})[face] = {
                        "status": "failed", "reason": f"{type(error).__name__}: {error}", "proposals": 0}
    polygons = [s for s in native if s["site_type"] == "hollow" and len(s["surface_atoms"]) >= 4]
    filtered = [s for s in records if s.get("sources") == ["native"] or not _tessellation_artifact(s, polygons)]
    diagnostics["tessellation_artifacts_removed"] = len(records) - len(filtered)
    records = filtered
    selected = set(site_types) | ({"off_symmetry"} if off_symmetry and "native" in backends else set())
    records = [s for s in records if s["site_type"] in selected]
    sites = merge_sites(slab, records)
    if not sites:
        raise ValueError("所有适用位点后端均未产生有效位点：" + json.dumps(diagnostics["backends"], ensure_ascii=False))
    diagnostics["exclusive_union_sites"] = {name: sum(s["sources"] == [name] for s in sites) for name in backends}
    diagnostics["quality"] = {"common_contact_verified_sites": sum(s["quality_summary"]["common_probe_contact_directions"] > 0 for s in sites),
        "finite_range_only_sites": sum(s["quality_summary"]["finite_range_accessible_directions"] > 0
                                        and not s["quality_summary"]["verified_accessible_directions"] for s in sites),
        "scope": "probe_evidence;not_physical_site_recall_or_energy_stability"}
    diagnostics.update(proposals=len(records), union_sites=len(sites), merged=len(records) - len(sites),
        surface_selection={name: {"native": "native_geometry_exposure", "spatial": "independent_3D_probe",
            "pymatgen": "independent_ASF_height", "acat": "independent_ACAT_input",
            "autoadsorbate": "independent_shrinkwrap", "voronoi": "native_exposure_dependency",
            "catkit": "native_exposure_dependency"}[name] for name in backends})
    return sites, diagnostics
