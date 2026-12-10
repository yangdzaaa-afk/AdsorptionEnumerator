"""Independent, reusable substrate site snapshots with strict input matching.

No molecule, ML or GUI is involved. Complete site ensembles are retained;
environment groups are for browsing, never a deletion or symmetry claim.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
from pymatgen.core import Structure, Lattice

from .geometry import unwrap_slab
from .site_backends import enumerate_joint_sites
from .site_identity import topology_key
from .surface_input import inspect_surface, read_surface_structure
from .task_store import atomic_json


VERSION = "substrate-site-catalog-2"


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


def digest(value):
    return sha256(json.dumps(json_value(value), sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def implementation_signature():
    root = Path(__file__).parent
    files = ("sites.py", "site_backends.py", "site_worker.py", "pymatgen_sites.py", "site_symmetry.py", "equivalence.py", "geometry.py",
             "surface_input.py", "site_catalog.py", "site_identity.py", "site_constraints.py")
    packages = {}
    for name in ("numpy", "scipy", "ase", "pymatgen", "pymatgen-core", "spglib", "acat", "autoadsorbate"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    catkit_root = root.parent / ".backends" / "catkit" / "catkit"
    optional = {str(path.relative_to(catkit_root)): sha256(path.read_bytes()).hexdigest()
                for path in sorted(catkit_root.rglob("*.py"))} if catkit_root.exists() else {}
    extra_root = root.parent / ".backends" / "site-tools"
    extra = {str(path.relative_to(extra_root)): sha256(path.read_bytes()).hexdigest()
             for name in ("acat", "autoadsorbate", "asap3") for path in sorted((extra_root/name).rglob("*"))
             if path.is_file() and path.suffix in {".py", ".so", ".pyd"}}
    extra_versions = {dist.metadata["Name"]: dist.version
                      for dist in importlib.metadata.distributions(path=[str(extra_root)])}
    return digest({"files": {name: sha256((root / name).read_bytes()).hexdigest() for name in files}, "catkit": optional,
                   "packages": packages, "site_tools": extra, "site_tool_versions": extra_versions})


def structure_signature(slab):
    return digest({"lattice": slab.lattice.matrix, "pbc": slab.lattice.pbc,
                   "species": [str(s.specie) for s in slab],
                   "coords": slab.cart_coords, "properties": slab.site_properties})


def prepare_substrate(path, *, repeat=(1, 1, 1), mode="slab"):
    if len(repeat) != 3 or any(isinstance(v, bool) or int(v) != v or v < 1 for v in repeat) or repeat[2] != 1:
        raise ValueError("位点分析扩胞需要三个正整数，第三个必须为 1。")
    if mode == "particle" and tuple(repeat) != (1, 1, 1):
        raise ValueError("独立颗粒不进行周期扩胞，请使用 repeat=1,1,1。")
    slab = read_surface_structure(path, mode=mode)
    mapping = list(range(1, len(slab) + 1))
    slab.add_site_property("adsorption_input_index", mapping)
    if np.linalg.det(slab.lattice.matrix) < 0:
        basis = np.diag([-1, 1, 1])
        slab = Structure(Lattice(basis @ slab.lattice.matrix, pbc=slab.lattice.pbc), slab.species, slab.cart_coords,
            coords_are_cartesian=True, site_properties=slab.site_properties,
            labels=slab.labels, properties=slab.properties)
    preflight = inspect_surface(slab, mode=mode)
    slab = unwrap_slab(slab)
    slab.make_supercell(tuple(int(v) for v in repeat))
    mapping = slab.site_properties["adsorption_input_index"]
    slab.remove_site_property("adsorption_input_index")
    return slab, preflight, mapping


def site_parameters(*, site_types=("ontop", "bridge", "hollow"), side="top", off_symmetry=0,
                    seed=61453, backends=("native", "pymatgen"), max_image_extent=4,
                    catkit_python=None, catkit_path=None):
    return {"site_types": list(site_types), "side": side, "off_symmetry": off_symmetry, "seed": seed,
            "backends": list(backends), "max_image_extent": max_image_extent,
            "catkit_python": catkit_python, "catkit_path": catkit_path}


def _site_id(site):
    return "site-" + digest({"topology": topology_key(site),
                             "coordinate": np.round(site["coordinate"], 7)})[:20]


def build_catalog(slab, parameters, *, cancel_event=None):
    start = time.monotonic()
    kwargs = dict(parameters)
    selected = kwargs.pop("site_types")
    sites, diagnostics = enumerate_joint_sites(slab, selected, **kwargs, cancel_event=cancel_event)
    if not sites:
        raise ValueError("所选表面和算法未生成位点；请检查基底、吸附侧与算法设置。")
    for site in sites:
        site["site_id"] = _site_id(site)
        site["environment_group"] = "env-" + digest(site["budget_features"])[:12]
        site["validation_status"] = "endpoint_and_direction_checked"
        site.setdefault("accessibility", "finite_backend_geometric_proposal;probe_connectivity_unmeasured")
    from .site_symmetry import classify_sites
    symmetry_cache = {}
    symmetry = classify_sites(slab, sites, cancel_event=cancel_event, symmetry_cache=symmetry_cache)
    payload = {"schema_version": VERSION, "implementation": implementation_signature(),
        "substrate_signature": structure_signature(slab), "parameters": parameters,
        "structure": json_value(slab.as_dict()), "sites": json_value(sites),
        "diagnostics": {**diagnostics, "symmetry": symmetry,
            "symmetry_operations": {str(tol): value.as_dict() for tol, value in symmetry_cache.items()}},
        "summary": {"total": len(sites), "by_type": dict(Counter(s["site_type"] for s in sites)),
            "environment_groups": len({s["environment_group"] for s in sites}),
            "symmetry_groups": symmetry["groups"],
            "approximate_groups": symmetry.get("approximate_groups", len(sites)),
            "elapsed_seconds": time.monotonic() - start, "symmetry_reduction": False,
            "coverage_fraction": None, "complete_3D_accessibility": False}}
    payload["content_sha256"] = digest(payload)
    validate_catalog(payload, slab)
    return payload


def add_manual_site(payload, atom_images, *, displacement=(0., 0., 0.), normal=None):
    from .site_backends import _Context, _prepare_evidence
    slab = Structure.from_dict(payload["structure"])
    sites = validate_catalog(payload, slab)
    if not 1 <= len(atom_images) <= 8:
        raise ValueError("请点选 1–8 个基底原子建立候选位点。")
    side = payload["parameters"]["side"]
    if side == "both":
        raise ValueError("手动添加时请先选择上表面或下表面。")
    context = _Context(slab, [], sides=(side,))
    endpoints = []
    for record in atom_images:
        index, image = int(record["index"]), np.asarray(record["image"], dtype=int)
        if (not 0 <= index < len(slab) or image.shape != (3,) or image[2] != 0
                or np.any(image[np.logical_not(slab.lattice.pbc)])):
            raise ValueError("所选基底原子或周期镜像无效。")
        endpoints.append({"index": index, "image": image.tolist(), "element": slab[index].specie.symbol,
                          "coordinate": slab[index].coords + image @ slab.lattice.matrix})
    if len({(a["index"], tuple(a["image"])) for a in endpoints}) != len(endpoints):
        raise ValueError("同一原子镜像不能重复作为位点端点。")
    offset = np.asarray(displacement, dtype=float)
    outward = context.normal * (1 if side == "top" else -1)
    direction = outward if normal is None else np.asarray(normal, dtype=float)
    if (offset.shape != (3,) or not np.isfinite(offset).all() or direction.shape != (3,)
        or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8
        or (not context.particle and direction @ outward <= 0)):
        raise ValueError("位移需要三个有限数；接近方向必须非零并朝向所选表面外侧。")
    center = np.mean([a["coordinate"] for a in endpoints], axis=0) + offset
    site = context.record(center, endpoints, side, "manual", direction=direction)
    if site["site_type"] not in payload["parameters"]["site_types"]:
        raise ValueError("手动位点类型未包含在当前库中，请启用对应类型后重新分析。")
    site.update(site_id=_site_id(site), environment_group="env-" + digest(site["budget_features"])[:12],
                validation_status="manual_endpoint_and_direction_checked",
                accessibility="user_proposed;probe_connectivity_unmeasured",
                exposed_surface_indices=sorted({a["index"] for a in endpoints}
                    | {i for s in sites if s["side"] == side for i in s.get("exposed_surface_indices", [])}),
                exposure_basis="user_selected_endpoints_and_existing_surface_pool")
    _prepare_evidence(site)
    if any(s["site_id"] == site["site_id"] for s in sites):
        raise ValueError("此候选位点已在库中，无需重复添加。")
    site["site_index"] = max((s["site_index"] for s in sites if s["site_type"] == site["site_type"]), default=0) + 1
    sites.append(site)
    from .site_symmetry import classify_sites
    symmetry_cache = {}
    symmetry = classify_sites(slab, sites, symmetry_cache=symmetry_cache)
    result = deepcopy(payload)
    result["sites"] = json_value(sites)
    result["summary"].update(total=len(sites), by_type=dict(Counter(s["site_type"] for s in sites)),
        environment_groups=len({s["environment_group"] for s in sites}), symmetry_groups=symmetry["groups"],
        approximate_groups=symmetry.get("approximate_groups", len(sites)))
    result["diagnostics"]["symmetry"] = symmetry
    result["diagnostics"]["symmetry_operations"] = {str(tol): value.as_dict() for tol, value in symmetry_cache.items()}
    result["diagnostics"].setdefault("manual_edits", []).append({
        "parent_catalog_sha256": payload["content_sha256"], "site_id": site["site_id"],
        "atom_images": atom_images, "displacement_A": offset.tolist(), "normal": direction.tolist()})
    result.pop("content_sha256", None)
    result["content_sha256"] = digest(result)
    validate_catalog(result, slab)
    return result


def validate_catalog(payload, slab, *, site_types=None, side=None, off_symmetry=None, seed=None, symmetry_cache=None):
    if payload.get("schema_version") != VERSION:
        raise ValueError("位点库格式不支持，请重新分析基底。")
    if payload.get("content_sha256") != digest({k: v for k, v in payload.items() if k != "content_sha256"}):
        raise ValueError("位点库内容校验失败，请重新分析或选择完整的位点库。")
    if payload.get("implementation") != implementation_signature():
        raise ValueError("位点算法或依赖版本已变化，请重新分析基底。")
    if payload.get("substrate_signature") != structure_signature(slab):
        raise ValueError("位点库与当前基底、原子顺序、晶胞、约束或扩胞不匹配。")
    params = payload["parameters"]
    for key, value in (("side", side), ("off_symmetry", off_symmetry), ("seed", seed)):
        if value is not None and params[key] != value:
            raise ValueError(f"位点库参数 {key} 与本次生成不一致，请重新分析或清除位点库。")
    if site_types is not None and set(params["site_types"]) != set(site_types):
        raise ValueError("位点库中的位点类型与本次生成不一致。")
    sites = deepcopy(payload["sites"])
    seen = set()
    for site in sites:
        if site["site_id"] != _site_id(site) or site["site_id"] in seen:
            raise ValueError("位点库包含无效或重复的位点身份。")
        seen.add(site["site_id"])
        site["coordinate"] = np.asarray(site["coordinate"], dtype=float)
        if site["coordinate"].shape != (3,) or not np.isfinite(site["coordinate"]).all():
            raise ValueError("位点坐标无效。")
        site["normals"] = [np.asarray(v, dtype=float) for v in site["normals"]]
        if not site["normals"] or any(v.shape != (3,) or not np.isfinite(v).all()
                                      or abs(np.linalg.norm(v) - 1) > 1e-5 for v in site["normals"]):
            raise ValueError("位点方向无效。")
        for atom in site["surface_atoms"]:
            index, image = atom["index"], np.asarray(atom["image"])
            if (isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(slab)
                or image.shape != (3,) or not np.isfinite(image).all()
                or not np.array_equal(image, np.rint(image))
                or np.any(image[np.logical_not(slab.lattice.pbc)]) or image[2] != 0):
                raise ValueError("位点库原子编号或周期镜像无效。")
            atom["coordinate"] = np.asarray(atom["coordinate"], dtype=float)
            if (atom["element"] != slab[index].specie.symbol
                or not np.allclose(atom["coordinate"], slab[index].coords + image @ slab.lattice.matrix, atol=1e-6, rtol=0)):
                raise ValueError("位点库端点与原始基底原子不一致。")
    from .site_symmetry import validate_classification
    try:
        validate_classification(slab, sites, payload["diagnostics"], symmetry_cache=symmetry_cache)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("位点等价关系缓存缺少有效的当前格式记录。") from error
    return sites


def load_catalog(path, slab, **expected):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    sites = validate_catalog(payload, slab, **expected)
    diagnostics = {**payload["diagnostics"], "catalog_reused": True, "catalog_path": str(path),
                   "catalog_sha256": payload["content_sha256"]}
    return sites, diagnostics


def analyze_substrate(path, *, directory, parameters=None, repeat=(1, 1, 1), mode="slab", cancel_event=None):
    slab, preflight, mapping = prepare_substrate(path, repeat=repeat, mode=mode)
    parameters = parameters or site_parameters()
    key = digest({"structure": structure_signature(slab), "parameters": parameters,
                  "implementation": implementation_signature()})
    destination = Path(directory) / f"sites-{key}.json"
    cached = False
    if destination.is_file():
        try:
            payload = json.loads(destination.read_text(encoding="utf-8"))
            validate_catalog(payload, slab)
            if payload["parameters"] != json_value(parameters):
                raise ValueError("缓存参数已变化。")
            if any(faces.get("status") in {"failed", "dependency_missing"} or any(
                isinstance(entry, dict) and entry.get("status") in {"failed", "dependency_missing"} for entry in faces.values())
                   for faces in payload["diagnostics"].get("backends", {}).values()):
                raise ValueError("上次部分来源失败，重新检查当前可用来源。")
            cached = True
        except (ValueError, KeyError, TypeError):
            payload = build_catalog(slab, parameters, cancel_event=cancel_event)
    else:
        payload = build_catalog(slab, parameters, cancel_event=cancel_event)
    if not cached:
        atomic_json(destination, payload)
    return {"path": str(destination), "catalog": payload, "cache_hit": cached,
            "surface_preflight": preflight, "input_mapping": mapping}


def write_preview(payload, directory):
    from pymatgen.io.vasp.inputs import Poscar
    slab = Structure.from_dict(payload["structure"])
    validate_catalog(payload, slab)
    path = Path(directory) / "substrate.vasp"
    Poscar(slab, sort_structure=False).write_file(path)
    metadata = path.with_suffix(".json")
    atomic_json(metadata, {"substrate_poscar_indices": list(range(1, len(slab) + 1)),
        "adsorbate_poscar_indices": [], "adsorbate_bonds": [],
        "surface_side": payload["parameters"]["side"], "site_markers": payload["sites"]})
    return str(path), str(metadata)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="独立枚举基底位点，无需分子、模型或显示")
    parser.add_argument("poscar")
    parser.add_argument("--output", required=True, help="位点库保存目录")
    parser.add_argument("--backends", nargs="+", default=["native", "pymatgen"])
    parser.add_argument("--side", choices=("top", "bottom", "both"), default="top")
    parser.add_argument("--repeat", nargs=3, type=int, default=(1, 1, 1))
    parser.add_argument("--off-symmetry", type=int, default=0)
    parser.add_argument("--seed", type=int, default=61453)
    args = parser.parse_args(argv)
    result = analyze_substrate(args.poscar, directory=args.output, repeat=args.repeat,
        parameters=site_parameters(backends=args.backends, side=args.side,
                                   off_symmetry=args.off_symmetry, seed=args.seed))
    print(json.dumps({"path": result["path"], "cache_hit": result["cache_hit"],
                      "summary": result["catalog"]["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
