"""Reference sites, bounded endpoint pools and explicit contact combinations."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np


def relative_site_images(sites, cell, pbc, policy):
    """Anchor one relative frame at the first stable ID, never wrap individual edges."""
    from .geometry import GeometryLattice

    sites = sorted(sites, key=lambda site: site["site_id"])
    if not 2 <= len(sites) <= 3 or policy not in ("catalog", "nearest"):
        raise ValueError("相对镜像需要 2–3 个位点，策略为 catalog 或 nearest。")
    periodic = (bool(pbc[0]), bool(pbc[1]), False)
    if policy == "nearest" and not any(periodic):
        raise ValueError("当前基底没有面内周期，请使用位点库原像。")
    lattice = GeometryLattice(cell, pbc=periodic)
    points = np.asarray([site["coordinate"] for site in sites], dtype=float)
    fractions = lattice.get_fractional_coords(points)
    shifts = np.zeros_like(points, dtype=int)
    spans = []
    for i, j in combinations(range(len(sites)), 2):
        delta = points[j] - points[i]
        distance, image = lattice.get_distance_and_image(fractions[i], fractions[j])
        original = float(np.linalg.norm(delta))
        # Preserve the catalog representative for exact distance ties.
        if policy == "nearest" and i == 0 and distance < original - 1e-8:
            shifts[j] = image
        used = delta + (shifts[j] - shifts[i]) @ lattice.matrix
        spans.append({"pair": [i, j], "catalog_A": original, "nearest_A": float(distance),
                      "used_A": float(np.linalg.norm(used))})
    members = []
    for site, shift in zip(sites, shifts, strict=True):
        partners = [{"index": int(a["index"]), "element": a["element"],
                     "image": (np.asarray(a["image"], dtype=int) + shift).tolist()} for a in site["surface_atoms"]]
        members.append({"site_id": site["site_id"], "shift": shift.tolist(), "partners": partners})
    return {"policy": policy, "members": members, "spans": spans}


def image_summary(info):
    """Use identical partner labels and separations in the UI and the run log."""
    labels = "ABC"
    lines = []
    for label, member in zip(labels, info["members"]):
        atoms = "、".join(f"{a['element']}#{a['index'] + 1}{tuple(a['image'][:2])}" for a in member["partners"])
        lines.append(f"{label}  {atoms}")
    for span in info["spans"]:
        i, j = span["pair"]
        line = f"{labels[i]}–{labels[j]}  {span['used_A']:.3f} Å"
        if span["catalog_A"] - span["nearest_A"] > 1e-8:
            line += f"（原像 {span['catalog_A']:.3f}，最近 {span['nearest_A']:.3f}）"
        lines.append(line)
    return "\n".join(lines)


def scope_diagnostics(images, work, stats):
    """Counts are discarded generator proposals, before raw-start accounting."""
    counters = {k: work.get(k, 0) for k in ("pair_assignments_outside_pool", "triple_assignments_outside_pool",
                                           "poses_outside_selected_sites")}
    result = {**images, "filtered_before_sampling": counters}
    if stats["status"] == "no_valid_candidates" and stats["sampled"] == 0:
        if images.get("policy") == "catalog" and any(
                s["catalog_A"] - s["nearest_A"] > 1e-8 for s in images.get("spans", [])):
            result["guidance"] = "没有符合条件的起点。所选位点存在更短的周期跨度，请核对镜像，跨胞结合可选择「相对 A 最近像」。"
        elif counters["poses_outside_selected_sites"]:
            result["guidance"] = "有姿态未匹配所选位点的端点组合。请核对锚点、齿数和镜像，若要两个顶位请分别选中，桥位不能代替两个顶位。"
        else:
            result["guidance"] = "未找到符合约束的起点。请核对所选位点跨度、镜像、分子锚点与结合方式。"
    return result


def endpoint_key(atom):
    return int(atom["index"]), tuple(int(v) for v in atom["image"])


def atoms_in_pool(atoms, pool):
    """Match with one common lattice translation, never one per endpoint."""
    if not atoms:
        return True
    first = atoms[0]
    candidates = [np.asarray(image) - first[1] for index, image in pool if index == first[0]]
    return any(all((index, tuple(np.asarray(image) + shift)) in pool for index, image in atoms)
               for shift in candidates)


def pose_allowed(pose, options):
    mode = getattr(options, "site_selection_mode", "pool") if not isinstance(options, dict) else options.get("site_selection_mode", "pool")
    pool = getattr(options, "_selected_endpoint_pool", None) if not isinstance(options, dict) else options.get("_selected_endpoint_pool")
    if mode == "reference" or pool is None:
        return True
    contacts = pose.get("contacts", [])
    atoms = [(int(c["surface_index"]), tuple(c.get("image", (0, 0, 0)))) for c in contacts]
    if not atoms:
        atoms = [endpoint_key(a) for a in pose["site"]["surface_atoms"]]
    if not atoms_in_pool(atoms, pool):
        return False
    groups = defaultdict(set)
    for contact, atom in zip(contacts, atoms):
        groups[int(contact["molecule_index"])].add(atom)
    if not groups:
        return mode == "pool"
    selected_groups = getattr(options, "_selected_site_groups", ()) if not isinstance(options, dict) else options.get("_selected_site_groups", ())
    required = getattr(options, "_selected_site_combinations", ()) if not isinstance(options, dict) else options.get("_selected_site_combinations", ())
    # A bridge can share an endpoint with another selected site in a different
    # image. Test all anchors in one frame, even for a subset of the pool.
    first_index, first_image = atoms[0]
    for index, image in pool:
        if index != first_index:
            continue
        shift = np.asarray(image) - first_image
        actual = [frozenset((i, tuple(np.asarray(im) + shift)) for i, im in group) for group in groups.values()]
        if mode == "pool":
            if not selected_groups or all(group in selected_groups for group in actual):
                return True
        elif any(len(target) == len(groups) and Counter(actual) == Counter(map(frozenset, target))
                 for target in required):
            return True
    return False


def target_groups(selected, images):
    if images:
        return {m["site_id"]: {endpoint_key(a) for a in m["partners"]} for m in images["members"]}
    return {s["site_id"]: {endpoint_key(a) for a in s["surface_atoms"]} for s in selected}


def restrict_sites(sites, selected_ids, mode, combinations=(), *, images=None):
    lookup = {s["site_id"]: s for s in sites}
    if not set(selected_ids) <= lookup.keys():
        raise ValueError("所选位点身份不属于当前基底位点库。")
    selected = [s for s in sites if s["site_id"] in selected_ids]
    # Keep catalog sites and generator reference positions untouched. Only the
    # shared target frame changes. A generated pose may use any common shift.
    groups = target_groups(selected, images)
    pool = {key for group in groups.values() for key in group}
    combos = []
    for combination in combinations:
        if not 2 <= len(combination) <= 3 or not set(combination) <= set(selected_ids):
            raise ValueError("指定多齿组合需要 2–3 个已选位点。")
        combos.append([groups[name] for name in combination])
    if mode == "combination" and not combos:
        raise ValueError("指定组合模式需要明确的多齿位点组合。")
    if mode != "reference":
        allowed = {i for i, image in pool}
        selected = [{**s, "exposed_surface_indices": sorted(allowed)} for s in selected]
    return selected, pool, combos
