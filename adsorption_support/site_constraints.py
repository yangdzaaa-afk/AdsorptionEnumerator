"""Reference sites, bounded endpoint pools and explicit contact combinations."""
from collections import defaultdict

import numpy as np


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
    mode = getattr(options, "site_selection_mode", "reference") if not isinstance(options, dict) else options.get("site_selection_mode", "reference")
    pool = getattr(options, "_selected_endpoint_pool", None) if not isinstance(options, dict) else options.get("_selected_endpoint_pool")
    if mode == "reference" or pool is None:
        return True
    contacts = pose.get("contacts", [])
    atoms = [(int(c["surface_index"]), tuple(c.get("image", (0, 0, 0)))) for c in contacts]
    if not atoms:
        atoms = [endpoint_key(a) for a in pose["site"]["surface_atoms"]]
    if not atoms_in_pool(atoms, pool):
        return False
    if mode == "pool":
        selected_groups = getattr(options, "_selected_site_groups", ()) if not isinstance(options, dict) else options.get("_selected_site_groups", ())
        groups = defaultdict(set)
        for contact in contacts:
            groups[int(contact["molecule_index"])].add((int(contact["surface_index"]), tuple(contact.get("image", (0, 0, 0)))))
        # Each anchor must target an actual selected site, not merely an atom
        # occurring somewhere in the union of selected bridge/hollow endpoints.
        return all(any(len(group) == len(target) and atoms_in_pool(list(group), target)
                       for target in selected_groups) for group in groups.values()) if selected_groups else True
    required = getattr(options, "_selected_site_combinations", ()) if not isinstance(options, dict) else options.get("_selected_site_combinations", ())
    groups = defaultdict(set)
    for contact in contacts:
        groups[int(contact["molecule_index"])].add((int(contact["surface_index"]), tuple(contact.get("image", (0, 0, 0)))))
    for combination in required:
        if len(combination) != len(groups):
            continue
        first_index, first_image = atoms[0]
        for index, image in {item for group in combination for item in group}:
            if index != first_index:
                continue
            shift = np.asarray(image) - first_image
            actual = [frozenset((i, tuple(np.asarray(im) + shift)) for i, im in group) for group in groups.values()]
            if sorted(actual, key=repr) == sorted([frozenset(group) for group in combination], key=repr):
                return True
    return False


def restrict_sites(sites, selected_ids, mode, combinations=()):
    lookup = {s["site_id"]: s for s in sites}
    if not set(selected_ids) <= lookup.keys():
        raise ValueError("所选位点身份不属于当前基底位点库。")
    selected = [s for s in sites if s["site_id"] in selected_ids]
    pool = {endpoint_key(a) for s in selected for a in s["surface_atoms"]}
    combos = []
    for combination in combinations:
        if not 2 <= len(combination) <= 3 or not set(combination) <= set(selected_ids):
            raise ValueError("指定多齿组合需要 2–3 个已选位点。")
        combos.append([{endpoint_key(a) for a in lookup[name]["surface_atoms"]} for name in combination])
    if mode == "combination" and not combos:
        raise ValueError("指定组合模式需要明确的多齿位点组合。")
    if mode != "reference":
        allowed = {i for i, image in pool}
        selected = [{**s, "exposed_surface_indices": sorted(allowed)} for s in selected]
    return selected, pool, combos
