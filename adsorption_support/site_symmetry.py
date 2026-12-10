"""Bounded, representative-verified site classes; never delete physical sites."""
from collections import defaultdict
import hashlib
import json

import numpy as np

from .geometry import SubstrateSymmetry

VERSION = "site-equivalence-3"
EXACT_TOLERANCE = 1e-5
APPROXIMATE_TOLERANCES = (.01, .03, .06, .10)


def _match(slab, site, representative, symmetry, operation_index, tolerance):
    rotation, translation = symmetry.operations[operation_index]
    transformed = np.asarray(site["coordinate"]) @ rotation.T + translation
    _, shift = symmetry.lattice.get_distance_and_image(
        symmetry.lattice.get_fractional_coords(representative["coordinate"]),
        symmetry.lattice.get_fractional_coords(transformed))
    position_error = float(np.linalg.norm(transformed + shift @ slab.lattice.matrix - representative["coordinate"]))
    if position_error > tolerance:
        return None
    normals = np.asarray(site["normals"]) @ rotation.T
    target = np.asarray(representative["normals"])
    normal_tolerance = min(.15, max(1e-4, 2 * symmetry.slab_tolerance))
    if any(not np.any(np.linalg.norm(target - n, axis=1) <= normal_tolerance) for n in normals):
        return None
    mapping = symmetry.atom_mappings[operation_index]
    expected = {(int(a["index"]), tuple(a["image"])) for a in representative["surface_atoms"]}
    mapped, evidence = set(), []
    for atom in site["surface_atoms"]:
        index = int(atom["index"])
        rotated_image = np.asarray(atom["image"]) @ slab.lattice.matrix @ rotation.T @ np.linalg.inv(slab.lattice.matrix)
        if not np.allclose(rotated_image, np.rint(rotated_image), atol=1e-5):
            return None
        image = np.rint(rotated_image).astype(int) - mapping["images"][index] + shift
        endpoint = (mapping["indices"][index], tuple(int(v) for v in image))
        mapped.add(endpoint)
        evidence.append({"source_index": index, "source_image": list(atom["image"]),
                         "target_index": endpoint[0], "target_image": list(endpoint[1])})
    if mapped != expected:
        return None
    return {"representative": representative["site_id"], "operation_index": operation_index,
            "rotation": rotation.tolist(), "translation_A": translation.tolist(),
            "common_image_shift": shift.tolist(), "endpoint_mapping": evidence,
            "substrate_max_residual_A": symmetry.operation_residuals[operation_index],
            "position_residual_A": position_error, "site_mapping_tolerance_A": tolerance,
            "substrate_tolerance_A": symmetry.slab_tolerance}


def classify_sites(slab, sites, *, cancel_event=None, comparison_budget=100000,
                   symmetry_cache=None):
    """Every member maps directly to its representative; no similarity chaining.

    budget_group is absent from equivalence keys. Operations validate the whole
    substrate, species, properties and frozen subspaces without moving atoms.
    """
    cache = {} if symmetry_cache is None else symmetry_cache
    for site in sites:
        for field in ("symmetry_group", "exact_equivalence_id", "approximate_equivalence_id"):
            site[field] = site["site_id"]
        site["equivalence_evidence"] = {}
    if len(slab) > 512:
        return {"version": VERSION, "status": "skipped_size_budget", "groups": len(sites), "complete": False}
    levels = []
    for slab_tolerance in (EXACT_TOLERANCE, *APPROXIMATE_TOLERANCES):
        exact = slab_tolerance == EXACT_TOLERANCE
        field = "exact_equivalence_id" if exact else "approximate_equivalence_id"
        symmetry = cache.get(slab_tolerance)
        if symmetry is None:
            symmetry = cache[slab_tolerance] = SubstrateSymmetry(slab, slab_tolerance=slab_tolerance,
                proposal_tolerance=slab_tolerance if exact else 3 * slab_tolerance)
        tolerance = 1e-4 if exact else 2 * slab_tolerance + 1e-4
        representatives = defaultdict(list)
        comparisons, exhausted = 0, False
        for site in sites:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("位点等价分析已取消。")
            key = (site["side"], site["site_type"], len(site["normals"]),
                   tuple(sorted(a["element"] for a in site["surface_atoms"])))
            found = None
            for representative in representatives[key]:
                for index in range(len(symmetry.operations)):
                    if comparisons >= comparison_budget:
                        exhausted = True
                        break
                    comparisons += 1
                    found = _match(slab, site, representative, symmetry, index, tolerance)
                    if found:
                        break
                if found or exhausted:
                    break
            site[field] = found["representative"] if found else site["site_id"]
            if found:
                site["equivalence_evidence"][field] = found
            else:
                site["equivalence_evidence"].pop(field, None)
                representatives[key].append(site)
        levels.append({"substrate_tolerance_A": slab_tolerance, "site_mapping_tolerance_A": tolerance,
                       "groups": len({s[field] for s in sites}), "operations": len(symmetry.operations),
                       "comparisons": comparisons, "complete": not exhausted,
                       "partition": {s["site_id"]: s[field] for s in sites},
                       "evidence": {s["site_id"]: s["equivalence_evidence"][field]
                                    for s in sites if field in s["equivalence_evidence"]}})
    # Use the smallest complete level supported by the next level's identical
    # partition and operation count. The widest tolerance alone is not evidence
    # for replacing a physical site. Keep every level for inspection.
    chosen = levels[0]
    for level, following in zip(levels[1:], levels[2:]):
        if (level["complete"] and following["complete"] and level["groups"] < levels[0]["groups"]
                and level["partition"] == following["partition"]
                and level["operations"] == following["operations"]):
            chosen = level
            break
    for site in sites:
        site["symmetry_group"] = site["exact_equivalence_id"]
        site["approximate_equivalence_id"] = chosen["partition"][site["site_id"]]
        evidence = chosen["evidence"].get(site["site_id"])
        site["equivalence_evidence"].pop("approximate_equivalence_id", None)
        if evidence is not None:
            site["equivalence_evidence"]["approximate_equivalence_id"] = evidence
    return {"version": VERSION, "status": "bounded_verified_matches", "groups": levels[0]["groups"],
            "approximate_groups": chosen["groups"], "levels": levels,
            "selected_substrate_tolerance_A": chosen["substrate_tolerance_A"],
            "selection_policy": "smallest_complete_adjacent_partition_operation_plateau_else_exact",
            "complete": all(level["complete"] for level in levels),
            "scope": "direct_representative_whole_substrate_endpoint_direction_matches;complete_sites_retained"}


def representative_order(sites, *, approximate=True):
    """Round-robin equivalent members, keeping every site for later exploration."""
    field = "approximate_equivalence_id" if approximate else "exact_equivalence_id"
    groups = defaultdict(list)
    for site in sites:
        groups[site.get(field, site.get("site_id", id(site)))].append(site)
    for group in groups.values():
        group.sort(key=lambda s: s.get("site_id") != s.get(field))
    return [group[rank] for rank in range(max(map(len, groups.values()), default=0))
            for group in groups.values() if rank < len(group)]


def validate_classification(slab, sites, diagnostics, *, symmetry_cache=None):
    """Validate cached partitions and every representative mapping before reuse."""
    cache = {} if symmetry_cache is None else symmetry_cache
    info = diagnostics["symmetry"]
    if info.get("version") != VERSION:
        raise ValueError("位点等价关系版本不支持。")
    if info.get("status") == "skipped_size_budget":
        return
    by_id = {site["site_id"]: site for site in sites}
    for level in info["levels"]:
        tolerance = float(level["substrate_tolerance_A"])
        if tolerance not in (EXACT_TOLERANCE, *APPROXIMATE_TOLERANCES):
            raise ValueError("位点等价关系容差不支持。")
        symmetry = SubstrateSymmetry.from_dict(slab, diagnostics["symmetry_operations"][str(tolerance)])
        expected_mapping_tolerance = 1e-4 if tolerance == EXACT_TOLERANCE else 2*tolerance+1e-4
        if (symmetry.slab_tolerance != tolerance or set(level["partition"]) != set(by_id)
                or level["site_mapping_tolerance_A"] != expected_mapping_tolerance
                or level["operations"] != len(symmetry.operations)
                or level["groups"] != len(set(level["partition"].values()))):
            raise ValueError("位点等价关系的容差或成员身份无效。")
        for site_id, representative_id in level["partition"].items():
            if representative_id not in by_id or level["partition"][representative_id] != representative_id:
                raise ValueError("位点等价关系代表无效。")
            site, representative = by_id[site_id], by_id[representative_id]
            if site_id == representative_id:
                continue
            evidence = level["evidence"][site_id]
            index = evidence["operation_index"]
            if (isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(symmetry.operations)
                    or site["side"] != representative["side"] or site["site_type"] != representative["site_type"]
                    or _match(slab, site, representative, symmetry, index, level["site_mapping_tolerance_A"]) is None):
                raise ValueError("位点等价关系映射核验失败。")
        cache[tolerance] = symmetry
    exact, selected = info["levels"][0], next(level for level in info["levels"]
        if level["substrate_tolerance_A"] == info["selected_substrate_tolerance_A"])
    for site in sites:
        if (site["exact_equivalence_id"] != exact["partition"][site["site_id"]]
                or site["approximate_equivalence_id"] != selected["partition"][site["site_id"]]):
            raise ValueError("位点等价关系与已选分级不一致。")


def combination_id(centers, anchors, normal, symmetry, *, side="top"):
    """Exact class of actual labeled contacts, retaining all relative images.

    This groups combinations before fitting. It does not eliminate orientation
    samples or assume that molecular anchor permutations are interchangeable.
    """
    candidates = []
    cell = symmetry.slab.lattice.matrix
    for (rotation, _), mapping in zip(symmetry.operations, symmetry.atom_mappings, strict=True):
        records = []
        for anchor, atom in zip(anchors, centers, strict=True):
            i = int(atom["index"])
            rotated = np.rint(np.asarray(atom["image"]) @ cell @ rotation.T @ np.linalg.inv(cell)).astype(int)
            image = rotated - mapping["images"][i]
            records.append((int(anchor), mapping["indices"][i], tuple(int(v) for v in image)))
        records.sort()
        origin = np.array(records[0][2])
        canonical = [(a, i, tuple((np.array(im) - origin).tolist())) for a, i, im in records]
        direction = tuple(np.round(np.asarray(normal) @ rotation.T, 6))
        candidates.append(json.dumps([side, canonical, direction], separators=(",", ":")))
    return "combination-" + hashlib.sha256(min(candidates).encode()).hexdigest()[:20]
