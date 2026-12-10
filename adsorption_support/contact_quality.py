"""Shared target-contact evidence for generation, selection and delivery."""
import json

import numpy as np


VERSION = "target-contact-evidence-3"
HYDROGEN_BOND_MIN_ANGLE = 140.
LABELS = {"contact_preserved": "目标接触保持", "contact_distorted": "目标接触畸变",
          "contact_lost": "目标接触失联", "no_target_contacts": "自由接触探索",
          "unknown": "接触证据未核验"}


def distance_status(distance, lower, upper):
    if distance > upper + max(upper-lower, .25):
        return "contact_lost"
    return "contact_distorted" if distance < lower-1e-8 or distance > upper+1e-8 else "contact_preserved"


def fields(record):
    endpoint = record.get("endpoint_metrics") or {}
    if isinstance(endpoint, str):
        endpoint = json.loads(endpoint)
    status = endpoint.get("contact_status", record.get("contact_status", "unknown"))
    if status not in LABELS:
        status = "unknown"
    role = {"contact_preserved": "target_contact", "contact_distorted": "distorted_target",
            "contact_lost": "alternative_contact_exploration", "no_target_contacts": "free_exploration",
            "unknown": "unverified"}[status]
    return {"contact_status": status, "contact_role": role, "contact_quality_label": LABELS[status],
            "target_binding_mode": record.get("initial_binding_mode", record.get("binding_mode")),
            "contact_quality_version": VERSION}


def search_priority(record):
    return {"contact_preserved": 0, "no_target_contacts": 0, "unknown": 1,
            "contact_distorted": 2, "contact_lost": 3}[fields(record)["contact_status"]]


def target_metrics(slab, coordinates, contacts):
    """Audit original atom/image targets without inferring or exempting new bonds."""
    coordinates = np.asarray(coordinates, dtype=float)
    assessments, angles, flags = [], [], []
    deviation = 0.
    for edge in contacts:
        point = slab[int(edge["surface_index"])].coords + np.asarray(edge.get("image", (0, 0, 0))) @ slab.lattice.matrix
        anchor = coordinates[int(edge["molecule_index"])]
        distance = float(np.linalg.norm(anchor - point))
        lower, upper = edge["interval"]
        deviation += max(lower-distance, distance-upper, 0.) ** 2
        state = distance_status(distance, lower, upper)
        if distance < lower:
            flags.append("expected_contact_short")
        if distance > upper:
            flags.append("expected_contact_long")
        angle = None
        if edge.get("contact_class") == "hydrogen_bond":
            if edge.get("surface_donor_index") is not None:
                donor = slab[int(edge["surface_donor_index"])].coords + np.asarray(
                    edge.get("surface_donor_image", edge.get("image", (0, 0, 0)))) @ slab.lattice.matrix
                dh, ah = donor-point, anchor-point
            elif edge.get("donor_index") is not None:
                dh, ah = coordinates[int(edge["donor_index"])]-anchor, point-anchor
            else:
                dh = ah = None
                flags.append("hydrogen_bond_direction_unknown")
                if state == "contact_preserved":
                    state = "unknown"
            if dh is not None:
                norm = np.linalg.norm(dh) * np.linalg.norm(ah)
                angle = float(np.rad2deg(np.arccos(np.clip(np.dot(dh, ah)/norm, -1, 1)))) if norm > 1e-12 else 0.
                angles.append(angle)
                if angle < HYDROGEN_BOND_MIN_ANGLE:
                    flags.append("hydrogen_bond_direction_deviation")
                    if state == "contact_preserved":
                        state = "contact_distorted"
        assessments.append({"molecule_index": int(edge["molecule_index"]),
            "surface_index": int(edge["surface_index"]), "image": list(edge.get("image", (0, 0, 0))),
            "distance": distance, "interval": [lower, upper], "status": state,
            "hydrogen_bond_angle": angle})
    states = {row["status"] for row in assessments}
    status = ("no_target_contacts" if not assessments else "contact_lost" if "contact_lost" in states
              else "contact_distorted" if "contact_distorted" in states else "unknown" if "unknown" in states
              else "contact_preserved")
    anchors = {row["molecule_index"] for row in assessments}
    preserved = sum(all(a["status"] == "contact_preserved" for a in assessments if a["molecule_index"] == index)
                    for index in anchors)
    if contacts and status != "contact_preserved":
        flags.append("target_" + status)
    return {"contact_status": status, "contact_assessments": assessments, "contact_quality_version": VERSION,
            "contact_distances": [row["distance"] for row in assessments], "contact_deviation": deviation,
            "hydrogen_bond_angles": angles, "contact_flags": sorted(set(flags)),
            "target_anchor_count": len(anchors), "preserved_anchor_count": preserved,
            "anchor_retention_fraction": preserved/len(anchors) if anchors else None}


def annotate_plan(plan, candidates):
    details = plan.setdefault("selection_details", {})
    for index in plan["indices"]:
        quality = fields(candidates[index])
        detail = details.setdefault(index, {})
        detail.update(quality)
        detail["selection_explanation"] = quality["contact_quality_label"] + "；" + detail.get("selection_explanation", "几何与科研目标选样。")
    return plan
