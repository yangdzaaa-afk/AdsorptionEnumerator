"""Shared target-contact evidence for generation, selection and delivery."""
import json

import numpy as np


VERSION = "target-contact-evidence-2"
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
    assessments = []
    for edge in contacts:
        point = slab[int(edge["surface_index"])].coords + np.asarray(edge.get("image", (0, 0, 0))) @ slab.lattice.matrix
        distance = float(np.linalg.norm(np.asarray(coordinates)[int(edge["molecule_index"])] - point))
        lower, upper = edge["interval"]
        assessments.append({"molecule_index": int(edge["molecule_index"]),
            "surface_index": int(edge["surface_index"]), "image": list(edge.get("image", (0, 0, 0))),
            "distance": distance, "interval": [lower, upper], "status": distance_status(distance, lower, upper)})
    states = {row["status"] for row in assessments}
    status = ("no_target_contacts" if not assessments else "contact_lost" if "contact_lost" in states
              else "contact_distorted" if "contact_distorted" in states else "contact_preserved")
    return {"contact_status": status, "contact_assessments": assessments, "contact_quality_version": VERSION}


def annotate_plan(plan, candidates):
    details = plan.setdefault("selection_details", {})
    for index in plan["indices"]:
        quality = fields(candidates[index])
        detail = details.setdefault(index, {})
        detail.update(quality)
        detail["selection_explanation"] = quality["contact_quality_label"] + "；" + detail.get("selection_explanation", "几何与科研目标选样。")
    return plan
