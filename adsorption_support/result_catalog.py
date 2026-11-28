"""Portable structure identities and shared views for geometry/model results.

Only summary records are loaded. Coordinates and trajectories are read by the
viewer on demand; copied recommendations refer to their source entity.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


VIEWS = {"recommended": "推荐结构", "original": "全部几何初态", "endpoints": "模型终点",
         "review": "待检查", "all": "全部结构"}


def decoded(value, default=None):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return default
    return default if value is None else value


def relative_file(root, base, value):
    text = str(value or "").replace("\\", "/")
    path = PurePosixPath(text)
    if not text or path.is_absolute() or PureWindowsPath(text).drive:
        raise ValueError(f"后处理文件必须为任务内相对路径：{text}")
    resolved = (base / Path(*path.parts)).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"后处理路径越出任务目录：{text}")
    return resolved.relative_to(root.resolve()).as_posix()


def structure_id(file):
    # A relative path identifies an immutable structure version, including
    # its generation/refinement namespace; moving a whole task preserves it.
    return "structure:" + hashlib.sha256(str(file).encode("utf-8")).hexdigest()[:24]


def _mapped_contact(edge, metadata):
    edge = dict(edge)
    for role in ("molecule", "surface"):
        indices = metadata.get("adsorbate_poscar_indices" if role == "molecule" else "substrate_poscar_indices", [])
        index = edge.get(role + "_index")
        if role + "_poscar_index" not in edge and isinstance(index, int) and 0 <= index < len(indices):
            edge[role + "_poscar_index"] = indices[index]
    return edge


def _annotate(row, state="original", refinement=None):
    row.update(structure_id=structure_id(row["file"]), structure_state=state,
               refinement_id=refinement, recommended=False)
    row.setdefault("candidate_id", Path(row["file"]).stem)
    row["display_id"] = str(row["candidate_id"]) + (f"@{refinement}" if refinement else "")
    return row


def augment_catalog(root, rows, metadata):
    """Add every recorded refinement, including partially completed rounds."""
    root = Path(root).resolve()
    rows = [_annotate(dict(row)) for row in rows]
    originals = {str(row["candidate_id"]): row for row in rows}
    rounds, warnings = [], []
    manifests = set(root.glob("refinement_*/backend.json"))
    declared = (metadata.get("backend_refinement") or {}).get("manifest")
    if declared:
        try:
            manifests.add(root / relative_file(root, root, declared))
        except ValueError as error:
            warnings.append(str(error))
    for manifest in sorted(manifests):
        try:
            relative_file(root, root, manifest.relative_to(root).as_posix())
            record = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError("backend.json 必须为对象")
            rid = manifest.parent.name
            rounds.append({"id": rid, "manifest": manifest.relative_to(root).as_posix(),
                           "status": record.get("status"), "phase": record.get("phase"),
                           "error": record.get("error") or record.get("model_skip_reason"),
                           "models": record.get("models", []), "counts": record.get("counts", {})})
            endpoints = {}
            for item in record.get("candidates", []):
                if not item.get("file"):
                    continue
                cid = str(item.get("candidate_id", ""))
                base = originals.get(cid) or originals.get(str(item.get("parent_candidate_id"))) or {}
                row = deepcopy(base)
                file = relative_file(root, manifest.parent, item["file"])
                row.update(file=file, candidate_id=item.get("candidate_id"),
                           surface_side=item.get("surface_side") or base.get("surface_side"),
                           parent_structure_id=base.get("structure_id"),
                           initial_expected_contacts=decoded(base.get("expected_contacts"), []),
                           model_status=item.get("status"), numerical_converged=item.get("numerical_converged"),
                           model_energy_eV=item.get("energy_eV"), models=record.get("models", []),
                           model_agreement=next((r for r in record.get("model_agreement", {}).get("candidates", [])
                                                 if str(r.get("candidate_id")) == cid), None),
                           events=item.get("events", []), actual_contact_basis="geometric_neighbours_after_pre_relaxation")
                # Original placement diagnostics describe the parent, not a
                # relaxed geometry that may no longer be a rigid rotation.
                for key in ("orientation", "placement_score", "repair_of", "local_environment"):
                    row["initial_" + key] = row.get(key)
                    row[key] = None
                row["anchor_index"] = row["anchor_element"] = None
                contacts = [_mapped_contact(edge, metadata) for edge in item.get("actual_contacts", [])]
                row["expected_contacts"] = contacts
                row["contact_distances"] = [edge.get("distance") for edge in contacts]
                row["anchor_poscar_indices"] = sorted({edge["molecule_poscar_index"] for edge in contacts
                                                         if edge.get("molecule_poscar_index") is not None})
                row["anchor_indices"] = sorted({edge["molecule_index"] + 1 for edge in contacts if "molecule_index" in edge})
                row["binding_mode"] = item.get("binding_mode", f"actual_{len(row['anchor_indices'])}_anchors")
                row["surface_atoms"] = item.get("surface_atoms", [])
                metrics = item.get("metrics") or {}
                row["nearest_pair"] = _mapped_contact(metrics["nearest_pair"], metadata) if metrics.get("nearest_pair") else None
                row["min_surface_distance"] = (row["nearest_pair"] or {}).get("distance")
                row["flags"] = [*decoded(base.get("flags"), []), *item.get("identity_events", [])]
                if item.get("geometry_reason"):
                    row["flags"].append(item["geometry_reason"])
                if item.get("numerical_converged") is False:
                    row["flags"].append("model_not_converged")
                _annotate(row, "pre_relaxed", rid)
                endpoints[cid] = row
                rows.append(row)
            for selected in record.get("recommended", []):
                cid = str(selected.get("candidate_id", ""))
                origin = selected.get("state", "original")
                row = endpoints.get(cid) if origin == "pre_relaxed" else originals.get(cid)
                file = relative_file(root, manifest.parent, selected["file"])
                if row is None:
                    row = _annotate({**selected, "file": file}, origin, rid)
                    rows.append(row)
                row.setdefault("recommendations", []).append({"refinement_id": rid, "file": file,
                    "reason": selected.get("selection_reason"), "state": origin})
                row["recommended"] = True
                row["selection_reason"] = selected.get("selection_reason")
                # Relative energies are meaningful only inside this round's
                # same-model composition/settings group.
                if origin == "pre_relaxed":
                    row["relative_model_energy_eV"] = selected.get("relative_primary_model_energy_eV")
                    row["energy_quantity"] = selected.get("energy_quantity")
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
            warnings.append(f"{manifest.name} / {manifest.parent.name}：{error}")
    active = Path(str(declared)).parent.name if declared else (rounds[-1]["id"] if rounds else None)
    # Default recommendations come from the declared active round. Older
    # rounds remain discoverable instead of being silently overwritten.
    for row in rows:
        row["active_recommended"] = any(r["refinement_id"] == active for r in row.get("recommendations", []))
        row["needs_review"] = bool(decoded(row.get("flags"), []) or row.get("events")
                                   or (row.get("model_agreement") or {}).get("rank_span", 0))
    return rows, {"refinement_runs": rounds, "active_refinement": active,
                  "catalog_warnings": warnings,
                  "default_view": "recommended" if any(r["active_recommended"] for r in rows) else "original"}


def view_rows(rows, view="all", refinement=None, active=None):
    if view not in VIEWS:
        raise ValueError("结果视图：" + ", ".join(VIEWS))
    return [row for row in rows if
            (not refinement or view == "original" or row.get("refinement_id") == refinement
             or any(r["refinement_id"] == refinement for r in row.get("recommendations", [])))
            and (view == "all" or view == "original" and row.get("structure_state", "original") == "original"
                 or view == "endpoints" and row.get("structure_state") == "pre_relaxed"
                 or view == "review" and row.get("needs_review")
                 or view == "recommended" and any(r["refinement_id"] == (refinement or active)
                                                   for r in row.get("recommendations", [])))]
