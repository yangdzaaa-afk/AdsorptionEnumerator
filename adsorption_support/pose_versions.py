"""Build a separate, reopenable comparison from one verified initial POSCAR."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

from .result_catalog import _mapped_contact, decoded, generation_goal, structure_id, task_for_goal
from .result_selection import _expected_digest, load_run, safe_candidate_path


POSE_LABELS = {"original": "原始构型", "translation": "仅平移", "rotation": "仅转动", "joint": "平移和转动"}


def pose_file_versions(rows):
    """Bind labels to the bytes of the current representation, including after export."""
    return {r["file"]: {"variant": r["pose_variant"], "sha256": _expected_digest(r),
                        "candidate_id": str(r["candidate_id"])} for r in rows if r.get("pose_variant")}


def _same_measurement(value, expected):
    """Compare the full-precision CSV or in-memory value to the numerical report."""
    if isinstance(value, bool) or isinstance(expected, bool):
        return False
    try:
        return math.isfinite(float(expected)) and float(value) == float(expected)
    except (TypeError, ValueError, OverflowError):
        return False


def validate_pose_comparison(metadata, rows):
    """Allow exported subsets. Never silently assign a label to the wrong geometry."""
    report, files = metadata["pose_comparison"], metadata.get("pose_file_versions")
    if not isinstance(report, dict) or not isinstance(files, dict):
        raise ValueError("位姿对照元数据无效。")
    source, variants = report.get("source"), report.get("variants")
    if (not isinstance(source, dict) or not all(source.get(k) for k in ("root", "file", "sha256", "candidate_id"))
            or not isinstance(report.get("environment"), dict) or report.get("suggestion") not in POSE_LABELS
            or not isinstance(variants, dict) or set(variants) != set(POSE_LABELS) - {"original"}
            or not all(isinstance(v, dict) and isinstance(v.get("allowed"), bool) for v in variants.values())):
        raise ValueError("位姿对照缺少有效的来源或决策记录。")
    coverage = report.get("coordination_review")
    if "coordination_review" in report:
        if (not isinstance(coverage, dict) or coverage.get("version") != "co-coordination-review-1"
                or not isinstance(coverage.get("within_bounds"), bool)
                or coverage.get("model_suggestion") not in POSE_LABELS
                or coverage.get("review_suggestion") != (coverage["model_suggestion"] if coverage["within_bounds"] else "original")
                or report["suggestion"] not in ("original", coverage["review_suggestion"])):
            raise ValueError("位姿对照的配位范围与建议记录不一致。")
    for row in rows:
        if row.get("structure_state") == "pre_relaxed" and not row.get("pose_variant"):
            continue
        key = row.get("pose_variant")
        expected = files.get(row.get("file"))
        if (not isinstance(expected, dict) or not expected.get("sha256") or expected["sha256"] != _expected_digest(row)
                or expected.get("candidate_id") != str(row.get("candidate_id")) or expected.get("variant") != key
                or row.get("pose_source_sha256") != source["sha256"]
                or key != "original" and not variants.get(key, {}).get("allowed")):
            raise ValueError("位姿版本或来源与对照记录不一致。")
        action = {"shift": 0., "angle": 0.} if key == "original" else variants[key]
        if (str(row.get("pose_suggested")).lower() != str(key == report["suggestion"]).lower()
                or not _same_measurement(row.get("pose_shift"), action.get("shift"))
                or not _same_measurement(row.get("pose_angle"), action.get("angle"))):
            raise ValueError("位姿建议、平移量或轴转角与对照记录不一致，请重新核对该版本。")


def predict_pose(slab, co):
    # Labels are used by the desktop before the scientific stack is loaded.
    from .pose_correction import predict_pose as predict
    return predict(slab, co)


def _read_original(root, row):
    if row.get("structure_state") != "original" or row.get("pose_variant"):
        raise ValueError("请选择生成结果中的几何初态。")
    name = row["file"]
    path = safe_candidate_path(root, name)
    if path.relative_to(root).as_posix() != name or row.get("structure_id") != structure_id(name):
        raise ValueError("候选路径或结构编号不一致，请重新打开结果。")
    # The displayed row may include model scores or recommendations. Read only
    # the geometric hypothesis from the registered, digest-bound manifest.
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        matches = [item for item in csv.DictReader(handle) if item["file"] == name]
    if (len(matches) != 1 or matches[0]["candidate_id"] != str(row["candidate_id"])
            or (matches[0].get("structure_state") or "original") != "original"):
        raise ValueError("候选编号与几何初态清单不一致。")
    origin = matches[0]
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != _expected_digest(row) or digest != _expected_digest(origin):
        raise ValueError("候选 POSCAR 散列缺失或已变化，请重新核对来源。")
    raw = (root / "metadata.json").read_bytes()
    metadata = json.loads(raw)
    if "pose_comparison" in metadata:
        raise ValueError("请从原始生成结果重新建立位姿对照。")
    source = dict(root=str(root), file=name, candidate_id=origin["candidate_id"], sha256=digest,
                  flags=decoded(origin.get("flags"), []),
                  structure_id=structure_id(name), metadata_sha256=hashlib.sha256(raw).hexdigest())
    return origin, content, metadata, source


def load_pose_source(source, directory=None):
    """Reopen the exact parent. Only a missing recorded directory invites relocation."""
    root = Path(source["root"] if directory is None else directory).expanduser().resolve()
    if directory is None and not root.is_dir():
        return None
    changed = "原结果中的候选或任务信息已改变，或所选目录不是原任务。已保留当前位姿对照。"
    try:
        if hashlib.sha256((root / "metadata.json").read_bytes()).hexdigest() != source["metadata_sha256"]:
            raise ValueError(changed)
        result, rows, metadata = load_run(root)
        matches = [row for row in rows if row["file"] == source["file"]]
        if len(matches) != 1:
            raise ValueError(changed)
        row = matches[0]
        path = safe_candidate_path(root, row["file"])
        if (path.relative_to(root).as_posix() != source["file"] or row["structure_state"] != "original"
                or row["structure_id"] != source["structure_id"] or str(row["candidate_id"]) != str(source["candidate_id"])
                or _expected_digest(row) != source["sha256"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]):
            raise ValueError(changed)
    except FileNotFoundError as error:
        raise ValueError("原任务缺少元数据、清单或原始构型。已保留当前位姿对照。") from error
    return result, rows, metadata


def _mapped_structure(content, metadata):
    from pymatgen.io.vasp.inputs import Poscar

    structure = Poscar.from_str(content.decode("utf-8")).structure
    surface = metadata.get("substrate_poscar_indices") or []
    adsorbate = metadata.get("adsorbate_poscar_indices") or []
    indices = surface + adsorbate
    if (len(adsorbate) != 2 or not surface or any(type(i) is not int for i in indices)
            or sorted(indices) != list(range(1, len(structure) + 1))):
        raise ValueError("需要一个 CO 及完整、无重复的基底和吸附物编号映射。")
    return structure, surface, adsorbate, indices


def validate_pose_axis(content, metadata, row):
    """Use the digest-verified bytes. Centering translates both atoms together."""
    import numpy as np

    structure, _, adsorbate, _ = _mapped_structure(content, metadata)
    sites = [structure[i - 1] for i in adsorbate]
    symbols = [site.specie.symbol for site in sites]
    if (sorted(symbols) != ["C", "O"] or decoded(row.get("axis_elements")) != symbols
            or decoded(row.get("axis_atoms")) != [1, 2]):
        raise ValueError("位姿轴序与 POSCAR 原子映射不一致。")
    try:
        direction = np.asarray(decoded(row.get("approach_direction")), dtype=float)
        saved = float(row["axis_tilt_degrees"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("位姿采样方向或轴角记录无效。") from exc
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-12:
        raise ValueError("位姿采样方向无效。")
    axis = sites[1].coords - sites[0].coords
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(axis, direction)), axis @ direction))
    # The stored arccos is ill-conditioned for an exactly parallel axis.
    if not 0 <= saved <= 180 or not math.isclose(saved, angle, rel_tol=0, abs_tol=5e-6):
        raise ValueError("位姿轴角与 POSCAR 和采样方向不一致。")


def _checked_inputs(content, metadata, origin):
    import numpy as np
    from pymatgen.core import Structure

    identity = metadata.get("identity") or {}
    if (identity.get("molecular_charge") != 0 or metadata.get("molecular_charge") not in (0, None)
            or identity.get("hydrogen_count") != 0
            or identity.get("spin_multiplicity") not in (1, None)
            or metadata.get("molecular_spin_multiplicity") not in (1, None)
            or identity.get("graph_charge_differs_from_requested_state")
            or identity.get("graph_formal_charge") not in (0, None)):
        raise ValueError("位姿对照只支持已确认中性且未指定高自旋的 CO。")
    if (metadata.get("sampling") or {}).get("geometry_mode") != "slab":
        raise ValueError("CO 位姿对照仅用于周期平板表面。")
    structure, surface, adsorbate, indices = _mapped_structure(content, metadata)
    symbols = [structure[i - 1].specie.symbol for i in adsorbate]
    bonds = metadata.get("adsorbate_bonds") or []
    if (sorted(symbols) != ["C", "O"] or decoded(origin.get("axis_elements")) != symbols or len(bonds) != 1
            or {bonds[0]["i"], bonds[0]["j"]} != set(adsorbate) or bonds[0]["order"] != 3):
        raise ValueError("请核对分子图和氢数，仅支持一分子有明确三键的 CO。")
    if origin.get("anchor_element") not in (None, "", "C", "whole_molecule"):
        raise ValueError("CO 位姿对照仅支持 C 端朝向表面的假设。")
    for edge in decoded(origin.get("expected_contacts"), []):
        for key, mapping in (("surface", surface), ("molecule", adsorbate)):
            index = edge.get(key + "_index")
            if (type(index) is not int or not 0 <= index < len(mapping)
                    or edge.get(key + "_poscar_index") != mapping[index]):
                raise ValueError("接触记录与 POSCAR 原子映射不一致。")
    ids = np.array(adsorbate) - 1
    flags = structure.site_properties.get("selective_dynamics")
    if flags is not None and not np.all(np.array(flags)[ids]):
        raise ValueError("CO 含固定自由度，不能执行刚体位姿修正。")
    slab = Structure.from_sites([structure[i - 1] for i in surface], to_unit_cell=False)
    coords = structure.cart_coords[ids]
    if not .95 < np.linalg.norm(coords[1] - coords[0]) < 1.45:
        raise ValueError("需要未拆分、键长合理的 CO 初态。")
    return structure, slab, coords, symbols, indices


def _hypothesis(origin):
    # Allow-list geometry provenance. Never copy previous scores, repair
    # metrics, coverage, recommendations, notes or checkbox state to a child.
    fields = ("site_type", "site_index", "surface_side", "binding_mode", "contact_pattern",
              "anchor_element", "anchor_index", "anchor_poscar_index", "reference_site_id",
              "adsorbate_formula", "conformer_id", "local_environment", "binding_mode_semantics")
    record = {k: origin[k] for k in fields if origin.get(k)}
    for key in ("expected_contacts", "surface_atoms", "anchor_indices", "anchor_poscar_indices",
                "reference_site_atoms", "reference_position", "approach_direction"):
        if origin.get(key):
            record[key] = json.loads(origin[key])
    return record


def _records(origin, source, metadata, slab, coords, symbols, indices, report):
    import numpy as np
    from .binding import _frame
    from .geometry import SamplingOptions
    from .orientation import _reference_axis_rotation, rigid_orientation
    from .pipeline import _mapped_metrics
    from .screening import ContactScreen

    screen = ContactScreen(slab, SamplingOptions.from_dict(metadata["sampling"]))
    base = _hypothesis(origin)
    frame = _frame(base["approach_direction"])
    anchors = [i - 1 for i in base.get("anchor_indices", [])]
    direction = coords[1] - coords[0]
    length = np.linalg.norm(direction)
    # The prediction and its stored deltas use C,O order. Native molecular
    # indices, the ledger and POSCAR keep the original (possibly O,C) order.
    order = [("C", "O").index(s) for s in symbols]
    goal = source["research_goal"]
    rows = []
    for key in POSE_LABELS:
        action = None if key == "original" else report["variants"][key]
        if action is not None and not action["allowed"]:
            continue
        trial = coords if action is None else coords + np.asarray(action["delta"])[order]
        reason, flags, metrics = screen.evaluate(trial, symbols, base.get("expected_contacts", []))
        if reason:
            if action is None:
                raise ValueError(f"原始构型未通过几何复核（{reason}）。")
            # The run may have used stricter overlap settings than the predictor.
            action.update(allowed=False, reason=f"原任务碰撞检查拒绝（{reason}）")
            if report["suggestion"] == key:
                report["suggestion"] = "original"
            continue
        if action is None:
            flags = sorted(set(flags).union(source["flags"]))
        elif (base.get("expected_contacts") and rows[0][0]["contact_status"] == "contact_preserved"
              and metrics["contact_status"] != "contact_preserved"):
            # A preserved near-neighbour shell alone does not satisfy a
            # researcher's explicit atom/image contact intervals.
            action.update(reason="偏离原任务的目标接触，仅供手动比较", contact_status=metrics["contact_status"])
            if report["suggestion"] == key:
                report["suggestion"] = "original"
        axis = (trial[1] - trial[0]) / length
        if not np.isclose(np.linalg.norm(axis), 1., atol=1e-9, rtol=0):
            raise ValueError("位姿修正改变了 CO 键长。")
        matrix = _reference_axis_rotation(direction / length, axis)
        center = trial[anchors].mean(0) if anchors else trial.mean(0)
        name = f"CO_{source['sha256'][:12]}_{key}.vasp"
        metrics["contact_assessments"] = [_mapped_contact(edge, metadata) for edge in metrics["contact_assessments"]]
        record = dict(
            base, candidate_id=len(rows) + 1, file=name, pose_variant=key, pose_source_sha256=source["sha256"],
            pose_shift=action["shift"] if action else 0., pose_angle=action["angle"] if action else 0.,
            parent_structure_id=structure_id(rows[0][0]["file"]) if rows else None,
            status="flagged" if flags else "accepted", flags=flags, flag_count=len(flags),
            model_status="not_evaluated", research_goal=goal, vasp_task=task_for_goal(goal),
            actual_anchor_positions=trial[anchors].tolist(), axis_elements=symbols, axis_atoms=[1, 2],
            axis_tilt_degrees=float(np.degrees(np.arccos(np.clip(axis @ frame[:, 2], -1., 1.)))),
            height=float((center - base["reference_position"]) @ frame[:, 2]),
            orientation=rigid_orientation(matrix, coords.mean(0), trial.mean(0), frame,
                                          sampling={"method": "pose_comparison", "reference": source["sha256"]}),
            **_mapped_metrics(metrics, dict(enumerate(indices)), len(slab)))
        rows.append((record, trial))
    for row, _ in rows:
        row["pose_suggested"] = row["pose_variant"] == report["suggestion"]
    return rows


def create_pose_comparison(root, row, destination):
    """Publish an independent AE result. Only the supplied fresh path is written."""
    from .poscar_writer import CandidatePoscarWriter
    from .reporting import write_reports

    root = Path(root).expanduser().resolve()
    output = Path(destination).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"对照目录已存在：{output}")
    origin, content, metadata, source = _read_original(root, row)
    source.update(research_goal=row.get("research_goal") or generation_goal(metadata),
                  selection_refinement_id=row.get("selection_refinement_id") or None)
    structure, slab, coords, symbols, indices = _checked_inputs(content, metadata, origin)
    report = predict_pose(slab, coords[[symbols.index("C"), symbols.index("O")]])
    # Out-of-range coordination limits the advice, not the manual alternatives.
    # Preserve the frozen model choice in coordination_review before subsequent
    # checks of the source task's explicit contact intervals.
    if "coordination_review" in report:
        report["suggestion"] = report["coordination_review"]["review_suggestion"]
    report.update(source=source, delta_order=["C", "O"], delta_frame="source_cartesian_angstrom",
                  scope="Single neutral C-bound CO on a pure metal slab. Rigid geometry only. No energy, force or basin prediction.")
    records = _records(origin, source, metadata, slab, coords, symbols, indices, report)
    writer = CandidatePoscarWriter(slab, symbols, sorted(range(len(structure)), key=indices.__getitem__),
                                   "Experimental CO pose | unscored initial geometry")
    fields = ("schema_version", "scientific_defaults_version", "sampling", "repeat", "seed", "identity", "formula",
              "smiles", "input", "input_files", "effective_config", "molecular_charge", "molecular_spin_multiplicity",
              "substrate_poscar_indices", "adsorbate_poscar_indices", "adsorbate_bonds", "adsorbate_bond_source",
              "slab_atom_count", "adsorbate_atom_count", "molecular_graph_molblock", "surface_normal",
              "input_surface_index_by_poscar_index", "input_surface_index_by_slab_index", "boundary_conditions")
    result_meta = {k: metadata[k] for k in fields if k in metadata}
    result_meta.update(pose_comparison=report, stats={"status": "pose_comparison", "accepted": len(records)},
                       candidate_ledger="candidate_ledger.jsonl", adsorption_energy_calculated=False,
                       output_files=[record["file"] for record, _ in records])
    output.mkdir(exist_ok=False)
    try:
        with (output / "candidate_ledger.jsonl").open("x", encoding="utf-8") as ledger:
            for record, trial in records:
                target = output / record["file"]
                if record["pose_variant"] == "original":
                    target.write_bytes(content)
                    record["source_file_sha256"] = source["sha256"]
                else:
                    record["source_file_sha256"] = writer.write(target, trial)
                ledger.write(json.dumps({**record, "coords": trial.tolist()}, ensure_ascii=False, allow_nan=False) + "\n")
        rows = [record for record, _ in records]
        result_meta["pose_file_versions"] = pose_file_versions(rows)
        rejected = [{"pose_variant": key, "reason": variant["reason"], "pose_shift": variant["shift"],
                     "pose_angle": variant["angle"]} for key, variant in report["variants"].items()
                    if not variant["allowed"]]
        write_reports(output, rows, rejected, result_meta)
        return load_run(output)
    except BaseException:
        shutil.rmtree(output)
        raise
