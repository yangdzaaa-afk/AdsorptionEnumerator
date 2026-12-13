"""Portable result browsing state and centred selected-POSCAR export.

Browsing uses only standard-library modules. Centred exports lazily load the
geometry layer when atom roles are available. Reopening and export never
modify candidate files.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import tempfile
import uuid

from .result_catalog import generation_goal, structure_id, task_for_goal, view_rows


_GENERATED_CANDIDATE_NAME = re.compile(r"[\w-]+_[\w-]+\.vasp")


def _root(output):
    root = Path(output).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"结果目录不存在：{root}")
    return root


def _parts(value):
    text = os.fspath(value).strip()
    if not text or "\x00" in text:
        raise ValueError("候选文件名为空或无效。")
    windows = PureWindowsPath(text)
    path = PurePosixPath(text.replace("\\", "/"))
    return text, path, path.is_absolute() or bool(windows.drive)


def _inside(root, path):
    resolved = path.resolve()
    return resolved if resolved.is_relative_to(root) else None


def safe_candidate_path(output, row_file) -> Path:
    """Resolve a manifest file within the current run, never an old directory.

    Relative paths are preferred. Stale absolute paths may be recovered by a
    unique basename in the current run. Ambiguous names and escaping symlinks
    fail explicitly rather than opening a different candidate.
    """
    return _candidate_path(_root(output), row_file)


def _candidate_path(root, row_file):
    text, path, absolute = _parts(row_file)
    if not absolute and ".." in path.parts:
        raise ValueError(f"候选路径不能越出结果目录：{row_file}")
    if absolute:
        original = _inside(root, Path(text))
        if original is not None and original.is_file():
            return original
    else:
        candidate = _inside(root, root.joinpath(*path.parts))
        if candidate is None:
            raise ValueError(f"候选路径指向结果目录之外：{row_file}")
        if candidate.is_file():
            return candidate
        if len(path.parts) > 1:
            # Nested POSCAR files are distinct refinement versions. Never
            # recover a missing endpoint as another round's same basename.
            raise FileNotFoundError(f"当前结果目录中找不到候选：{row_file}")
    basename = path.name
    direct = _inside(root, root / basename)
    if direct is not None and direct.is_file():
        return direct
    matches = []
    for candidate in root.rglob(basename):
        resolved = _inside(root, candidate)
        if resolved is not None and resolved.is_file() and resolved not in matches:
            matches.append(resolved)
    if len(matches) > 1:
        raise ValueError(f"结果目录内有多个同名候选，无法自动选择：{basename}")
    if matches:
        return matches[0]
    raise FileNotFoundError(f"当前结果目录中找不到候选：{row_file}")


def _candidate_entry(root, value):
    if value is None or value == "":
        return None, None
    try:
        path = _candidate_path(root, value)
    except FileNotFoundError:
        _, path, absolute = _parts(value)
        if not absolute and ".." in path.parts:
            raise ValueError(f"候选路径不能越出结果目录：{value}") from None
        # A missing selection remains visible in browser state, allowing a
        # user to restore its file without silently losing the checkbox.
        key = path.name if absolute else path.as_posix()
        return key, None
    return path.relative_to(root).as_posix(), path


def _portable_key(root, value):
    return _candidate_entry(root, value)[0]


def _scan_candidate_files(root, names):
    """Index exact generated-style filenames under an already resolved root."""
    names = {name for name in names if name and _GENERATED_CANDIDATE_NAME.fullmatch(name)}
    if not names:
        return {}
    files = {}
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if entry.name not in names or not entry.is_file(follow_symlinks=False):
                    continue
                if os.name == "nt":
                    attributes = entry.stat(follow_symlinks=False).st_file_attributes
                    if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        continue
                files[entry.name] = root / entry.name
    except OSError:
        # A directory can allow direct file access even if listing fails.
        return {}
    return files


def load_run(output) -> tuple[dict, list[dict], dict]:
    """Reopen a result directory, including one copied or moved elsewhere.

    Returns a GUI-compatible result dictionary, manifest rows, and an in-memory
    metadata copy. Missing candidates stay in rows and ``missing_files``;
    ``files`` contains only current files. Nothing is written to the source.
    """
    root = _root(output)
    metadata_path = root / "metadata.json"
    csv_path = root / "manifest.csv"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"metadata.json 必须是对象：{metadata_path}")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "file" not in reader.fieldnames:
            raise ValueError(f"manifest.csv 缺少 file 列：{csv_path}")
        rows = [dict(row) for row in reader]
    if "pose_comparison" in metadata:
        from .pose_versions import validate_pose_axis, validate_pose_comparison
        validate_pose_comparison(metadata, rows)
    # Reuse validated original paths while adding records from refinements.
    scanned = _scan_candidate_files(root, (row.get("file") for row in rows))
    resolved = {}
    for row in rows:
        name = row.get("file")
        if not name or name in scanned:
            continue
        key, path = _candidate_entry(root, name)
        row["file"] = key
        if path is not None:
            resolved[key] = path
    resolved.update(scanned)
    from .result_catalog import augment_catalog
    rows, catalog = augment_catalog(root, rows, metadata)
    files, missing = [], []
    for row in rows:
        if not row.get("file"):
            continue
        path = resolved.get(row["file"])
        if path is None:
            row["file"], path = _candidate_entry(root, row["file"])
        if path is None:
            missing.append(row["file"])
        else:
            if row.get("pose_variant") and "pose_comparison" in metadata:
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != _expected_digest(row):
                    raise ValueError(f"位姿对照 POSCAR 散列已改变：{path.name}。请重新核对来源。")
                validate_pose_axis(content, metadata, row)
            files.append(str(path))
    reports = {"csv": str(csv_path), "metadata": str(metadata_path), "xlsx": None,
               "rejections_csv": str(root / "rejections.csv") if (root / "rejections.csv").is_file() else None}
    if (root / "adsorption_report.xlsx").is_file():
        reports["xlsx"] = str(root / "adsorption_report.xlsx")
    metadata["reports"] = reports.copy()
    metadata["output_files"] = files
    for key, basename in (("candidate_ledger", "candidate_ledger.jsonl"),
                          ("membership", "membership.csv")):
        if (root / basename).is_file():
            metadata[key] = str(root / basename)
    plot = root / "adsorption_sites.png"
    result = {**reports, "output": str(root), "files": files,
              "coverage_assessment": metadata.get("coverage_assessment"),
              "stats": metadata.get("stats", {}), "missing_files": missing,
              "plot": str(plot) if plot.is_file() else None, **catalog}
    if isinstance(metadata.get("backend_refinement"), dict):
        result["backend"] = metadata["backend_refinement"].copy()
    return result, rows, metadata


def _atomic_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=f".{path.name}-",
                                         suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_browser_state(output, checked_files, current_file=None, **extra) -> dict:
    """Atomically persist checkboxes, current candidate and optional UI state."""
    root = _root(output)
    checked = list(dict.fromkeys(
        value for item in checked_files if (value := _portable_key(root, item)) is not None
    ))
    state = {**extra, "schema_version": "adsorption-browser-state-2",
             "saved_utc": datetime.now(timezone.utc).isoformat(),
             "checked_files": checked, "current_file": _portable_key(root, current_file)}
    state["checked_structure_ids"] = [structure_id(file) for file in checked]
    state["current_structure_id"] = structure_id(state["current_file"]) if state["current_file"] else None
    try:
        _atomic_json(root / "browse_state.json", state)
    except PermissionError:
        path = _personal_state_path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        state["state_storage"] = str(path)
        _atomic_json(path, state)
    return state


def _personal_state_path(root):
    from .task_store import default_store_path
    manifest = root / "manifest.csv"
    digest = hashlib.sha256(manifest.read_bytes() if manifest.is_file() else str(root).encode())
    try:
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        stable = {"input": metadata.get("input"), "seed": metadata.get("seed"),
                  "input_sha256": {name: item.get("sha256") for name, item in metadata.get("input_files", {}).items()}}
        digest.update(json.dumps(stable, sort_keys=True).encode())
    except (OSError, ValueError, AttributeError):
        pass
    identity = digest.hexdigest()
    return default_store_path().parent / "browser-state" / f"{identity}.json"


def load_browser_state(output) -> dict:
    """Load browsing preferences without changing the scientific run metadata."""
    root = _root(output)
    default = {"schema_version": "adsorption-browser-state-2", "checked_files": [],
               "current_file": None}
    path = root / "browse_state.json"
    personal = _personal_state_path(root)
    if path.is_file() and personal.is_file():
        try:
            local_time = json.loads(path.read_text(encoding="utf-8")).get("saved_utc", "")
            personal_time = json.loads(personal.read_text(encoding="utf-8")).get("saved_utc", "")
            if personal_time > local_time:
                path = personal
        except (OSError, ValueError, AttributeError):
            pass
    if not path.is_file():
        path = personal
        if not path.is_file():
            return default
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(state, dict) or state.get("schema_version") != "adsorption-browser-state-2"
                or not isinstance(state.get("checked_files", []), list)):
            raise ValueError("浏览状态必须包含勾选文件列表。")
        checked = list(dict.fromkeys(
            value for item in state.get("checked_files", []) if (value := _portable_key(root, item)) is not None
        ))
        if "notes" in state:
            if not isinstance(state["notes"], dict):
                raise ValueError("备注必须为字典。")
            state["notes"] = {_portable_key(root, key): value for key, value in state["notes"].items()}
        if "checked_sources" in state:
            sources = state["checked_sources"]
            if not isinstance(sources, dict) or any(not isinstance(item, dict) for item in sources.values()):
                raise ValueError("勾选来源记录无效。")
        return {**default, **state, "checked_files": checked,
                "current_file": _portable_key(root, state.get("current_file"))}
    except (OSError, TypeError, ValueError) as error:
        return {**default, "state_error": f"{type(error).__name__}: {error}"}


def _table_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    return value


def _expected_digest(row):
    # sha256 describes the file in this directory. Source digests can refer
    # to pre-centring coordinates, or to the parent of a model endpoint.
    return (row.get("sha256") or row.get("content_sha256")
            or (row.get("source_file_sha256") if row.get("structure_state") != "pre_relaxed" else None))


def selection_source(row, result, refinement):
    """Capture the version and purpose at check time, independent of later filters."""
    state = row.get("structure_state") or "original"
    rid = row.get("refinement_id") if state == "pre_relaxed" else refinement
    rounds = result.get("refinement_runs", [])
    if not rounds:
        rid = row.get("selection_refinement_id") or rid
    source = next((item for item in rounds if item["id"] == rid), None)
    if rid and rounds and not source:
        raise ValueError(f"未找到已勾选的轮次 {rid}，请核对并重新勾选。")
    if not source and not rounds:
        source = row
    source = source or {}
    goal = source.get("research_goal") or result.get("generation_goal") or generation_goal({})
    pose = ({"pose_variant": row["pose_variant"], "pose_source_sha256": row.get("pose_source_sha256")}
            if row.get("pose_variant") else {})
    return {**pose, "structure_id": row.get("structure_id") or structure_id(row["file"]),
            "structure_state": state, "candidate_id": str(row.get("candidate_id", "")),
            "selection_refinement_id": rid or None, "research_goal": goal,
            "vasp_task": source.get("vasp_task") or task_for_goal(goal),
            "content_sha256": _expected_digest(row)}


def browser_notes(rows, state, metadata):
    """Show CO handoff notes even without UI state; an explicit edit (including "") wins."""
    notes = dict(state.get("notes", {}))
    if metadata.get("pose_comparison") and metadata.get("exported_selection"):
        for row in rows:
            if row.get("pose_variant") and row.get("user_note"):
                notes.setdefault(row["file"], row["user_note"])
    return notes


def checked_rows(rows, result, checked, sources, notes):
    """Reconstruct only the checked rows from the round bound to each checkbox."""
    resolved = []
    remaining = set(checked)
    for row in rows:
        name = row["file"]
        if name not in remaining:
            continue
        remaining.remove(name)
        saved = sources.get(name)
        if not saved:
            if len(result.get("refinement_runs", [])) > 1 and not row.get("refinement_id"):
                raise ValueError(f"缺少 {name} 的勾选轮次，请取消后在目标轮次重新勾选。")
            saved = selection_source(row, result, result.get("active_refinement"))
        rid = saved["selection_refinement_id"]
        if selection_source(row, result, rid) != saved:
            raise ValueError(f"{name} 的结构版本或勾选用途已变化，请核对并重新勾选。")
        if row.get("structure_state") == "original" and result.get("refinement_runs"):
            # A pre-refinement check remains a geometry selection even when
            # additional scores were recorded between saving and reopening.
            row = view_rows([row], "original", refinement=rid or "")[0]
        resolved.append({**row, **saved, "candidate_id": row.get("candidate_id"),
                         "user_note": notes.get(name, row.get("user_note", ""))})
    if remaining:
        raise ValueError(f"结果缺少 {len(remaining)} 条已勾选记录，请核对结果目录后再导出。")
    return resolved


def selection_conflict(rows):
    goals = {row["research_goal"] for row in rows if row.get("research_goal")}
    if len(goals) > 1:
        return "已勾选训练单点和结构优化两种用途，请按用途分开导出。"
    return ""


def selection_counts(total, visible):
    """Selections outside the current filters still count toward the export."""
    return f"勾选可见 {visible:,} · 隐藏 {total-visible:,} · 拟导出 {total:,}"


def _metadata(root):
    path = root / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def export_preview(output, selected_rows):
    """Read-only source audit and size/category preview; creates no directories."""
    from .result_catalog import in_category, decoded
    from .contact_quality import fields as contact_quality
    root, rows, seen = _root(output), [], {}
    metadata = _metadata(root)
    if "pose_comparison" in metadata:
        from .pose_versions import validate_pose_axis, validate_pose_comparison
        selected_rows = list(selected_rows)
        validate_pose_comparison(metadata, selected_rows)
    identity = metadata.get("identity") or {}
    electronic_state = {
        "molecular_charge": identity.get("molecular_charge", metadata.get("molecular_charge")),
        "molecular_spin_multiplicity": identity.get("spin_multiplicity", metadata.get("molecular_spin_multiplicity")),
        "combined_system_magnetic_state": identity.get("combined_system_magnetic_state"),
    }
    for row in selected_rows:
        path = safe_candidate_path(root, row.get("file", ""))
        rid = row.get("selection_refinement_id") or row.get("refinement_id") or None
        goal = row.get("research_goal") or generation_goal(metadata)
        task = task_for_goal(goal)
        if row.get("vasp_task") and row["vasp_task"] != task:
            raise ValueError(f"{path.name} 的科研用途与标注任务冲突，请核对轮次。")
        version = (rid, goal, row.get("structure_state", "original"), row.get("user_note") or "")
        if path in seen:
            if seen[path] != version:
                raise ValueError(f"{path.name} 有多份轮次、状态或备注记录，请分开导出。")
            continue
        seen[path] = version
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        expected = _expected_digest(row)
        if expected and digest != expected:
            raise ValueError(f"候选源结构散列已改变：{path.name}；请重新核对构型。")
        if row.get("pose_variant") and "pose_comparison" in metadata:
            validate_pose_axis(data, metadata, row)
        pose = ({k: row.get(k) for k in ("pose_variant", "pose_suggested", "pose_shift", "pose_angle", "pose_source_sha256")}
                if row.get("pose_variant") else {})
        rows.append({**contact_quality(row), **pose, "candidate_id": row.get("candidate_id"), "source_file": path.relative_to(root).as_posix(),
                     "source_sha256": digest, "previous_digest_verified": bool(expected), "bytes": len(data),
                     "structure_state": row.get("structure_state", "original"),
                     "structure_id": row.get("structure_id") or structure_id(path.relative_to(root).as_posix()),
                     "research_goal": goal, "vasp_task": task, "selection_refinement_id": rid,
                     "user_note": row.get("user_note") or "", **electronic_state,
                     "closest_self_image": decoded(row.get("closest_self_image")),
                     "flags": decoded(row.get("flags"), []),
                     "non_equilibrium": in_category(row, "non_equilibrium")})
    # A true pose_suggested flag can also mean abstention. Explain the source
    # comparison once, even when the researcher exports a different version.
    context = {}
    if metadata.get("pose_comparison") and any(row.get("pose_variant") for row in rows):
        from .result_labels import pose_advice
        context["pose_advice"] = f"原对照几何提示：{pose_advice(metadata['pose_comparison'])}。不代表能量排序或后处理推荐。"
    return {**context, "count": len(rows), "source_bytes": sum(row["bytes"] for row in rows),
            "unregistered_digest_count": sum(not row["previous_digest_verified"] for row in rows),
            "non_equilibrium_count": sum(row["non_equilibrium"] for row in rows),
            "self_image_warning_count": sum("periodic_image_close_contact" in (item["flags"] or []) for item in rows),
            "candidates": rows, "read_only": True, "conflict": selection_conflict(rows),
            "molecular_identity": identity}


def export_selected(output, selected_rows, destination, *, layout="flat") -> dict:
    """Export periodic-equivalent centred POSCARs with source and output hashes.

    All sources are checked before creating the export directory. Duplicate
    selections are copied once. Failure removes only this call's new directory
    and raises; no success dictionary is returned for partial exports.
    """
    if layout not in {"flat", "directories"}:
        raise ValueError("导出布局必须为 flat 或 directories。")
    selected_rows = list(selected_rows)
    preview = export_preview(output, selected_rows)
    if preview["conflict"]:
        raise ValueError(preview["conflict"])
    checked = {row["source_file"]: row for row in preview["candidates"]}
    root = _root(output)
    source_metadata = root / "metadata.json"
    metadata = _metadata(root)
    center = bool(metadata.get("adsorbate_poscar_indices"))
    prepared, seen = [], set()
    for row in selected_rows:
        record = dict(row)
        path = safe_candidate_path(root, record.get("file", ""))
        if path in seen:
            continue
        seen.add(path)
        prepared.append((record, path))
    if not prepared:
        raise ValueError("请至少勾选一个有效构型。")
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    exported = destination / f"selected_poscars_{stamp}_{uuid.uuid4().hex[:8]}"
    exported.mkdir(exist_ok=False)
    records, selections, files = [], [], []
    names = set()
    try:
        for ordinal, (record, source) in enumerate(prepared, start=1):
            name = source.name
            if name in names:
                name = f"{ordinal:05d}_{name}"
                while name in names:
                    name = f"{ordinal:05d}_{name}"
            names.add(name)
            if layout == "directories":
                stem = Path(name).stem if Path(name).suffix else name
                directory = exported / f"{ordinal:05d}_{stem}"
                directory.mkdir(exist_ok=False)
                name = (directory.relative_to(exported) / "POSCAR").as_posix()
            target = exported / name
            source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
            source_key = source.relative_to(root).as_posix()
            item = checked[source_key]
            if source_digest != item["source_sha256"]:
                raise OSError(f"候选文件在导出预检后发生变化：{source.name}")
            representation = None
            if center:
                from .cell_representation import write_centered
                record, representation = write_centered(source, target, metadata, record)
            else:
                shutil.copyfile(source, target)
            if hashlib.sha256(source.read_bytes()).hexdigest() != source_digest:
                raise OSError(f"候选文件在导出期间发生变化：{source.name}")
            target_digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if not center and source_digest != target_digest:
                raise OSError(f"导出后文件校验不一致：{source.name}")
            records.append({**record, "file": name, "source_file": source_key,
                            "source_structure_id": item["structure_id"], "structure_id": structure_id(name),
                            "source_sha256": source_digest, "sha256": target_digest,
                            "content_sha256": target_digest, "source_file_sha256": target_digest,
                            "research_goal": item["research_goal"], "vasp_task": item["vasp_task"],
                            "selection_refinement_id": item["selection_refinement_id"]})
            selections.append({**item, "file": name, "sha256": target_digest,
                               "cell_representation": representation,
                               "manifest_row": record})
            files.append(str(target))
        if metadata.get("pose_comparison"):
            from .pose_versions import pose_file_versions
            metadata["pose_file_versions"] = pose_file_versions(records)
            parent = next((r["structure_id"] for r in records if r.get("pose_variant") == "original"), None)
            if parent:
                for record in records:
                    if record.get("pose_variant") and record["pose_variant"] != "original":
                        record["parent_structure_id"] = parent
        manifest_path = exported / "manifest.csv"
        headers = list(dict.fromkeys(key for row in records for key in row))
        with manifest_path.open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            writer.writerows({key: _table_value(value) for key, value in row.items()} for row in records)
        selection_path = exported / "selection.json"
        _atomic_json(selection_path, {"schema_version": "adsorption-selection-1",
                                     **({"pose_advice": preview["pose_advice"]} if "pose_advice" in preview else {}),
                                     "source_output": str(root), "count": len(files),
                                     "molecular_identity": preview["molecular_identity"],
                                     "research_goal": selections[0]["research_goal"], "vasp_task": selections[0]["vasp_task"],
                                     "layout": layout,
                                     "created_utc": datetime.now(timezone.utc).isoformat(),
                                     "candidates": selections})
        # The small export is a reopenable desktop/terminal task in its own
        # right; no original candidate pool is needed for bonds or contacts.
        if source_metadata.is_file():
            if metadata.get("coverage_assessment"):
                metadata["source_search_coverage"] = metadata.pop("coverage_assessment")
            for key in ("backend_refinement", "candidate_ledger", "membership", "report_error"):
                metadata.pop(key, None)
            metadata.update(exported_selection={"source_output": str(root), "count": len(files),
                                                 "research_goal": selections[0]["research_goal"],
                                                 "vasp_task": selections[0]["vasp_task"]},
                            stats={"accepted": len(files), "status": "exported_subset"},
                            output_files=[row["file"] for row in records],
                            reports={"csv": "manifest.csv", "metadata": "metadata.json", "xlsx": None})
            if center:
                from .cell_representation import REPRESENTATION_VERSION
                metadata["cell_representation_version"] = REPRESENTATION_VERSION
            _atomic_json(exported / "metadata.json", metadata)
            save_browser_state(exported, [], records[0]["file"], result_view="all",
                               notes={row["file"]: row.get("user_note", "") for row in records})
    except BaseException:
        shutil.rmtree(exported)
        raise
    return {"output": str(exported), "files": files, "csv": str(manifest_path),
            "selection": str(selection_path), "count": len(files), "layout": layout}
