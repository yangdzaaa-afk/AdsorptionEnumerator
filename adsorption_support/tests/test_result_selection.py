"""Portable browser state and selected structure copies use only the stdlib."""

import csv
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest

from adsorption_support.result_selection import (
    export_selected,
    load_browser_state,
    load_run,
    safe_candidate_path,
    save_browser_state,
)


def make_run(tmp_path):
    output = tmp_path / "中文 结果" / "one run"
    output.mkdir(parents=True)
    rows = [
        {"candidate_id": "6", "file": "co2_ontop011_0000006.vasp", "binding_mode": "pair_cross_center",
         "anchor_indices": "[1, 3]", "expected_contacts": '[{"image": [-1, 0, 0], "distance": 1.9}]'},
        {"candidate_id": "59", "file": "co2_ontop011_0000059.vasp", "binding_mode": "pair_cross_center",
         "anchor_indices": "[1, 3]", "expected_contacts": "[]"},
    ]
    for row, content in zip(rows, [b"POSCAR one\r\n1\r\ncoordinates one\r\n", b"POSCAR two\n1\ncoordinates two\n"], strict=True):
        (output / row["file"]).write_bytes(content)
    with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "metadata.json").write_text(json.dumps({
        "schema_version": "adsorption-enumerator-3.2", "stats": {"accepted": 2, "status": "completed"},
        "reports": {"metadata": str(output / "metadata.json")},
        "output_files": [str(output / row["file"]) for row in rows],
    }), encoding="utf-8")
    (output / "rejections.csv").write_text("status,reason\n", encoding="utf-8")
    (output / "candidate_ledger.jsonl").write_text('{"candidate_id":6}\n', encoding="utf-8")
    return output, rows


def snapshot(output):
    return {path.relative_to(output).as_posix(): path.read_bytes()
            for path in output.rglob("*") if path.is_file()}


def test_load_run_rebuilds_paths_after_copy_or_move_and_never_changes_sources(tmp_path):
    output, rows = make_run(tmp_path)
    old_metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    # Simulate older manifests with absolute paths; the old directory remains
    # present, so an unsafe fallback would still open the wrong location.
    with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**row, "file": str(output / row["file"])} for row in rows)
    before = snapshot(output)
    moved = tmp_path / "移动结果 with spaces"
    shutil.copytree(output, moved)
    (output / rows[0]["file"]).write_bytes(b"old location must not be opened")
    result, loaded_rows, metadata = load_run(moved)
    assert Path(result["output"]) == moved.resolve()
    assert all(Path(file).parent == moved.resolve() for file in result["files"])
    assert [{key: row[key] for key in rows[0]} for row in loaded_rows] == rows
    assert all(row["structure_id"] and row["structure_state"] == "original" for row in loaded_rows)
    assert metadata["stats"] == old_metadata["stats"]
    assert metadata["output_files"] == result["files"]
    assert Path(metadata["candidate_ledger"]).parent == moved.resolve()
    assert snapshot(moved) == before
    assert safe_candidate_path(moved, str(output / rows[0]["file"])).read_bytes() != b"old location must not be opened"


def test_chinese_and_windows_filename_recovery_stays_in_current_directory(tmp_path):
    output, rows = make_run(tmp_path)
    assert safe_candidate_path(output, f"C:\\旧结果\\{rows[0]['file']}") == (output / rows[0]["file"]).resolve()
    subdirectory = output / "子目录"
    subdirectory.mkdir()
    (subdirectory / "POSCAR").write_bytes(b"nested structure")
    assert safe_candidate_path(output, "子目录/POSCAR") == (subdirectory / "POSCAR").resolve()
    assert safe_candidate_path(output, "/old/run/subdir/POSCAR") == (subdirectory / "POSCAR").resolve()


def test_missing_file_is_reported_and_does_not_discard_other_rows(tmp_path):
    output, rows = make_run(tmp_path)
    (output / rows[1]["file"]).unlink()
    result, loaded_rows, _ = load_run(output)
    assert len(loaded_rows) == 2
    assert len(result["files"]) == 1
    assert result["missing_files"] == [rows[1]["file"]]
    with pytest.raises(FileNotFoundError):
        safe_candidate_path(output, rows[1]["file"])


def test_path_traversal_symlinks_and_ambiguous_basenames_do_not_open_outside_run(tmp_path):
    output, _ = make_run(tmp_path)
    outside = tmp_path / "outside.vasp"
    outside.write_bytes(b"outside user work")
    with pytest.raises(ValueError, match="越出"):
        safe_candidate_path(output, "../../../outside.vasp")
    link = output / "linked.vasp"
    try:
        link.symlink_to(outside)
    except (NotImplementedError, OSError):
        pass
    else:
        with pytest.raises(ValueError, match="之外"):
            safe_candidate_path(output, "linked.vasp")
    for name in ["part A", "part B"]:
        directory = output / name
        directory.mkdir()
        (directory / "POSCAR").write_bytes(name.encode())
    with pytest.raises(ValueError, match="多个同名"):
        safe_candidate_path(output, "/gone/POSCAR")


def test_load_run_rejects_a_symlink_even_with_a_generated_candidate_name(tmp_path):
    output, rows = make_run(tmp_path)
    outside = tmp_path / "outside.vasp"
    outside.write_bytes(b"outside user work")
    candidate = output / rows[0]["file"]
    candidate.unlink()
    try:
        candidate.symlink_to(outside)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Cannot create a symlink: {exc}")
    with pytest.raises(ValueError, match="之外"):
        load_run(output)


def test_browser_state_preserves_checks_current_position_filters_and_missing_files(tmp_path):
    output, rows = make_run(tmp_path)
    scientific = (output / "metadata.json").read_bytes()
    checked = [str(output / rows[0]["file"]), rows[1]["file"], rows[0]["file"], "missing.vasp"]
    state = save_browser_state(output, checked, rows[1]["file"], page=4,
                               mode_filter="pair_cross_center", environment_filter="Ni/Ag",
                               scroll_fraction=.75)
    assert state["checked_files"] == [rows[0]["file"], rows[1]["file"], "missing.vasp"]
    assert not list(output.glob(".browse_state.json-*.tmp"))
    moved = tmp_path / "复制后 结果"
    shutil.copytree(output, moved)
    loaded = load_browser_state(moved)
    assert loaded == state
    assert loaded["current_file"] == rows[1]["file"]
    assert loaded["page"] == 4
    assert loaded["scroll_fraction"] == .75
    assert (output / "metadata.json").read_bytes() == scientific


def test_bad_browser_state_and_failed_save_preserve_previous_file(tmp_path):
    output, rows = make_run(tmp_path)
    assert load_browser_state(output)["checked_files"] == []
    save_browser_state(output, [rows[0]["file"]], rows[0]["file"])
    original = (output / "browse_state.json").read_bytes()
    with patch("adsorption_support.result_selection.os.replace", side_effect=OSError("rename failed")):
        with pytest.raises(OSError, match="rename failed"):
            save_browser_state(output, [rows[1]["file"]], rows[1]["file"])
    assert (output / "browse_state.json").read_bytes() == original
    assert not list(output.glob(".browse_state.json-*.tmp"))
    (output / "browse_state.json").write_text("{invalid JSON", encoding="utf-8")
    state = load_browser_state(output)
    assert state["checked_files"] == []
    assert "state_error" in state


def test_export_selected_copies_exact_bytes_and_preserves_candidate_contact_records(tmp_path):
    output, rows = make_run(tmp_path)
    before = snapshot(output)
    destination = tmp_path / "导出 POSCAR"
    destination.mkdir()
    sentinel = destination / "existing user file"
    sentinel.write_bytes(b"keep this file")
    first = export_selected(output, [rows[1], rows[0], rows[1]], destination)
    second = export_selected(output, [rows[0]], destination)
    assert first["output"] != second["output"]
    assert first["count"] == 2
    for row, file in zip([rows[1], rows[0]], first["files"], strict=True):
        assert Path(file).read_bytes() == (output / row["file"]).read_bytes()
    with Path(first["csv"]).open(encoding="utf-8-sig", newline="") as handle:
        exported_rows = list(csv.DictReader(handle))
    assert [row["candidate_id"] for row in exported_rows] == ["59", "6"]
    assert exported_rows[1]["expected_contacts"] == rows[0]["expected_contacts"]
    selection = json.loads(Path(first["selection"]).read_text(encoding="utf-8"))
    assert selection["count"] == 2
    assert "pose_advice" not in selection
    assert selection["candidates"][1]["manifest_row"] == rows[0]
    assert len(selection["candidates"][0]["sha256"]) == 64
    assert snapshot(output) == before
    assert sentinel.read_bytes() == b"keep this file"


def test_export_missing_source_fails_before_creating_any_destination_output(tmp_path):
    output, rows = make_run(tmp_path)
    (output / rows[1]["file"]).unlink()
    destination = tmp_path / "not created"
    with pytest.raises(FileNotFoundError):
        export_selected(output, rows, destination)
    assert not destination.exists()


def test_export_copy_failure_cleans_only_its_own_directory(tmp_path):
    output, rows = make_run(tmp_path)
    before = snapshot(output)
    destination = tmp_path / "exports"
    existing = destination / "previous successful export"
    existing.mkdir(parents=True)
    (existing / "POSCAR").write_bytes(b"previous result")
    original_copy = shutil.copyfile
    calls = 0

    def fail_second(source, target):
        nonlocal calls
        calls += 1
        if calls == 2:
            Path(target).write_bytes(b"partial file")
            raise OSError("simulated disk failure")
        return original_copy(source, target)

    with patch("adsorption_support.result_selection.shutil.copyfile", side_effect=fail_second):
        with pytest.raises(OSError, match="simulated disk failure"):
            export_selected(output, rows, destination)
    assert list(destination.iterdir()) == [existing]
    assert (existing / "POSCAR").read_bytes() == b"previous result"
    assert snapshot(output) == before


def test_export_duplicate_basenames_keeps_both_candidates(tmp_path):
    output, _ = make_run(tmp_path)
    records = []
    for index, name in enumerate(["first", "second"]):
        directory = output / name
        directory.mkdir()
        (directory / "POSCAR").write_bytes(name.encode())
        records.append({"candidate_id": index, "file": f"{name}/POSCAR"})
    result = export_selected(output, records, tmp_path / "exports")
    assert result["count"] == 2
    assert len({Path(path).name for path in result["files"]}) == 2
    assert [Path(path).read_bytes() for path in result["files"]] == [b"first", b"second"]


def test_export_rejects_empty_selection_and_preserves_source(tmp_path):
    output, _ = make_run(tmp_path)
    before = snapshot(output)
    with pytest.raises(ValueError, match="至少勾选"):
        export_selected(output, [], tmp_path / "exports")
    assert snapshot(output) == before


def test_directory_layout_uses_poscar_filename_and_keeps_notes_and_contacts(tmp_path):
    output, rows = make_run(tmp_path)
    rows[0]["user_note"] = "跨两个金属，优先送算"
    before = snapshot(output)
    result = export_selected(output, rows, tmp_path / "export dirs", layout="directories")
    assert result["layout"] == "directories"
    assert len({Path(path).parent for path in result["files"]}) == 2
    assert {Path(path).name for path in result["files"]} == {"POSCAR"}
    for row, path in zip(rows, result["files"], strict=True):
        assert Path(path).read_bytes() == (output / row["file"]).read_bytes()
    exported = json.loads(Path(result["selection"]).read_text(encoding="utf-8"))
    assert exported["layout"] == "directories"
    assert exported["candidates"][0]["manifest_row"]["user_note"] == rows[0]["user_note"]
    assert exported["candidates"][0]["manifest_row"]["expected_contacts"] == rows[0]["expected_contacts"]
    assert snapshot(output) == before
    with pytest.raises(ValueError, match="布局"):
        export_selected(output, rows, tmp_path / "unknown layout", layout="invalid")
