"""Round, version, and hand-off invariants shared by the three result browsers."""

import hashlib
import json
from pathlib import Path

import pytest

from adsorption_support.result_selection import export_preview, export_selected, load_run
from adsorption_support.terminal_results import ResultBrowser
from adsorption_support.tests.test_result_selection import make_run


def add_scoring_round(root, name, goal):
    path = root / name
    path.mkdir()
    record = {"status": "completed", "research_goal": goal, "model_mode": "single_point",
              "vasp_task": "single_point_energy_forces" if goal == "training_data" else "geometry_optimization",
              "candidates": [{"candidate_id": i, "status": "evaluated"} for i in (6, 59)],
              "recommended": [{"candidate_id": 6, "state": "original", "file": "selected/6/POSCAR",
                               "selection_reason": name}]}
    (path / "backend.json").write_text(json.dumps(record), encoding="utf-8")


def test_without_postprocessing_uses_effective_goal_and_electronic_identity(tmp_path):
    root, rows = make_run(tmp_path)
    path = root / "metadata.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["effective_config"] = {"backend": {"postprocess": False, "research_goal": "training_data"}}
    meta["identity"] = {"molecular_charge": -1, "spin_multiplicity": 1, "combined_system_magnetic_state": None}
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert export_preview(root, rows)["candidates"][0]["research_goal"] == "training_data"
    _, loaded, _ = load_run(root)
    result = export_selected(root, loaded, tmp_path / "hand-off")
    info = json.loads(Path(result["selection"]).read_text(encoding="utf-8"))
    item = info["candidates"][0]
    assert item["vasp_task"] == "single_point_energy_forces"
    assert info["molecular_identity"] == meta["identity"]
    assert item["molecular_charge"] == -1 and item["molecular_spin_multiplicity"] == 1
    assert item["combined_system_magnetic_state"] is None


@pytest.mark.parametrize("first,second", [("training_data", "structure_search"), ("structure_search", "training_data")])
def test_checks_survive_round_switch_reopen_and_mixed_goal_conflict(tmp_path, first, second):
    root, _ = make_run(tmp_path)
    add_scoring_round(root, "refinement_a", first)
    add_scoring_round(root, "refinement_b", second)
    browser = ResultBrowser(root, write=lambda _: None)
    for command in ["round refinement_a", "view recommended", "pick 6", "note 6 原因", "round refinement_b", "q"]:
        browser.command(command)
    browser = ResultBrowser(root, write=lambda _: None)
    destination = tmp_path / "selected"
    browser.command(f"export {destination}")
    item, = json.loads(next(destination.glob("*/selection.json")).read_text(encoding="utf-8"))["candidates"]
    assert item["research_goal"] == first
    assert item["selection_refinement_id"] == "refinement_a"
    assert item["manifest_row"]["selection_reason"] == "refinement_a"
    assert item["user_note"] == "原因"
    browser.command("view original")
    browser.command("pick 59")
    with pytest.raises(ValueError, match="分开导出"):
        browser.command(f"export {tmp_path / 'mixed'}")
    assert not (tmp_path / "mixed").exists()
    browser.command("pick 6")
    browser.command("pick 6")
    browser.command(f"export {tmp_path / 'reselected'}")
    items = json.loads(next((tmp_path / "reselected").glob("*/selection.json")).read_text(encoding="utf-8"))["candidates"]
    assert {row["research_goal"] for row in items} == {second}


@pytest.mark.parametrize("command,destination,layout", [
    (r"export C:\Users\科研\selected", r"C:\Users\科研\selected", "directories"),
    (r'export "C:\two words\结果\" flat', "C:\\two words\\结果\\", "flat"),
    (r'export-recommended "\\server\group share\结果"', r"\\server\group share\结果", "directories"),
    (r"3 '\\server\share\selected'", r"\\server\share\selected", "directories"),
    ("export C:/work/selected flat", "C:/work/selected", "flat"),
])
def test_windows_export_preserves_destination(tmp_path, monkeypatch, command, destination, layout):
    from adsorption_support import terminal_results

    root, _ = make_run(tmp_path)
    add_scoring_round(root, "refinement_a", "training_data")
    browser = ResultBrowser(root, write=lambda _: None)
    browser.command("pick 6")
    monkeypatch.setattr(terminal_results, "_WINDOWS", True)
    calls = []

    def capture(output, rows, path, *, layout):
        calls.append((path, layout))
        return {"output": path, "count": len(rows)}

    # Do not write to a drive root or network share, even on Windows CI.
    monkeypatch.setattr(terminal_results, "export_selected", capture)
    browser.command(command)
    assert calls == [(destination, layout)]


@pytest.mark.parametrize("windows,arg,expected", [
    (True, r"relative\selected", r"relative\selected"),
    (True, r'"导出 目录\selected"', r"导出 目录\selected"),
    (False, r"relative\ directory/selected", "relative directory/selected"),
])
def test_export_paths_and_notes_round_trip(tmp_path, monkeypatch, windows, arg, expected):
    from adsorption_support import terminal_results

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(terminal_results, "_WINDOWS", windows)
    root, _ = make_run(tmp_path)
    browser = ResultBrowser(root, write=lambda _: None)
    browser.command("pick 6")
    browser.command(r"note 6 escaped\ space")
    browser.command(f"export {arg} directories")
    selection, = (tmp_path / expected).glob("*/selection.json")
    assert selection.with_name("manifest.csv").is_file()
    item, = json.loads(selection.read_text(encoding="utf-8"))["candidates"]
    assert item["user_note"] == "escaped space"


def test_centered_endpoint_reopen_uses_current_digest_and_still_rejects_tampering(tmp_path, monkeypatch):
    root, rows = make_run(tmp_path)
    (root / "metadata.json").write_text(json.dumps({"adsorbate_poscar_indices": [1]}), encoding="utf-8")
    source = root / rows[0]["file"]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    endpoint = dict(rows[0], structure_state="pre_relaxed", refinement_id="refinement_a", content_sha256=digest)

    def centered(src, target, metadata, row):
        target.write_bytes(src.read_bytes() + b"centered")
        return row, {}

    monkeypatch.setattr("adsorption_support.cell_representation.write_centered", centered)
    first = export_selected(root, [endpoint], tmp_path / "first")
    _, reopened, _ = load_run(first["output"])
    preview, = export_preview(first["output"], reopened)["candidates"]
    assert preview["source_sha256"] != digest
    assert reopened[0]["source_sha256"] == digest
    assert reopened[0]["content_sha256"] == preview["source_sha256"]
    export_selected(first["output"], reopened, tmp_path / "second")
    Path(first["files"][0]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="散列"):
        export_selected(first["output"], reopened, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_fill_respects_search_round_without_single_point_scores(tmp_path):
    from adsorption_support.tests.test_result_catalog import add_round
    root, _ = make_run(tmp_path)
    add_round(root, "refinement_a")
    add_scoring_round(root, "refinement_b", "training_data")
    messages = []
    browser = ResultBrowser(root, write=messages.append)
    for command in ("round refinement_b", "view original", "pick 6", "round refinement_a", "filter hypothesis=#59"):
        browser.command(command)
    original = browser.checked_sources.copy()
    with pytest.raises(ValueError, match="训练单点"):
        browser.command("fill 2")
    assert browser.checked_sources == original
    assert "勾选可见 0 · 隐藏 1 · 拟导出 1" in "\n".join(messages)
    browser.command("round refinement_b")
    browser.command("fill 2")
    assert {r["research_goal"] for r in browser.export_rows()} == {"training_data"}
    assert "勾选可见 1 · 隐藏 1 · 拟导出 2" in "\n".join(messages)
