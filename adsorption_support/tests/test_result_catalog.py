"""Identity, portable model rounds and selected-byte provenance."""

import json
import shutil

import pytest

from adsorption_support.result_catalog import screening_summary, view_rows
from adsorption_support.result_selection import export_selected, load_run, safe_candidate_path, save_browser_state, load_browser_state
from adsorption_support.tests.test_result_selection import make_run


@pytest.fixture(autouse=True)
def catalog_export_byte_stubs(monkeypatch):
    """Catalog tests use text sentinels, not POSCARs; geometry has its own tests."""
    def copy_stub(source, target, metadata, record):
        shutil.copyfile(source, target)
        return record, None
    monkeypatch.setattr("adsorption_support.cell_representation.write_centered", copy_stub)


def add_round(root, name, *, status="completed", missing=False):
    directory = root / name
    endpoint = directory / "structures/6/POSCAR"
    endpoint.parent.mkdir(parents=True)
    if not missing:
        endpoint.write_bytes((name + " endpoint\n").encode())
    selected = directory / "selected/0001/POSCAR"
    selected.parent.mkdir(parents=True)
    selected.write_bytes(b"selected copy\n")
    record = {"status": status, "models": [{"kind": "test"}], "candidates": [
        {"candidate_id": 6, "file": "structures/6/POSCAR", "status": "step_limit", "numerical_converged": False,
         "actual_contacts": [{"molecule_index": 0, "surface_index": 1, "image": [-1, 0, 0], "distance": 1.9}],
         "metrics": {"nearest_pair": {"molecule_index": 0, "surface_index": 1, "distance": 1.52}},
         "energy_eV": -10., "events": []}], "recommended": [
        {"candidate_id": 6, "file": "selected/0001/POSCAR", "state": "pre_relaxed", "selection_reason": "diversity"}]}
    (directory / "backend.json").write_text(json.dumps(record), encoding="utf-8")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    metadata.update(backend_refinement={"manifest": name + "/backend.json"},
                    adsorbate_poscar_indices=[37, 38, 39], substrate_poscar_indices=[1, 35])
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_distinct_versions_active_recommendations_and_move(tmp_path):
    root, _ = make_run(tmp_path)
    add_round(root, "refinement_one")
    add_round(root, "refinement_two", status="cancelled")
    result, rows, _ = load_run(root)
    assert len(rows) == 4 and len({row["structure_id"] for row in rows}) == 4
    recommended = view_rows(rows, "recommended", active=result["active_refinement"])
    assert len(recommended) == 1 and recommended[0]["refinement_id"] == "refinement_two"
    assert len(view_rows(rows, "original")) == 2
    assert len(view_rows(rows, "endpoints")) == 2
    row = recommended[0]
    assert row["expected_contacts"][0]["surface_poscar_index"] == 35
    assert row["anchor_poscar_indices"] == [37]
    assert row["nearest_pair"]["molecule_poscar_index"] == 37
    save_browser_state(root, [rows[0]["file"], row["file"]], row["file"])
    moved = tmp_path / "移动后的任务"
    shutil.copytree(root, moved)
    moved_result, moved_rows, _ = load_run(moved)
    assert [r["structure_id"] for r in moved_rows] == [r["structure_id"] for r in rows]
    assert load_browser_state(moved)["checked_structure_ids"] == [rows[0]["structure_id"], row["structure_id"]]
    exported = export_selected(moved, [rows[0], row], tmp_path / "export", layout="directories")
    assert [open(file, "rb").read() for file in exported["files"]] == [
        safe_candidate_path(moved, rows[0]["file"]).read_bytes(), safe_candidate_path(moved, row["file"]).read_bytes()]
    assert moved_result["active_refinement"] == result["active_refinement"]


def test_missing_endpoint_never_recovers_other_round_poscar(tmp_path):
    root, _ = make_run(tmp_path)
    add_round(root, "refinement_one")
    add_round(root, "refinement_two", missing=True)
    result, _, _ = load_run(root)
    assert result["missing_files"] == ["refinement_two/structures/6/POSCAR"]
    with pytest.raises(FileNotFoundError):
        safe_candidate_path(root, "refinement_two/structures/6/POSCAR")


def test_broken_optional_round_keeps_originals_and_explains_error(tmp_path):
    root, _ = make_run(tmp_path)
    directory = root / "refinement_broken"
    directory.mkdir()
    (directory / "backend.json").write_text("{", encoding="utf-8")
    result, rows, _ = load_run(root)
    assert len(rows) == 2 and result["catalog_warnings"]


def test_read_only_results_keep_personal_state_and_prefer_newer_selection(tmp_path, monkeypatch):
    from adsorption_support import result_selection
    root, rows = make_run(tmp_path)
    save_browser_state(root, [rows[0]["file"]], rows[0]["file"])
    atomic = result_selection._atomic_json
    def denied(path, value):
        if path.parent == root:
            raise PermissionError("read-only shared results")
        return atomic(path, value)
    monkeypatch.setattr(result_selection, "_atomic_json", denied)
    saved = save_browser_state(root, [rows[1]["file"]], rows[1]["file"], notes={rows[1]["file"]: "个人备注"})
    assert saved["state_storage"]
    restored = load_browser_state(root)
    assert restored["checked_files"] == [rows[1]["file"]]
    assert restored["notes"][rows[1]["file"]] == "个人备注"


def test_screening_summary_distinguishes_soap_request_failure_and_real_model_use(tmp_path):
    root, _ = make_run(tmp_path)
    add_round(root, "refinement_one")
    path = root / "refinement_one/backend.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(models=[], counts={"model_relaxation_attempts": 0}, candidates=[])
    record["recommended"][0]["state"] = "original_diversity"
    path.write_text(json.dumps(record), encoding="utf-8")
    result, rows, _ = load_run(root)
    summary = "\n".join(screening_summary(result, rows))
    assert "推荐 1 个；候选库 2 个" in summary
    assert "ML 未启用" in summary and "未计算模型能量" in summary
    assert str(root / "refinement_one/selected") in summary
    record.update(status="failed", settings={"models": [{"kind": "mace"}]}, error="load failed")
    path.write_text(json.dumps(record), encoding="utf-8")
    result, rows, _ = load_run(root)
    assert "ML 请求未完成：load failed" in "\n".join(screening_summary(result, rows))
    record.update(models=[{"name": "test-model"}], counts={"model_energy_force_evaluations": 0})
    path.write_text(json.dumps(record), encoding="utf-8")
    result, rows, _ = load_run(root)
    assert "尚无有效 ML 评估" in "\n".join(screening_summary(result, rows))
    record.update(counts={"model_relaxation_attempts": 3, "model_energy_force_evaluations": 9, "numerical_converged": 2})
    path.write_text(json.dumps(record), encoding="utf-8")
    result, rows, _ = load_run(root)
    summary = "\n".join(screening_summary(result, rows))
    assert "成功能量/力计算 9 次" in summary and "数值收敛 2 个" in summary
    assert "没有模型终点入选" in summary


def test_recommended_export_ignores_filters_and_checks_and_reopens_after_move(tmp_path):
    from adsorption_support.terminal_results import ResultBrowser
    root, original_rows = make_run(tmp_path)
    add_round(root, "refinement_one")
    add_round(root, "refinement_two")
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    browser = ResultBrowser(root, write=lambda _: None)
    browser.checked.add(original_rows[1]["file"])
    browser.view = "original"
    browser.filters = {"element": "Impossible"}
    assert not browser.visible()
    browser.command(f'export-recommended "{tmp_path / "exports"}"')
    exported = next((tmp_path / "exports").iterdir())
    moved = tmp_path / "复制给同学"
    shutil.move(exported, moved)
    result, rows, metadata = load_run(moved)
    assert result["default_view"] == "all" and len(rows) == len(result["files"]) == 1
    assert not result["missing_files"] and not result["catalog_warnings"]
    row = rows[0]
    assert row["refinement_id"] == "refinement_two" and row["structure_state"] == "pre_relaxed"
    assert row["source_structure_id"]
    assert row["source_file"] == "refinement_two/structures/6/POSCAR"
    assert safe_candidate_path(moved, row["file"]).read_bytes() == b"refinement_two endpoint\n"
    assert json.loads(row["expected_contacts"])[0]["surface_poscar_index"] == 35
    assert metadata["adsorbate_poscar_indices"] == [37, 38, 39]
    assert "backend_refinement" not in metadata
    assert "独立选样集合 1 个" in "\n".join(screening_summary(result, rows))
    assert ResultBrowser(moved).visible()[0]["file"] == row["file"]
    assert all(path.read_bytes() == content for path, content in before.items())
