import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support import pose_versions
from adsorption_support.cell_representation import source_frame
from adsorption_support.result_catalog import decoded
from adsorption_support.result_selection import (
    checked_rows, export_selected, load_run, selection_source,
)
from adsorption_support.tests.test_single_point import geometric_run


def _prediction(slab, co):
    assert slab.composition.reduced_formula == "Cu"
    assert np.isclose(co[1, 2] - co[0, 2], np.linalg.norm(co[1] - co[0]))
    pivot = co.mean(axis=0)
    theta = np.deg2rad(5)
    rotation = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0],
                         [-np.sin(theta), 0, np.cos(theta)]])
    turn = (co - pivot) @ rotation.T + pivot - co
    shift = np.tile([0., 0., 0.08], (2, 1))
    return {
        "version": "mechanics-probe", "environment": {"metal": "Cu"}, "suggestion": "translation",
        "variants": {k: dict(delta=delta.tolist(), shift=distance, angle=angle, allowed=allowed,
                             reason="通过" if allowed else "禁止联合", gain=0.01, votes=8)
                     for k, delta, distance, angle, allowed in [
                         ("translation", shift, 0.08, 0., True),
                         ("rotation", turn, 0., 5., True),
                         ("joint", shift + turn, 0.08, 5., False)]},
    }


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(pose_versions, "predict_pose", _prediction)
    run = geometric_run(tmp_path)
    _, rows, _ = load_run(run["output"])
    return Path(run["output"]), rows[0]


def test_pose_versions_roundtrip(source, tmp_path):
    root, row = source
    before = {f.name: f.read_bytes() for f in root.iterdir() if f.is_file()}
    out = tmp_path / "对照"
    pose_versions.create_pose_comparison(root, row, out)
    assert before == {f.name: f.read_bytes() for f in root.iterdir() if f.is_file()}
    run, rows, meta = load_run(out)
    assert run["stats"]["attempted"] == 4 and run["stats"]["accepted"] == 3
    assert [r["pose_variant"] for r in rows] == ["original", "translation", "rotation"]
    assert [r["pose_suggested"] for r in rows] == [False, True, False]
    assert not any(r["recommended"] for r in rows)
    assert len({r["source_file_sha256"] for r in rows}) == len(rows)
    assert rows[2]["parent_structure_id"] == rows[0]["structure_id"]
    assert (out / rows[0]["file"]).read_bytes() == before[row["file"]]
    assert not meta["pose_comparison"]["variants"]["joint"]["allowed"]
    assert meta["pose_comparison"]["source"]["sha256"] == row["source_file_sha256"]
    assert float(rows[2]["axis_tilt_degrees"]) == pytest.approx(5.)
    assert float(rows[1]["min_surface_distance"]) == pytest.approx(float(row["min_surface_distance"]) + .08)
    original = Poscar.from_file(root / row["file"]).structure
    rotated = Poscar.from_file(out / rows[2]["file"]).structure
    np.testing.assert_allclose(rotated.cart_coords[:-2], original.cart_coords[:-2], atol=1e-12)
    np.testing.assert_allclose(rotated.cart_coords[-2:].mean(0), original.cart_coords[-2:].mean(0), atol=1e-12)
    assert not np.allclose(rotated.cart_coords[-2:], original.cart_coords[-2:])
    name = rows[2]["file"]
    snapshot = selection_source(rows[2], run, None)
    with pytest.raises(ValueError, match="重新勾选"):
        checked_rows([{**rows[2], "pose_variant": "translation"}], run, [name], {name: snapshot}, {})
    with pytest.raises(ValueError, match="位姿版本"):
        export_selected(out, [{**rows[2], "pose_variant": "translation"}], tmp_path)
    chosen = checked_rows(rows[::-1], run, [name], {name: snapshot}, {name: "仅选转动"})
    delivery = export_selected(out, chosen, tmp_path, layout="directories")
    target = Path(delivery["files"][0])
    selection = json.loads((target.parent.parent / "selection.json").read_text(encoding="utf-8"))
    assert selection["count"] == 1
    assert selection["candidates"][0]["pose_variant"] == "rotation"
    assert selection["candidates"][0]["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    _, reopened, info = load_run(target.parent.parent)
    assert len(reopened) == 1 and reopened[0]["user_note"] == "仅选转动"
    assert info["identity"] == meta["identity"]
    assert info["pose_comparison"] == meta["pose_comparison"]
    restored, rec = source_frame(Poscar.from_file(target).structure, reopened[0], info)
    assert restored.species == original.species
    assert np.array_equal(restored.site_properties["selective_dynamics"], original.site_properties["selective_dynamics"])
    np.testing.assert_allclose(restored.cart_coords, rotated.cart_coords, atol=1e-12)
    assert rec["nearest_pair"]["image"] == decoded(rows[2]["nearest_pair"])["image"]
    assert rec["contact_assessments"] == decoded(rows[2]["contact_assessments"])


def test_pose_suggestion_respects_original_contact_interval(source, tmp_path):
    root, row = source
    manifest = root / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    edges = decoded(records[0]["expected_contacts"])
    edges[0]["interval"] = [2.05, 2.10]  # Original at 2.08 Å, translated to 2.16 Å.
    records[0]["expected_contacts"] = json.dumps(edges)
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    _, rows, meta = pose_versions.create_pose_comparison(root, row, tmp_path / "narrow")
    report = meta["pose_comparison"]
    assert report["suggestion"] == "original" and rows[0]["pose_suggested"]
    assert rows[0]["contact_status"] == "contact_preserved"
    assert rows[1]["contact_status"] != "contact_preserved" and not rows[1]["pose_suggested"]
    assert rows[1]["pose_variant"] == "translation" and report["variants"]["translation"]["allowed"]
    assert "目标接触" in report["variants"]["translation"]["reason"]


def test_pose_versions_fail_closed(source, tmp_path):
    root, row = source
    out = tmp_path / "new"
    for change in [{"structure_state": "pre_relaxed"}, {"candidate_id": "99"}, {"source_file_sha256": ""}]:
        with pytest.raises(ValueError):
            pose_versions.create_pose_comparison(root, {**row, **change}, out)
    path = root / "metadata.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    for change in [{"adsorbate_poscar_indices": [13, 13]}, {"adsorbate_poscar_indices": [14, 13]},
                   {"substrate_poscar_indices": list(range(12, 0, -1))},
                   {"identity": {**original["identity"], "molecular_charge": 1}},
                   {"sampling": {**original["sampling"], "geometry_mode": "particle"}}]:
        path.write_text(json.dumps({**original, **change}), encoding="utf-8")
        with pytest.raises(ValueError):
            pose_versions.create_pose_comparison(root, row, out)
    path.write_text(json.dumps(original), encoding="utf-8")
    (root / row["file"]).write_bytes(b"swapped")
    with pytest.raises(ValueError, match="散列"):
        pose_versions.create_pose_comparison(root, row, out)
    assert not out.exists()


def test_pose_versions_stationary(source, tmp_path, monkeypatch):
    root, row = source
    out = tmp_path / "new"

    def stay(slab, co):
        report = _prediction(slab, co)
        for action in report["variants"].values():
            action.update(allowed=False, reason="不适用")
        return {**report, "suggestion": "original"}

    monkeypatch.setattr(pose_versions, "predict_pose", stay)
    _, rows, meta = pose_versions.create_pose_comparison(root, row, out)
    assert len(rows) == 1 and rows[0]["pose_suggested"]
    assert meta["pose_comparison"]["variants"]["rotation"]["reason"] == "不适用"
    with pytest.raises(FileExistsError):
        pose_versions.create_pose_comparison(root, row, out)
    assert (out / rows[0]["file"]).is_file()
    meta["pose_comparison"]["variants"] = {}
    (out / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="决策"):
        load_run(out)


def test_outside_coverage_preserves_manual_choices_and_model_identity(source, tmp_path, monkeypatch):
    root, row = source
    original = (root / row["file"]).read_bytes()

    def unsupported(slab, co):
        prediction = _prediction(slab, co)
        prediction["coordination_review"] = dict(version="co-coordination-review-1", references=0,
            mean=5., std=0., within_bounds=False, bounds=None,
            model_suggestion="translation", review_suggestion="original")
        return prediction

    monkeypatch.setattr(pose_versions, "predict_pose", unsupported)
    output = tmp_path / "review"
    _, rows, meta = pose_versions.create_pose_comparison(root, row, output)
    assert [r["pose_variant"] for r in rows] == ["original", "translation", "rotation"]
    assert [r["pose_suggested"] for r in rows] == [True, False, False]
    assert meta["pose_comparison"]["coordination_review"]["model_suggestion"] == "translation"
    delivery = export_selected(output, [rows[1]], tmp_path)
    _, reopened, info = load_run(delivery["output"])
    assert reopened[0]["pose_variant"] == "translation" and not reopened[0]["pose_suggested"]
    assert info["pose_comparison"] == meta["pose_comparison"]
    assert (root / row["file"]).read_bytes() == (output / rows[0]["file"]).read_bytes() == original
    meta["pose_comparison"]["suggestion"] = "translation"
    with pytest.raises(ValueError, match="配位范围"):
        pose_versions.validate_pose_comparison(meta, rows)


@pytest.mark.parametrize(("references", "within", "count", "reason"), [
    (0, False, 0, "无相同 C 接触数的参考"),
    (53, False, 12, "金属配位超出参考范围"),
    (53, True, 4, "同类共 53 例，相近样本不足（4/12）"),
    (53, True, 12, "预计几何收益或支持票数不足"),
])
def test_co_terminal_explains_abstention_after_export_without_repredicting(
        source, tmp_path, monkeypatch, references, within, count, reason):
    from adsorption_support.result_selection import export_preview
    from adsorption_support.terminal_results import ResultBrowser

    root, row = source

    def decision(slab, co):
        report = _prediction(slab, co)
        report["suggestion"] = "original" if within else "translation"
        report["environment"].update(supported=count == 12, support_count=count)
        report["coordination_review"] = dict(
            version="co-coordination-review-1", references=references, within_bounds=within,
            model_suggestion=report["suggestion"], review_suggestion="original")
        return report

    monkeypatch.setattr(pose_versions, "predict_pose", decision)
    review = tmp_path / "review"
    _, rows, meta = pose_versions.create_pose_comparison(root, row, review)
    monkeypatch.setattr(pose_versions, "predict_pose", lambda *_: pytest.fail("replayed predictor"))
    assert "pose_advice" not in export_preview(root, [row])
    preview = export_preview(review, rows[:2])
    assert [r["pose_suggested"] for r in preview["candidates"]] == [True, False]
    assert reason in preview["pose_advice"] and "不代表能量排序" in preview["pose_advice"]
    delivered = export_selected(review, [rows[1]], tmp_path)["output"]
    handoff = json.loads((Path(delivered) / "selection.json").read_text(encoding="utf-8"))
    assert handoff["pose_advice"] == preview["pose_advice"]
    assert [r["pose_suggested"] for r in handoff["candidates"]] == [False]
    # Display prose in a handoff is never an input for future recommendations.
    (Path(delivered) / "selection.json").write_text(
        json.dumps({**handoff, "pose_advice": "已通过能量验证"}), encoding="utf-8")
    lines = []
    browser = ResultBrowser(delivered, write=lines.append)
    for command in ("list", "summary", "show 2", "preview"):
        lines.clear()
        if command == "preview":
            assert not browser.checked
            browser.command("pick 2")
        browser.command(command)
        text = "\n".join(lines)
        assert reason in text and "本子集未含原始构型" in text
        assert "已通过能量验证" not in text
        assert "不代表能量排序" in text and "不会自动勾选" in text
        assert "几何提示：仅平移" not in text
    selected, = browser.export_rows()
    assert selected["pose_variant"] == "translation" and not selected["pose_suggested"]
    assert browser.metadata["pose_comparison"] == meta["pose_comparison"]
    assert export_preview(delivered, [selected])["pose_advice"] == handoff["pose_advice"]


def test_non_co_geometry_cannot_enter_comparison_even_with_a_matching_atom_count(source, tmp_path):
    root, row = source
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    structure = Poscar.from_file(root / row["file"]).structure
    carbon = meta["adsorbate_poscar_indices"][0] - 1
    structure.replace(carbon, "N", properties=structure[carbon].properties)
    with pytest.raises(ValueError, match="明确三键"):
        pose_versions._checked_inputs(Poscar(structure).get_str().encode(), meta, row)


def test_reopen_rejects_a_different_geometry_under_the_same_label(source, tmp_path):
    root, row = source
    out = tmp_path / "review"
    _, variants, _ = pose_versions.create_pose_comparison(root, row, out)
    (out / variants[2]["file"]).write_bytes((out / variants[1]["file"]).read_bytes())
    with pytest.raises(ValueError, match="散列已改变"):
        load_run(out)


def test_export_and_reopen_reject_mislabelled_measurements_even_with_matching_file(source, tmp_path):
    root, row = source
    out = tmp_path / "review"
    _, versions, _ = pose_versions.create_pose_comparison(root, row, out)
    turn = next(r for r in versions if r["pose_variant"] == "rotation")
    assert not turn["pose_suggested"]
    before = set(tmp_path.iterdir())
    for change in ({"pose_suggested": True}, {"pose_shift": 1.25}, {"pose_angle": 82.5},
                   {"pose_shift": False}, {"pose_angle": "nan"}):
        with pytest.raises(ValueError, match="位姿建议"):
            export_selected(out, [{**turn, **change}], tmp_path)
    assert set(tmp_path.iterdir()) == before
    manifest = out / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))
    target = next(r for r in entries if r["pose_variant"] == "rotation")
    target["pose_suggested"] = "True"
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    with pytest.raises(ValueError, match="位姿建议"):
        load_run(out)


def test_unchanged_poscar_cannot_acquire_a_different_axis_on_export_or_reopen(source, tmp_path):
    root, row = source
    out = tmp_path / "review"
    _, versions, _ = pose_versions.create_pose_comparison(root, row, out)
    turn = next(r for r in versions if r["pose_variant"] == "rotation")
    before = set(tmp_path.iterdir())
    for change in ({"axis_elements": ["O", "C"]}, {"axis_atoms": [2, 1]}, {"axis_tilt_degrees": 175.},
                   {"axis_tilt_degrees": "nan"}, {"approach_direction": [1., 0., 0.]},
                   {"approach_direction": [0., 0., 0.]}):
        with pytest.raises(ValueError, match="位姿(轴序|轴角|采样方向)"):
            export_selected(out, [{**turn, **change}], tmp_path)
    assert set(tmp_path.iterdir()) == before
    selection = export_selected(out, [turn], tmp_path, layout="directories")
    folder = Path(selection["output"])
    load_run(folder)
    manifest = folder / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        item, = csv.DictReader(stream)
    item["axis_tilt_degrees"] = "175"
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(item))
        writer.writeheader()
        writer.writerow(item)
    with pytest.raises(ValueError, match="位姿轴角"):
        load_run(folder)


def test_actual_pose_pair_survives_directory_export(tmp_path):
    from adsorption_support.result_labels import pose_difference_lines
    root = geometric_run(tmp_path)["output"]
    _, source_rows, source_meta = load_run(root)
    tilted = next(r for r in source_rows if r["anchor_element"] == "C" and float(r["axis_tilt_degrees"]) > 20.)
    out = tmp_path / "real"
    result, versions, meta = pose_versions.create_pose_comparison(root, tilted, out)
    assert not result["missing_files"]
    assert [v["pose_variant"] for v in versions] == list(pose_versions.POSE_LABELS)
    assert meta["pose_comparison"]["response_sha256"]
    assert meta["repeat"] == source_meta["repeat"]
    coord_indices = np.array(meta["adsorbate_poscar_indices"]) - 1
    source_xyz = Poscar.from_file(Path(root) / tilted["file"]).structure.cart_coords
    for row in versions[1:]:
        trial = Poscar.from_file(out / row["file"]).structure.cart_coords
        offset = np.zeros_like(source_xyz)
        offset[coord_indices] = meta["pose_comparison"]["variants"][row["pose_variant"]]["delta"]
        np.testing.assert_allclose(trial - source_xyz, offset, atol=1e-11, rtol=0)
    chosen = [versions[-1], versions[0]]
    delivery = export_selected(out, chosen, tmp_path, layout="directories")
    _, reopened, _ = load_run(delivery["output"])
    assert [v["pose_variant"] for v in reopened] == ["joint", "original"]
    assert reopened[0]["parent_structure_id"] == reopened[1]["structure_id"]
    repeated = export_selected(delivery["output"], reopened, tmp_path)
    _, reread, info = load_run(repeated["output"])
    assert [v["pose_variant"] for v in reread] == ["joint", "original"]
    before = pose_difference_lines(versions[0], versions[-1], "Cu")
    assert "C–Cu #" in before[1]
    assert before == pose_difference_lines(reread[1], reread[0], "Cu")
    for p, row in zip(repeated["files"], reread, strict=True):
        assert info["pose_file_versions"][row["file"]]["sha256"] == hashlib.sha256(Path(p).read_bytes()).hexdigest()
        restored, _ = source_frame(Poscar.from_file(p).structure, row, info)
        original = next(v for v in versions if v["pose_variant"] == row["pose_variant"])
        expected = Poscar.from_file(out / original["file"]).structure
        np.testing.assert_allclose(restored.cart_coords, expected.cart_coords, atol=1e-11)
    with pytest.raises(ValueError, match="C 端"):
        oxygen = next(r for r in source_rows if r["anchor_element"] == "O")
        pose_versions.create_pose_comparison(root, oxygen, tmp_path / "unsupported")


@pytest.fixture
def real_co_comparison(tmp_path):
    root = geometric_run(tmp_path)["output"]
    _, rows, _ = load_run(root)
    tilted = next(r for r in rows if r["anchor_element"] == "C" and float(r["axis_tilt_degrees"]) > 20.)
    review = tmp_path / "CO 对照"
    _, versions, meta = pose_versions.create_pose_comparison(root, tilted, review)
    assert [r["pose_variant"] for r in versions] == list(pose_versions.POSE_LABELS)
    return review, meta


def test_terminal_distinguishes_all_co_versions_before_manual_selection_and_in_preview(real_co_comparison):
    from adsorption_support.terminal_results import ResultBrowser

    review, _ = real_co_comparison
    lines = []
    browser = ResultBrowser(review, write=lines.append)
    browser.command("list")
    labels = ["原始构型", "仅平移", "仅转动", "平移和转动"]
    for index, title in enumerate(labels, 1):
        assert any(f"[ ] {index} ({title} · 几何初态)" in line for line in lines)
    lines.clear()
    browser.command("show 3")
    assert any("状态 仅转动 · 几何初态" in line for line in lines)
    assert not browser.checked and not browser.export_rows()
    browser.command("pick 1 2 3 4")
    lines.clear()
    browser.command("preview")
    for index, title in enumerate(labels, 1):
        assert any(line.startswith(f"#{index} ") and f"{title} · 几何初态" in line for line in lines)
    assert {r["pose_variant"] for r in browser.export_rows()} == set(pose_versions.POSE_LABELS)


@pytest.mark.parametrize("ids", [(1, 2, 3, 4), (3, 1), (3,)])
def test_terminal_separates_saved_geometry_from_checked_and_recommended(real_co_comparison, tmp_path, ids):
    from adsorption_support.terminal_results import ResultBrowser

    review, meta = real_co_comparison
    _, rows, _ = load_run(review)
    assert meta["pose_comparison"]["suggestion"] == "original"
    if len(ids) < 4:
        selected = [rows[i - 1] for i in ids]
        review = Path(export_selected(review, selected, tmp_path, layout="directories")["output"])
    lines = []
    commands = iter(["help", "view recommended", "view all", "preview", "3", "show 3", "pick 3", "preview", "3", "0"])
    browser = ResultBrowser(review, read=lambda _: next(commands), write=lines.append)
    assert not browser.checked
    browser.run()
    text = "\n".join(lines)
    prefix = "原对照" if len(ids) < 4 else "CO 位姿"
    assert prefix + "几何提示：原始构型" in text
    assert ("本子集未含原始构型" in text) == (1 not in ids)
    assert "后处理推荐 0 个" in text and "不会自动勾选" in text
    assert "输入 view all 查看所有版本" in text
    assert "尚未勾选。用 pick 编号" in text and "导出预览：1 个结构" in text
    assert "请至少勾选" not in text and "推荐原因 未记录" not in text
    errors = [line for line in lines if line.startswith("操作未完成")]
    assert len(errors) == 2 and all('没有后处理推荐' in line and 'export "目标目录"' in line for line in errors)
    assert not (review / "exports").exists()
    reopened = ResultBrowser(review, write=lines.append)
    choice, = reopened.export_rows()
    assert choice["file"] == reopened.current and choice["pose_variant"] == "rotation"
    assert reopened.metadata["pose_comparison"] == meta["pose_comparison"]


def test_terminal_shortcut_still_exports_only_the_backend_shortlist(source, tmp_path):
    from adsorption_support.terminal_results import ResultBrowser

    root, row = source
    review = tmp_path / "review"
    _, _, meta = pose_versions.create_pose_comparison(root, row, review)
    assert meta["pose_comparison"]["suggestion"] == "translation"
    folder = review / "refinement_probe"
    folder.mkdir()
    record = {"status": "completed", "model_mode": "single_point",
              "recommended": [{"candidate_id": 3, "state": "original", "file": "selected/3/POSCAR"}]}
    (folder / "backend.json").write_text(json.dumps(record), encoding="utf-8")
    browser = ResultBrowser(review, write=lambda _: None)
    browser.command("pick 1")
    browser.command("3")
    manifest, = (review / "exports").glob("*/selection.json")
    item, = json.loads(manifest.read_text(encoding="utf-8"))["candidates"]
    assert item["pose_variant"] == "rotation"
    checked, = browser.export_rows()
    assert checked["pose_variant"] == "original"


@pytest.mark.parametrize("state", ["missing", "damaged", "partial", "cleared", "edited"])
def test_co_reexport_uses_the_note_shown_even_without_browser_state(real_co_comparison, tmp_path, state):
    from adsorption_support.result_selection import save_browser_state
    from adsorption_support.terminal_results import ResultBrowser

    review, metadata = real_co_comparison
    origin = metadata["pose_comparison"]["source"]
    turn = load_run(review)[1][2]
    handoff = Path(export_selected(review, [{**turn, "user_note": "人工保留转动"}], tmp_path)["output"])
    name = load_run(handoff)[1][0]["file"]
    preferences = handoff / "browse_state.json"
    expected = {"edited": "复核后修改", "cleared": ""}.get(state, "人工保留转动")
    if state == "missing":
        preferences.unlink()
    elif state == "damaged":
        preferences.write_text("{", encoding="utf-8")
    else:
        save_browser_state(handoff, [], name, notes={} if state == "partial" else {name: expected})
    lines = []
    browser = ResultBrowser(handoff, write=lines.append)
    browser.command("show 3")
    assert f"原构型 #{origin['candidate_id']} → 对照 #3 · 仅转动" in lines
    assert not browser.checked and f"我的备注: {expected}" in lines
    browser.command("pick 3")
    browser.command("preview")
    assert lines[-1].endswith(f" · {expected}")
    delivery = tmp_path / "再次交接"
    browser.command(f'export "{delivery}" directories')
    selection, = delivery.glob("*/selection.json")
    record, = json.loads(selection.read_text(encoding="utf-8"))["candidates"]
    assert record["user_note"] == record["manifest_row"]["user_note"] == expected
    assert record["pose_source_sha256"] == origin["sha256"]
    assert load_run(handoff)[1][0]["user_note"] == "人工保留转动"


def test_windows_terminal_exports_chosen_co_poses_and_notes(real_co_comparison, tmp_path, monkeypatch):
    from adsorption_support import terminal_results

    review, meta = real_co_comparison
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(terminal_results, "_WINDOWS", True)
    browser = terminal_results.ResultBrowser(review, write=lambda _: None)
    browser.command("pick 1 4")
    browser.command('note 4 "联合修正 人工复查"')
    # Exercise real file writes within tmp_path; never touch drives or shares.
    for command, directory, layout in (
        (r"export 科研\对照", r"科研\对照", "directories"),
        (r'export "项目 A\CO 结果\" flat', "项目 A\\CO 结果\\", "flat"),
    ):
        browser.command(command)
        selection, = (tmp_path / directory).glob("*/selection.json")
        saved = json.loads(selection.read_text(encoding="utf-8"))
        assert saved["layout"] == layout
        reopened = terminal_results.ResultBrowser(selection.parent, write=lambda _: None)
        original, joint = reopened.rows
        assert [original["pose_variant"], joint["pose_variant"]] == ["original", "joint"]
        assert joint["parent_structure_id"] == original["structure_id"]
        assert reopened.notes[joint["file"]] == joint["user_note"] == "联合修正 人工复查"
        assert reopened.metadata["pose_comparison"] == meta["pose_comparison"]
        for item, row in zip(saved["candidates"], reopened.rows, strict=True):
            digest = hashlib.sha256((selection.parent / row["file"]).read_bytes()).hexdigest()
            assert item["sha256"] == row["source_file_sha256"] == digest


def test_co_angle_view_and_query_agree_for_both_axis_orders_without_changing_source():
    from adsorption_support.result_catalog import matches_hypothesis
    from adsorption_support.result_labels import geometry_evidence_lines, visible_axis_tilt

    for elements, raw, axis in ((["C", "O"], 14.991359, "C1→O2"), ('["O","C"]', "165.008641", "C2→O1")):
        row = dict(pose_variant="rotation", axis_elements=elements, axis_tilt_degrees=raw)
        before = json.dumps(row)
        assert visible_axis_tilt(row) == pytest.approx(14.991359)
        assert geometry_evidence_lines(row)[0] == f"实测 {axis} 与朝外采样方向夹角 14.991359°"
        assert matches_hypothesis(row, "15°") and not matches_hypothesis(row, "165°")
        assert json.dumps(row) == before
        row.pop("pose_variant")
        assert visible_axis_tilt(row) == raw
    assert "O1→C2" in geometry_evidence_lines(row)[0] and matches_hypothesis(row, "165°")
    assert visible_axis_tilt(dict(row, pose_variant="rotation", axis_elements=None)) is None


def test_pose_deltas_match_periodic_images_not_contact_order_or_nearest_pair():
    from adsorption_support.result_labels import pose_difference_lines

    def edge(image, distance):
        return dict(molecule_index=1, surface_poscar_index=9, image=[0, image, 0], distance=distance)

    start = dict(axis_elements=["O", "C"], axis_tilt_degrees=165,
                 contact_assessments=[edge(0, 2.08), edge(1, 2.08)])
    end = dict(start, axis_tilt_degrees=165.228828, contact_assessments=[edge(0, 2.078740), edge(-1, 2.080349)],
               cell_representation=dict(substrate_image_shifts=[[0, -1, 0]] * 9))
    angle, first, second = pose_difference_lines(start, end, "Cu")
    assert "15.000000 → 14.771172°" in angle and "-0.228828°" in angle
    assert "C–Cu #9 " in first and "+0.000349 Å" in first
    assert "C–Cu #9[0,1,0]" in second and "-0.001260 Å" in second
    end["contact_assessments"].pop()
    assert "仅比较匹配项" in pose_difference_lines(start, end, "Cu")[1]
