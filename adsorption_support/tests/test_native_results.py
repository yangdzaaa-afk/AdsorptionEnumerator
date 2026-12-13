"""Native Qt/VTK picking, camera continuity, exact exports and reopen."""

import csv
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtGui, QtTest, QtWidgets  # noqa: E402
import numpy as np  # noqa: E402
from pymatgen.core import Lattice, Structure  # noqa: E402
from pymatgen.io.vasp.inputs import Poscar  # noqa: E402
import pytest  # noqa: E402

from adsorption_support.native_results import create_results_window  # noqa: E402
from adsorption_support.result_selection import load_browser_state, load_run  # noqa: E402


@pytest.fixture(scope="module")
def application():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def make_native_run(root):
    root.mkdir()
    rows = []
    for index, z in enumerate((7., 7.2, 1.), 1):
        file = f"candidate_{index}.vasp"
        structure = Structure(Lattice.orthorhombic(6, 6, 20), ["Cu", "Cu", "O"],
                              [[0, 0, 3], [0, 0, 5], [0, 0, z]], coords_are_cartesian=True)
        Poscar(structure).write_file(root / file)
        rows.append({"candidate_id": index, "file": file, "binding_mode": "single",
                     "surface_side": "bottom" if index == 3 else "top", "flags": "[]",
                     "min_surface_distance": 2., "anchor_poscar_indices": "[3]",
                     "expected_contacts": json.dumps([{"molecule_poscar_index": 3,
                         "surface_poscar_index": 1 if index == 3 else 2, "image": [0, 0, 0], "distance": 2.}])})
    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "metadata.json").write_text(json.dumps({"stats": {"accepted": 3, "status": "completed"},
        "adsorbate_poscar_indices": [3], "substrate_poscar_indices": [1, 2], "adsorbate_bonds": []}), encoding="utf-8")
    return root


def wait(application, condition, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        application.processEvents()
        if condition():
            return
        time.sleep(.01)
    raise AssertionError("native picker did not finish the requested update")


def test_qt_checkbox_keeps_the_round_after_switching_views(application, tmp_path):
    from adsorption_support.native_results import CandidateTable
    from adsorption_support.terminal_results import ResultBrowser
    from adsorption_support.tests.test_result_selection import make_run
    from adsorption_support.tests.test_selection_provenance import add_scoring_round

    root, _ = make_run(tmp_path)
    add_scoring_round(root, "refinement_a", "structure_search")
    add_scoring_round(root, "refinement_b", "training_data")
    browser = ResultBrowser(root)
    browser.refinement = "refinement_a"
    model = CandidateTable(browser)
    model.replace(browser.visible())
    assert model.setData(model.index(0, 0), QtCore.Qt.CheckState.Checked.value, QtCore.Qt.ItemDataRole.CheckStateRole)
    browser.refinement = "refinement_b"
    model.replace(browser.visible())
    browser.save()
    row, = ResultBrowser(root).export_rows()
    assert row["selection_refinement_id"] == "refinement_a"
    assert row["vasp_task"] == "geometry_optimization"


@pytest.mark.parametrize("profile", ["desktop", "remote"])
def test_native_picker_camera_keys_editing_export_and_reopen(application, tmp_path, monkeypatch, profile):
    monkeypatch.setenv("ADSORPTION_VIEWER_PROFILE", profile)
    root = make_native_run(tmp_path / "中文 任务")
    window = create_results_window(root)
    window.show()
    window.initialize()
    picker = window.picker
    try:
        wait(application, lambda: window.vtk_widget.image is not None and picker.loaded_revision == picker.revision)
        image = window.vtk_widget.image.convertToFormat(QtGui.QImage.Format.Format_RGB888)
        pixels = np.frombuffer(image.bits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
        pixels = pixels[:, :image.width() * 3].reshape(-1, 3).astype(int)
        assert np.count_nonzero(pixels.max(axis=1) - pixels.min(axis=1) > 40) > 100, "3D atoms were not rendered"
        assert len(picker.model.rows) == 3
        assert window.substrate.currentIndex() == 1
        assert window.cell.isChecked() and not window.labels.isChecked()
        assert not window.drawing.label_indices
        assert picker.loaded_revision == 0  # Initial scene is rendered once.
        assert window.drawing.profile == profile
        camera = window.drawing.renderer.GetActiveCamera()
        camera.Azimuth(27)
        camera.SetParallelScale(4.321)
        state = window.camera_state()
        render_window = window.drawing.window
        picker.move(1)
        wait(application, lambda: window.vtk_widget.ready and picker.browser.current == "candidate_2.vasp")
        np.testing.assert_allclose(window.camera_state()["position"], state["position"])
        assert window.camera_state()["parallel_scale"] == pytest.approx(4.321)
        assert window.drawing.window is render_window
        assert render_window.GetRenderers().GetNumberOfItems() == 1
        QtTest.QTest.keyClick(window.vtk_widget, QtCore.Qt.Key.Key_Space)
        assert picker.browser.checked == {"candidate_2.vasp"}
        picker.note.setText("保留")
        QtTest.QTest.keyClick(picker.note, QtCore.Qt.Key.Key_Space)
        assert picker.note.text() == "保留 " and picker.browser.checked == {"candidate_2.vasp"}
        picker.move(1)
        wait(application, lambda: window.vtk_widget.ready and window.scene["surface_side"] == "bottom")
        from adsorption_support import native_results
        with monkeypatch.context() as cached:
            def unexpected(*args, **kwargs):
                raise AssertionError("previously viewed structures must use the scene cache")
            cached.setattr(native_results, "build_scene", unexpected)
            picker.move(-1)
            wait(application, lambda: window.vtk_widget.ready and window.scene["surface_side"] == "top")
        assert window.drawing.profile == profile
        if profile == "remote":
            assert not window.drawing.renderer.GetUseSSAO()
            assert window.drawing.window.GetMultiSamples() == 0
            assert max(window.drawing.window.GetSize()) <= 720
        assert window.camera_state()["parallel_scale"] == pytest.approx(4.321)
        picker.accept_scene(picker.revision - 1, {"invalid": "old request"}, None)
        assert window.scene["symbols"] == ["Cu", "Cu", "O"]
        picker.toggle_expand()
        assert picker.expanded and picker.dock.isHidden()
        QtTest.QTest.keyClick(window.vtk_widget, QtCore.Qt.Key.Key_Escape)
        assert not picker.expanded
        picker.search.setText("no such candidate")
        assert not picker.model.rows and picker.browser.checked == {"candidate_2.vasp"}
        assert "勾选可见 0 · 隐藏 1 · 拟导出 1" in picker.counts.text()
        picker.search.clear()
        assert "勾选可见 1 · 隐藏 0 · 拟导出 1" in picker.counts.text()
        wait(application, lambda: window.vtk_widget.ready)
        destination = tmp_path / "exports"
        destination.mkdir()
        monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *a: str(destination))
        picker.export()
        # The file exists before the worker's queued completion signal clears
        # exporting. Closing earlier correctly opens the in-progress dialog.
        wait(application, lambda: not picker.exporting and any(destination.glob("*/selection.json")))
        selected = next(destination.glob("*/selection.json"))
        copied, copied_rows, _ = load_run(selected.parent)
        assert len(copied_rows) == 1 and copied["default_view"] == "all"
        original = Structure.from_file(root / "candidate_2.vasp")
        centered = Structure.from_file(copied["files"][0])
        np.testing.assert_allclose(centered.distance_matrix, original.distance_matrix, atol=1e-10)
        np.testing.assert_allclose(centered.frac_coords[2, :2], [.5, .5], atol=1e-10)
        picker.save()
        saved = load_browser_state(root)
        assert saved["checked_files"] == ["candidate_2.vasp"]
        assert saved["notes"]["candidate_2.vasp"] == "保留 "
    finally:
        window.close()
        window.drawing.window.Finalize()
    reopened = create_results_window(root)
    try:
        assert reopened.picker.browser.checked == {"candidate_2.vasp"}
        assert reopened.picker.browser.current == "candidate_2.vasp"
    finally:
        reopened.close()
        reopened.drawing.window.Finalize()


def test_display_defaults_migrate_once_and_controls_scroll_without_squeezing(application, tmp_path):
    from adsorption_support.result_selection import save_browser_state
    root = make_native_run(tmp_path / "display defaults")
    save_browser_state(root, [], "candidate_1.vasp",
                       native_display={"labels": True, "cell": False, "all_substrate": False})
    window = create_results_window(root)
    try:
        window.resize(1140, 600)
        window.controls_panel.show()
        window.show()
        application.processEvents()
        assert window.substrate.currentIndex() == 1
        assert window.cell.isChecked() and not window.labels.isChecked()
        assert isinstance(window.controls_panel, QtWidgets.QScrollArea)
        assert window.controls_panel.verticalScrollBar().maximum() > 0
        for button in window.controls_panel.findChildren(QtWidgets.QPushButton):
            assert button.height() >= 32
        window.labels.setChecked(True)
        window.cell.setChecked(False)
        window.substrate.setCurrentIndex(0)
        window.picker.save()
    finally:
        window.close()
        window.drawing.window.Finalize()
    reopened = create_results_window(root)
    try:
        assert reopened.substrate.currentIndex() == 0
        assert not reopened.cell.isChecked() and reopened.labels.isChecked()
    finally:
        reopened.close()
        reopened.drawing.window.Finalize()


def test_co_picker_identifies_the_source_and_the_checked_pose_without_ui_state(application, tmp_path):
    from adsorption_support.result_labels import pose_advice
    from adsorption_support.result_selection import export_selected
    from adsorption_support.tests.test_pose_versions import real_co_comparison

    review, metadata = real_co_comparison.__wrapped__(tmp_path)
    rows = load_run(review)[1]
    rows[2]["user_note"] = "挑选仅转动版本"
    handoff = export_selected(review, rows, tmp_path, layout="directories")["output"]
    os.unlink(os.path.join(handoff, "browse_state.json"))
    window = create_results_window(handoff)
    try:
        picker = window.picker
        labels = [picker.model.data(picker.model.index(i, 2)) for i in range(4)]
        assert labels == ["原始构型", "仅平移", "仅转动", "平移和转动"]
        picker.search.setText("仅转动")
        assert len(picker.model.rows) == 1 and not picker.browser.checked
        source = metadata["pose_comparison"]["source"]["candidate_id"]
        assert f"原构型 #{source} → 对照 #3 · 仅转动" in picker.detail.toPlainText()
        assert pose_advice(metadata["pose_comparison"]) in picker.detail.toPlainText()
        assert "不代表能量排序" in picker.detail.toPlainText()
        picker.toggle_current()
        choice, = picker.browser.export_rows()
        assert choice["pose_variant"] == "rotation"
        assert choice["user_note"] == picker.note.text() == "挑选仅转动版本"
        picker.search.setText("无匹配项")
        assert not picker.model.rows and not picker.note.isEnabled() and not picker.note.text()
        assert "没有可见构型" in window.statusBar().currentMessage()
        picker.note_changed("不应写到隐藏项")
        assert picker.browser.export_rows()[0]["user_note"] == "挑选仅转动版本"
        picker.search.clear()
        assert picker.note.isEnabled() and picker.note.text() == "挑选仅转动版本"
    finally:
        window.close()
        window.drawing.window.Finalize()
    reopened = create_results_window(handoff)
    try:
        picker = reopened.picker
        assert not picker.search.text() and len(picker.model.rows) == 4
        selected, = picker.browser.export_rows()
        assert selected["file"] == picker.browser.current == choice["file"]
        assert selected["user_note"] == picker.note.text() == "挑选仅转动版本"
    finally:
        reopened.close()
        reopened.drawing.window.Finalize()


def test_table_uses_chinese_status_flags_modes_and_search(application, tmp_path):
    root = make_native_run(tmp_path / "Chinese table")
    window = create_results_window(root)
    try:
        picker = window.picker
        row = picker.model.rows[0]
        row["flags"] = '["additional_close_contact", "rigid_repair"]'
        assert picker.model.data(picker.model.index(0, 2)) == "单齿"
        assert picker.model.data(picker.model.index(0, 6)) == "额外近距离接触、已作刚体几何修复"
        tip = picker.model.data(picker.model.index(0, 6), QtCore.Qt.ItemDataRole.ToolTipRole)
        assert "几何初态" in tip and "original" not in tip
        picker.search.setText("刚体几何修复")
        assert len(picker.model.rows) == 1
    finally:
        window.close()


def test_native_group_view_expands_members_and_keeps_recommendation_explanation(application, tmp_path):
    root=make_native_run(tmp_path/'grouped task')
    directory=root/'refinement_grouped'
    directory.mkdir()
    groups=[]
    for cid, members in ((1,[1,2]),(3,[3])):
        groups.append({'id':f'G{cid}','label':f'竖直 · G{cid}','member_count':len(members),
                       'representative_candidate_id':cid,'members':[{'candidate_id':i,'energy_eV':float(i),
                           'soap_distance':0 if i==cid else .01,'height_difference_angstrom':0,
                           'angle_difference_degrees':0} for i in members]})
    record={'status':'completed','model_mode':'single_point','models':[{'name':'test'}],
            'relative_energy_reference_eV':1.,'counts':{'similarity_groups':2},
            'final_selection':{'groups':groups},
            'candidates':[{'candidate_id':i,'status':'evaluated','energy_eV':float(i)} for i in (1,2,3)],
            'recommended':[{'candidate_id':i,'state':'original_scored','file':f'../candidate_{i}.vasp',
                'selection_reason':'group_low_energy_diversity','selection_tier':'primary',
                'similarity_group_id':f'G{i}','selection_explanation':'本组最低能量代表。'} for i in (1,3)]}
    (directory/'backend.json').write_text(json.dumps(record), encoding="utf-8")
    window=create_results_window(root)
    window.show()
    window.initialize()
    try:
        wait(application,lambda:window.vtk_widget.ready)
        picker=window.picker
        assert len(picker.model.rows)==2
        assert picker.model.data(picker.model.index(0,2))=='竖直 · G1'
        assert picker.model.data(picker.model.index(0,3))=='2'
        assert picker.model.data(picker.model.index(0,5))=='主要推荐'
        assert '本组最低能量代表' in picker.detail.toPlainText()
        picker.show_group()
        assert {int(row['candidate_id']) for row in picker.model.rows}=={1,2}
        assert picker.view.currentData()=='original'
        picker.clear_filters()
        picker.view.setCurrentIndex(picker.view.findData('groups'))
        assert {int(row['candidate_id']) for row in picker.model.rows}=={1,3}
    finally:
        window.close()
        window.drawing.window.Finalize()
        window.drawing.window.Finalize()
