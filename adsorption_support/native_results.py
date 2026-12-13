"""Optional Qt/VTK result picker launched from an otherwise headless TUI."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys

from PySide6 import QtCore, QtWidgets

from .result_catalog import VIEWS, screening_summary
from .result_selection import export_selected, safe_candidate_path, selection_conflict, selection_counts
from .result_labels import flags_text, label
from .terminal_results import ResultBrowser, distance_text, pose_label
from .viewer import create_window
from .viewer_scene import build_scene


DISPLAY_VERSION = 2


class CandidateTable(QtCore.QAbstractTableModel):
    headers = ("勾选", "编号", "构型组/姿态", "同组成员", "相对能 eV", "用途", "标记")

    def __init__(self, browser):
        super().__init__()
        self.browser = browser
        self.rows = []

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return len(self.headers)

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if orientation == QtCore.Qt.Orientation.Horizontal and role == QtCore.Qt.ItemDataRole.DisplayRole:
            return self.headers[section]
        return None

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row = self.rows[index.row()]
        if role == QtCore.Qt.ItemDataRole.CheckStateRole and index.column() == 0:
            return QtCore.Qt.CheckState.Checked if row["file"] in self.browser.checked else QtCore.Qt.CheckState.Unchecked
        if role == QtCore.Qt.ItemDataRole.DisplayRole:
            return ("", row.get("display_id", str(row["candidate_id"])),
                    row.get("similarity_group_label") or pose_label(row) or label(row.get("binding_mode")),
                    str(row.get("group_member_count", "—")), distance_text(row.get("relative_model_energy_eV")),
                    label(row.get("selection_tier"), "—"), flags_text(row.get("flags")))[index.column()]
        if role == QtCore.Qt.ItemDataRole.ToolTipRole:
            identity = self.browser.pose_identity(row) or row.get("display_id")
            return (f"{identity} · {label(row.get('structure_state'))}\n"
                    f"结合方式：{label(row.get('binding_mode'))}\n标记：{flags_text(row.get('flags'))}\n{row['file']}")
        return None

    def flags(self, index):
        flags = super().flags(index)
        return flags | QtCore.Qt.ItemFlag.ItemIsUserCheckable if index.column() == 0 else flags

    def setData(self, index, value, role=QtCore.Qt.ItemDataRole.EditRole):
        if index.isValid() and index.column() == 0 and role == QtCore.Qt.ItemDataRole.CheckStateRole:
            self.browser.set_checked(self.rows[index.row()], value == QtCore.Qt.CheckState.Checked.value)
            self.dataChanged.emit(index, index, [role])
            return True
        return False

    def replace(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()


class ResultPicker(QtCore.QObject):
    sceneReady = QtCore.Signal(int, object, object)
    exportReady = QtCore.Signal(object, object)

    def __init__(self, browser, first_scene):
        super().__init__()
        self.browser = browser
        self.closed = False
        self.revision = 0
        self.loaded_revision = 0
        self.future = None
        self.displayed_file = browser.current
        self.current_pose = ""
        self.scenes = OrderedDict([(browser.current, first_scene)])
        self.exporting = False
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="native-result")
        self.camera_key = first_scene.get("surface_side", "top")
        self.cameras = dict(browser.state.get("native_cameras", {}))
        self.window = create_window(first_scene, title="AdsorptionEnumerator · 三维挑选", on_close=self.close,
                                    render_profile=os.environ.get("ADSORPTION_VIEWER_PROFILE", "desktop"))
        self.window.picker = self  # Own Python callbacks throughout the Qt lifetime.
        self.window.resize(1120, 780)
        self.window.setMinimumSize(800, 600)
        self.window.controls_panel.hide()
        self.window.vtk_widget.setMinimumSize(460, 360)
        self.expanded = False
        self._make_browser()
        self._make_toolbar()
        self.load_timer = QtCore.QTimer(self)
        self.load_timer.setSingleShot(True)
        self.load_timer.timeout.connect(self.load_current)
        self.save_timer = QtCore.QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(self.save)
        self.sceneReady.connect(self.accept_scene)
        self.exportReady.connect(self.finish_export)
        self.table.selectionModel().currentRowChanged.connect(self.select_row)
        self.model.dataChanged.connect(self.selection_changed)
        self.window.vtk_widget.expandRequested.connect(self.toggle_expand)
        self.application = QtWidgets.QApplication.instance()
        self.application.installEventFilter(self)
        self.apply_filter()
        preview = browser.state.get("native_display", {})
        if preview.get("version") != DISPLAY_VERSION:
            preview = {**preview, "labels": False, "cell": True, "all_substrate": True}
        for control, key in ((self.window.labels, "labels"), (self.window.cell, "cell"),
                             (self.window.contacts, "contacts"), (self.window.perspective, "perspective")):
            control.setChecked(preview.get(key, control.isChecked()))
        self.window.substrate.setCurrentIndex(int(bool(preview.get("all_substrate", True))))
        self.window.representation.setCurrentIndex(int(bool(preview.get("space_filling"))))

    def _make_browser(self):
        self.dock = QtWidgets.QDockWidget("构型列表", self.window)
        self.dock.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.dock.setMinimumWidth(300)
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        self.view = QtWidgets.QComboBox()
        for key, caption in VIEWS.items():
            self.view.addItem(caption, key)
        self.view.setCurrentIndex(max(0, self.view.findData(self.browser.view)))
        self.view.currentIndexChanged.connect(self.apply_filter)
        layout.addWidget(self.view)
        self.round = QtWidgets.QComboBox()
        self.round.addItem("当前轮次", None)
        for index, item in enumerate(self.browser.result.get("refinement_runs", []), 1):
            self.round.addItem(f"第 {index} 轮 · {label(item.get('status'))}", item["id"])
        self.round.setCurrentIndex(max(0, self.round.findData(self.browser.refinement)))
        self.round.currentIndexChanged.connect(self.apply_filter)
        self.round.setVisible(bool(self.browser.result.get("refinement_runs")))
        layout.addWidget(self.round)
        self.search = QtWidgets.QLineEdit(self.browser.state.get("native_search", ""))
        self.search.setPlaceholderText("搜索编号、结合方式、元素或标记")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.apply_filter)
        layout.addWidget(self.search)
        clear = QtWidgets.QPushButton("清除搜索与终端筛选")
        clear.clicked.connect(self.clear_filters)
        layout.addWidget(clear)
        self.counts = QtWidgets.QLabel()
        self.counts.setWordWrap(True)
        layout.addWidget(self.counts)
        self.table = QtWidgets.QTableView()
        self.model = CandidateTable(self.browser)
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        for column, width in enumerate((42, 64, 125, 65, 85, 85, 150)):
            self.table.setColumnWidth(column, width)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        layout.addWidget(self.table, 3)
        self.detail = QtWidgets.QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(180)
        layout.addWidget(self.detail, 1)
        layout.addWidget(QtWidgets.QLabel("当前构型备注"))
        self.note = QtWidgets.QLineEdit()
        self.note.setPlaceholderText("例如：跨两个金属，优先送算")
        self.note.textChanged.connect(self.note_changed)
        layout.addWidget(self.note)
        self.dock.setWidget(panel)
        self.window.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.dock)
        self.window.resizeDocks([self.dock], [560], QtCore.Qt.Orientation.Horizontal)

    def _make_toolbar(self):
        bar = self.window.addToolBar("浏览与导出")
        bar.setMovable(False)
        for caption, callback in (("上一项 ↑", lambda: self.move(-1)), ("下一项 ↓", lambda: self.move(1)),
                                ("勾选／取消 空格", self.toggle_current), ("俯视", lambda: self.window.choose_view("top")),
                                ("侧视", lambda: self.window.choose_view("side")), ("聚焦", lambda: self.window.choose_focus("adsorbate"))):
            bar.addAction(caption, callback)
        settings = bar.addAction("显示设置")
        settings.setCheckable(True)
        settings.toggled.connect(self.window.controls_panel.setVisible)
        self.export_action = bar.addAction("导出已勾选", self.export)
        bar.addAction("展开同组", self.show_group)
        for title, control in (("原子序号", self.window.labels), ("晶胞边框", self.window.cell)):
            action = bar.addAction(title)
            action.setCheckable(True)
            action.setChecked(control.isChecked())
            action.toggled.connect(control.setChecked)
            control.toggled.connect(action.setChecked)
        self.window.statusBar().showMessage("↑/↓ 连续浏览 · 空格勾选 · 双击结构展开 · Esc 返回列表 · 关闭窗口返回终端")

    def apply_filter(self, *_):
        if not hasattr(self, "model"):
            return
        self.browser.view = self.view.currentData()
        self.browser.refinement = self.round.currentData()
        words = self.search.text().lower().split()
        rows = [row for row in self.browser.visible() if all(word in (
            str(row.get("display_id", "")) + " " + str(row.get("binding_mode", "")) + " " +
            label(row.get("binding_mode")) + " " + flags_text(row.get("flags")) + " " +
            label(row.get("structure_state")) + " " + pose_label(row) + " " +
            str(row.get("similarity_group_label", "")) + " " +
            str(row.get("surface_atoms", "")) + " " + str(row.get("flags", ""))).lower() for word in words)]
        current = self.browser.current
        self.model.replace(rows)
        self.note.setEnabled(bool(rows))
        index = next((i for i, row in enumerate(rows) if row["file"] == current), 0)
        if rows:
            self.table.setCurrentIndex(self.model.index(index, 1))
        else:
            self.revision += 1
            self.displayed_file = None
            self.current_pose = ""
            # Keep the hidden selection, but never let a blank view edit its note.
            with QtCore.QSignalBlocker(self.note):
                self.note.clear()
            self.window.statusBar().showMessage("当前没有可见构型。调整筛选后可继续编辑备注。")
            self.window.vtk_widget.stop()
            self.window.vtk_widget.image = None
            self.window.vtk_widget.update()
            self.detail.setPlainText("当前条件没有结果。可切换结构视图或清空搜索。")
        self.update_counts()

    def update_counts(self):
        visible = sum(row["file"] in self.browser.checked for row in self.model.rows)
        inherited = "；沿用终端筛选 " + str(self.browser.filters) if self.browser.filters else ""
        self.counts.setText(f"当前 {len(self.model.rows)} 个 · "
                            + selection_counts(len(self.browser.checked), visible) + inherited)
        self.export_action.setEnabled(bool(self.browser.checked) and not self.exporting)

    def clear_filters(self):
        self.browser.filters = {}
        self.search.clear()
        self.apply_filter()

    def show_group(self):
        index = self.table.currentIndex()
        if not index.isValid():
            return
        row = self.model.rows[index.row()]
        group = row.get("similarity_group_id")
        if not group:
            self.window.statusBar().showMessage("此构型尚无相似组记录；可在终端输入 reselect 复用分数重新分组。")
            return
        self.browser.filters = {"group":group}
        self.search.clear()
        self.view.setCurrentIndex(self.view.findData("endpoints" if row.get("structure_state") == "pre_relaxed" else "original"))
        self.apply_filter()

    def select_row(self, current, previous):
        if not current.isValid():
            return
        row = self.model.rows[current.row()]
        self.cache_camera()
        self.browser.current = row["file"]
        self.note.blockSignals(True)
        self.note.setText(self.browser.notes.get(row["file"], ""))
        self.note.blockSignals(False)
        lines, original = [], self.browser.write
        try:
            self.browser.write = lines.append
            self.browser.detail(row)
        finally:
            self.browser.write = original
        self.detail.setPlainText("\n".join(lines))
        self.current_pose = self.browser.pose_identity(row)
        if row["file"] == self.displayed_file and (not self.window._initialized or self.window.vtk_widget.ready):
            if self.current_pose:
                self.window.statusBar().showMessage(f"{self.current_pose} · ↑/↓ 浏览 · 空格勾选")
            self.save_timer.start(350)
            return
        self.revision += 1
        self.window.vtk_widget.stop()
        self.window.vtk_widget.image = None
        self.window.vtk_widget.update()
        self.window.counts.setText(f"正在加载 #{row.get('display_id')}…")
        self.window.statusBar().showMessage(f"正在加载 #{row.get('display_id')}…")
        self.load_timer.start(65)
        self.save_timer.start(350)

    def load_current(self):
        row = next((row for row in self.model.rows if row["file"] == self.browser.current), None)
        if row is None:
            return
        if self.future is not None:
            self.future.cancel()
        revision = self.revision
        cached = self.scenes.get(row["file"])
        if cached is not None:
            self.scenes.move_to_end(row["file"])
            self.accept_scene(revision, cached, None)
            return
        def load():
            return build_scene(safe_candidate_path(self.browser.output, row["file"]),
                               Path(self.browser.output) / "metadata.json", candidate=row, center_adsorbate=True)
        self.future = self.pool.submit(load)
        def done(future):
            if future.cancelled() or self.closed:
                return
            try:
                value, error = future.result(), None
            except Exception as failure:
                value, error = None, str(failure)
            if not self.closed:
                self.sceneReady.emit(revision, value, error)
        self.future.add_done_callback(done)

    def accept_scene(self, revision, scene, error):
        if self.closed or revision != self.revision:
            return
        if error:
            self.window.counts.setText("此构型无法预览：" + error)
            self.window.statusBar().showMessage("此构型无法预览：" + error)
            return
        self.camera_key = scene.get("surface_side", "top")
        try:
            self.window.set_scene(scene, self.cameras.get(self.camera_key))
            self.displayed_file = self.browser.current
            self.scenes[self.displayed_file] = scene
            self.scenes.move_to_end(self.displayed_file)
            while len(self.scenes) > 8:
                self.scenes.popitem(last=False)
            self.loaded_revision = revision
            note = (scene.get("cell_representation") or {}).get("note", "")
            identity = f"{self.current_pose} · {note}" if self.current_pose else f"{note} #{self.browser.current}"
            self.window.statusBar().showMessage(f"{identity} · ↑/↓ 浏览 · 空格勾选 · 左键旋转 · 滚轮缩放 · 关闭窗口返回终端")
        except (ValueError, OSError) as failure:
            self.window.counts.setText("此构型无法预览：" + str(failure))
        self.save_timer.start(350)

    def cache_camera(self):
        if self.window.vtk_widget.ready:
            self.cameras[self.camera_key] = self.window.camera_state()

    def save(self):
        if self.closed:
            return
        self.cache_camera()
        window = self.window
        self.browser.state.update(native_cameras=self.cameras, native_search=self.search.text(),
            native_display={"version": DISPLAY_VERSION, "labels": window.labels.isChecked(), "contacts": window.contacts.isChecked(),
                            "cell": window.cell.isChecked(), "perspective": window.perspective.isChecked(),
                            "all_substrate": bool(window.substrate.currentIndex()),
                            "space_filling": bool(window.representation.currentIndex())})
        try:
            self.browser.save()
        except (OSError, ValueError) as error:
            self.window.statusBar().showMessage("保存浏览状态失败：" + str(error))
            raise

    def selection_changed(self, *_):
        self.update_counts()
        self.save_timer.start(200)

    def note_changed(self, value):
        if self.browser.current and self.table.currentIndex().isValid():
            self.browser.notes[self.browser.current] = value
            self.save_timer.start(350)

    def move(self, amount):
        if self.model.rows:
            index = min(len(self.model.rows) - 1, max(0, self.table.currentIndex().row() + amount))
            self.table.setCurrentIndex(self.model.index(index, 1))
            self.table.scrollTo(self.model.index(index, 1))

    def toggle_current(self):
        index = self.table.currentIndex()
        if index.isValid():
            cell = self.model.index(index.row(), 0)
            checked = self.model.rows[index.row()]["file"] in self.browser.checked
            value = QtCore.Qt.CheckState.Unchecked if checked else QtCore.Qt.CheckState.Checked
            self.model.setData(cell, value.value, QtCore.Qt.ItemDataRole.CheckStateRole)

    def toggle_expand(self):
        self.expanded = not self.expanded
        self.dock.setVisible(not self.expanded)

    def eventFilter(self, watched, event):
        if event.type() != QtCore.QEvent.Type.KeyPress or not isinstance(watched, QtWidgets.QWidget):
            return False
        if watched.window() is not self.window or isinstance(watched, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit, QtWidgets.QComboBox)):
            return False
        key = event.key()
        if key in (QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_Down):
            self.move(-1 if key == QtCore.Qt.Key.Key_Up else 1)
        elif key == QtCore.Qt.Key.Key_Space:
            self.toggle_current()
        elif key == QtCore.Qt.Key.Key_Escape and self.expanded:
            self.toggle_expand()
        else:
            return False
        return True

    def export(self):
        try:
            rows = self.browser.export_rows()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self.window, "勾选记录需要复核", str(error))
            return
        if not rows:
            return
        if conflict := selection_conflict(rows):
            QtWidgets.QMessageBox.warning(self.window, "导出用途冲突", conflict)
            return
        use = "训练单点" if rows[0]["research_goal"] == "training_data" else "结构优化"
        count = len({row["selection_refinement_id"] for row in rows})
        destination = QtWidgets.QFileDialog.getExistingDirectory(
            self.window, f"导出 {len(rows)} 个结构 · {use} · {count} 组来源", self.browser.output)
        if not destination:
            return
        self.save()
        self.exporting = True
        self.export_action.setEnabled(False)
        future = self.pool.submit(export_selected, self.browser.output, rows, destination, layout="directories")
        def done(result):
            try:
                value, error = result.result(), None
            except Exception as failure:
                value, error = None, str(failure)
            if not self.closed:
                self.exportReady.emit(value, error)
        future.add_done_callback(done)

    def finish_export(self, value, error):
        self.exporting = False
        self.update_counts()
        if error:
            QtWidgets.QMessageBox.warning(self.window, "导出失败", error)
        else:
            self.window.statusBar().showMessage(f"已导出 {value['count']} 个：{value['output']}")

    def close(self, window):
        if self.exporting:
            raise ValueError("正在导出勾选结构，请等待导出完成后关闭。")
        self.save()
        self.closed = True
        self.load_timer.stop()
        self.save_timer.stop()
        self.application.removeEventFilter(self)
        self.pool.shutdown(wait=False, cancel_futures=True)


def create_results_window(output):
    browser = ResultBrowser(output, write=lambda _: None)
    available = browser.visible() or browser.rows
    row = next((item for item in available if item["file"] == browser.current), available[0] if available else None)
    if row is None:
        raise ValueError("没有可供三维浏览的构型。")
    scene = build_scene(safe_candidate_path(browser.output, row["file"]),
                        Path(browser.output) / "metadata.json", candidate=row, center_adsorbate=True)
    browser.current = row["file"]
    picker = ResultPicker(browser, scene)
    picker.window.setToolTip("\n".join(screening_summary(browser.result, browser.rows)))
    return picker.window


def main(argv=None):
    from .text_protocol import configure_utf8_stdio
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="集群原生三维构型勾选；关闭窗口返回终端")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setApplicationName("AdsorptionEnumerator")
    window = create_results_window(args.output)
    window.show()
    app.processEvents()
    window.initialize()
    try:
        return app.exec()
    finally:
        window.drawing.window.Finalize()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, ImportError) as error:
        print(f"三维挑选未启动：{error}", file=sys.stderr)
        raise SystemExit(2)
