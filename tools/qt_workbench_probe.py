"""Exercise native Qt docks, scene editing, result Model/View, and VTK embedding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Existing result directory containing at least one candidate")
    parser.add_argument("--evidence", type=Path, help="Capture native-window images and timings, then quit")
    parser.add_argument("--direct-vtk", action="store_true", help="Probe the platform's native QVTK widget")
    args = parser.parse_args(argv)

    from PySide6 import QtCore, QtGui, QtTest, QtWidgets
    from adsorption_support.drawing_chemistry import drawing_from_source, inspect_drawing
    from adsorption_support.result_selection import load_run, safe_candidate_path
    from adsorption_support.viewer import MolecularRenderer, render_png
    from adsorption_support.viewer_scene import build_scene

    result, rows, _ = load_run(args.result)
    if not rows:
        parser.error("the result directory must contain candidates")

    class ResultTable(QtCore.QAbstractTableModel):
        fields = (("candidate_id", "构型"), ("binding_mode", "结合方式"), ("surface_side", "侧别"), ("site_type", "位点"))

        def rowCount(self, parent=QtCore.QModelIndex()):
            return 0 if parent.isValid() else len(rows)

        def columnCount(self, parent=QtCore.QModelIndex()):
            return 0 if parent.isValid() else len(self.fields)

        def headerData(self, section, orientation, role):
            if orientation == QtCore.Qt.Orientation.Horizontal and role == QtCore.Qt.ItemDataRole.DisplayRole:
                return self.fields[section][1]
            return None

        def data(self, index, role):
            if index.isValid() and role == QtCore.Qt.ItemDataRole.DisplayRole:
                return str(rows[index.row()].get(self.fields[index.column()][0], ""))
            return None

    app = QtWidgets.QApplication([])
    window = QtWidgets.QMainWindow()
    window.setWindowTitle("AdsorptionEnumerator · Qt 交互原型")
    available = app.primaryScreen().availableGeometry()
    window.resize(min(1240, available.width() - 32), min(840, available.height() - 48))
    window.setDockOptions(QtWidgets.QMainWindow.DockOption.AllowNestedDocks)
    status = window.statusBar()
    status.showMessage("当前构型从已有任务读取")
    source = QtWidgets.QDockWidget("任务对象", window)
    listing = QtWidgets.QListWidget()
    listing.addItems([args.result.name, f"{len(rows):,} 个构型"])
    source.setWidget(listing)
    window.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, source)
    side = QtWidgets.QDockWidget("分子属性", window)
    identity = QtWidgets.QLabel()
    identity.setWordWrap(True)
    identity.setMargin(8)
    side.setWidget(identity)
    window.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, side)

    pages = QtWidgets.QTabWidget()
    window.setCentralWidget(pages)
    table = QtWidgets.QTableView()
    table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    table.setModel(ResultTable(table))
    table.horizontalHeader().setStretchLastSection(True)
    pages.addTab(table, "结果列表")

    graph = drawing_from_source("smiles:CO")
    graphics = QtWidgets.QGraphicsScene()
    editor = QtWidgets.QGraphicsView(graphics)
    editor.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    pages.addTab(editor, "分子编辑")
    atoms = []
    line = QtGui.QPen(QtGui.QColor("#347189"), 2)
    for bond in graph["bonds"]:
        a, b = (graph["atoms"][bond[key]] for key in ("i", "j"))
        graphics.addLine(a["x"], a["y"], b["x"], b["y"], line)
    for atom in graph["atoms"]:
        item = graphics.addSimpleText(atom["symbol"], QtGui.QFont(app.font().family(), 18))
        item.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        item.setPos(atom["x"] - item.boundingRect().width() / 2, atom["y"] - item.boundingRect().height() / 2)
        atoms.append(item)

    def update_atom():
        for item in graphics.selectedItems():
            index = atoms.index(item)
            graph["atoms"][index]["symbol"] = "N"
            item.setText("N")
        report = inspect_drawing(graph)
        identity.setText(f"分子式  {report['formula']}\n电荷  {report['charge']}\n自由基电子  {report['radicals']}")

    shortcut = QtGui.QShortcut(QtGui.QKeySequence("N"), editor)
    shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
    shortcut.activated.connect(update_atom)
    update_atom()

    row = rows[0]
    scene = build_scene(safe_candidate_path(args.result, row["file"]), result.get("metadata"), candidate=row)
    if args.direct_vtk:
        import vtkmodules.qt
        vtkmodules.qt.PyQtImpl = "PySide6"
        from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
        canvas = QVTKRenderWindowInteractor(pages)
        renderer = MolecularRenderer(scene, canvas.GetRenderWindow())
    else:
        canvas = QtWidgets.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        renderer = None
    pages.addTab(canvas, "三维结构")
    toolbar = window.addToolBar("工作台")
    toolbar.addAction(source.toggleViewAction())
    toolbar.addAction(side.toggleViewAction())

    def render_candidate(index):
        nonlocal renderer, scene
        if not index.isValid():
            return
        row = rows[index.row()]
        scene = build_scene(safe_candidate_path(args.result, row["file"]), result.get("metadata"), candidate=row)
        if renderer is not None:
            renderer.window.RemoveRenderer(renderer.renderer)
            renderer = MolecularRenderer(scene, canvas.GetRenderWindow())
        status.showMessage(f"构型 #{row.get('candidate_id', index.row() + 1)}")

    table.selectionModel().currentRowChanged.connect(lambda current, _previous: render_candidate(current))

    def render_structure():
        if renderer is not None:
            canvas.Initialize()
            renderer.focus("whole", "isometric")
            canvas.GetRenderWindow().Render()
        else:
            with tempfile.TemporaryDirectory(prefix="adsorb-qt-vtk-") as folder:
                path = Path(folder) / "structure.png"
                render_png(scene, path, size=(640, 480))
                canvas.setPixmap(QtGui.QPixmap(str(path)))

    window.show()
    app.processEvents()
    if args.evidence is None:
        pages.currentChanged.connect(lambda index: render_structure() if index == 2 else None)
        return app.exec()

    args.evidence.mkdir(parents=True, exist_ok=True)
    capture = {}
    for name, index in (("table", 0), ("molecule", 1), ("vtk", 2)):
        start = perf_counter()
        pages.setCurrentIndex(index)
        app.processEvents()
        if name == "table":
            source.hide()
            source.show()
            table.selectRow(min(1, len(rows) - 1))
        elif name == "molecule":
            atoms[0].setSelected(True)
            editor.setFocus()
            QtTest.QTest.keyClick(editor, QtCore.Qt.Key.Key_N)
            assert atoms[0].text() == "N"
        else:
            render_structure()
        app.processEvents()
        capture[name] = round((perf_counter() - start) * 1000, 2)
        pixmap = window.grab()
        if not pixmap.save(str(args.evidence / f"qt-{name}.png")):
            raise OSError(f"could not save Qt {name}")
    screenshot = {"platform": platform.platform(), "qt": QtCore.qVersion(), "rows": len(rows),
                  "vtk_presentation": "direct" if args.direct_vtk else "offscreen",
                  "device_pixel_ratio": window.devicePixelRatio(), "action_ms": capture}
    (args.evidence / "qt.json").write_text(json.dumps(screenshot, indent=2), encoding="utf-8")
    if renderer is not None:
        canvas.Finalize()
    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
