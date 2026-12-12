"""Native canvas gestures for drawing and extending aromatic rings."""

from copy import deepcopy
import math
from types import SimpleNamespace

import pytest

from adsorption_support.drawing_chemistry import inspect_drawing
from adsorption_support.molecule_editor import MoleculeEditor
from adsorption_support.tests import test_gui as base_gui
from adsorption_support.tests.test_gui_drawing_settings import wait


@pytest.fixture
def ui_root(monkeypatch):
    yield from base_gui.tk_root.__wrapped__(monkeypatch)


@pytest.fixture
def editor(ui_root, tmp_path):
    sketch = MoleculeEditor(ui_root, tmp_path, lambda _: None)
    ui_root.update()
    sketch.ring_buttons["苯"].invoke()
    wait(ui_root, lambda: not sketch.busy)
    yield sketch
    sketch.close()


def point(x, y):
    return SimpleNamespace(x=round(x), y=round(y))


def place(editor, p):
    editor.press(p)
    editor.release(p)
    wait(editor.timer_host, lambda: not editor.busy)


def outward(editor, index, offset):
    atoms = editor.drawing["atoms"]
    bond = editor.drawing["bonds"][index]
    a, b = (atoms[bond[key]] for key in ("i", "j"))
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    x, y = (a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2
    cx, cy = (sum(a[key] for a in atoms[:6]) / 6 for key in ("x", "y"))
    sign = 1 if (x - cx) * dy - (y - cy) * dx >= 0 else -1
    nx, ny = editor.screen_point(x, y)
    length = math.hypot(dx, dy)
    return point(nx - editor.canvas.canvasx(0) + sign * offset * dy / length,
                 ny - editor.canvas.canvasy(0) - sign * offset * dx / length)


@pytest.mark.parametrize("index", range(6))
def test_soft_snap_works_on_all_benzene_edges_and_keeps_anchors(editor, index):
    place(editor, point(350, 140))
    editor.drawing["anchors"] = [1]
    before = deepcopy(editor.drawing)
    p = outward(editor, index, 17)
    editor.pointer_moved(p)
    assert editor.canvas.find_withtag("fusion_edge")
    assert editor.drawing == before
    place(editor, p)
    assert len(editor.drawing["atoms"]) == 10
    assert len(editor.drawing["bonds"]) == 11
    assert editor.drawing["anchors"] == [1]
    assert inspect_drawing(editor.drawing)["formula"] == "C10H8"
    assert editor.tool.get() == "环模板"
    editor.undo()
    assert editor.drawing == before
    editor.redo()
    assert len(editor.drawing["atoms"]) == 10
    wait(editor.timer_host, lambda: "C10H8" in editor.sketch_text.get())
    assert editor.checked_revision is None


def test_ring_drag_moves_preview_before_release_and_escape_cancels(editor):
    place(editor, point(350, 130))
    before = deepcopy(editor.drawing)
    p, q = outward(editor, 0, 12), outward(editor, 3, 12)
    editor.press(p)
    assert not editor.busy
    original = editor.canvas.coords("fusion_edge")
    editor.move(q)
    assert original and editor.canvas.coords("fusion_edge") != original
    editor.key(SimpleNamespace(keysym="Escape", state=0))
    editor.release(q)
    assert not editor.busy and editor.drawing == before and len(editor.history) == 1
    assert not editor.canvas.find_withtag("fusion_edge")


def test_undo_cancels_an_unfinished_ring_drag_without_removing_the_first_ring(editor):
    place(editor, point(202, 190))
    p = outward(editor, 0, 18)
    editor.press(p)
    editor.undo()
    editor.release(p)
    assert not editor.busy and len(editor.history) == 1
    assert editor.sketch_text.get().startswith("C6H6")
    assert editor.gesture is None


def test_import_preserves_a_new_query_but_drops_the_applied_one(editor):
    editor.import_text.set("smiles:O")
    editor.import_graph(editor.import_text.get())
    editor.import_text.set("smiles:N")
    wait(editor.timer_host, lambda: not editor.busy)
    assert editor.import_text.get() == "smiles:N"
    assert editor.drawing["atoms"][0]["symbol"] == "O"
    editor.import_graph(editor.import_text.get())
    wait(editor.timer_host, lambda: not editor.busy)
    assert not editor.import_text.get()
    assert editor.drawing["atoms"][0]["symbol"] == "N"


def test_shared_edge_cannot_be_used_again_or_silently_drop_a_fragment(editor):
    place(editor, point(350, 140))
    place(editor, outward(editor, 1, 0))
    before = deepcopy(editor.drawing)
    p = outward(editor, 1, 0)
    editor.pointer_moved(p)
    assert editor.canvas.find_withtag("ring_blocked")
    place(editor, p)
    assert editor.drawing == before and len(editor.history) == 2
    editor.key(SimpleNamespace(keysym="Escape", state=0))
    assert editor.tool.get() != "环模板"
    assert not editor.canvas.find_withtag("ring_blocked")


def test_ring_snap_works_at_proposed_center_after_pan_and_zoom(editor):
    place(editor, point(340, 145))
    editor._set_view(1.35, editor.graph_point(340, 145), (175, 160))
    atom, other = editor.drawing["atoms"][:2]
    length = math.hypot(other["x"]-atom["x"], other["y"]-atom["y"])
    p = outward(editor, 0, length * editor.zoom * math.sqrt(3)/2)
    assert 0 < p.x < editor.canvas.winfo_width() and 0 < p.y < editor.canvas.winfo_height()
    editor.pointer_moved(p)
    assert editor.canvas.find_withtag("fusion_edge")
    place(editor, p)
    assert inspect_drawing(editor.drawing)["formula"] == "C10H8"
    assert length == pytest.approx(65.)
    editor.element_buttons["O"].invoke()
    assert editor.tool.get() == "画键" and editor.element.get() == "O"


def test_dragging_away_from_an_edge_never_silently_creates_a_fragment(editor):
    place(editor, point(158, 150))
    start = outward(editor, 0, 16)
    far = point(editor.canvas.winfo_width() - 20, 150)
    editor.press(start)
    editor.move(far)
    assert editor.canvas.find_withtag("ring_blocked")
    editor.release(far)
    assert not editor.busy and len(editor.history) == 1
    editor.press(start)
    editor.release(point(-1, 150))
    assert not editor.busy and len(editor.history) == 1
    # A separate click on blank canvas can still start a second fragment.
    place(editor, far)
    wait(editor.timer_host, lambda: "2 个分离片段" in editor.sketch_text.get())
    assert len(editor.drawing["atoms"]) == 12


def test_rapid_edits_do_not_restore_a_previous_formula(editor):
    place(editor, point(228, 172))
    editor._queue_summary()
    wait(editor.timer_host, lambda: editor._summary_worker is not None)
    editor.undo()
    wait(editor.timer_host, lambda: editor._summary_worker is None)
    assert editor.sketch_text.get() == "空白画布"
    assert not editor.canvas.find_withtag("ring_inner")


def test_multi_selection_keeps_a_readable_skeleton(editor):
    place(editor, point(340, 140))
    editor.select(range(6))
    assert not any(editor.canvas.type(i) == "text" and editor.canvas.itemcget(i, "text") == "C"
                   for i in editor.canvas.find_all())
    assert editor.property_fields[0].instate(["disabled"])
    editor.select({0})
    assert editor.property_fields[0].instate(["!disabled"])
