"""Workstation state and stale-result protection for the inline drawing component."""
from copy import deepcopy
from pathlib import Path
import time

import pytest

from adsorption_support import gui, ketcher_host, ketcher_runtime
from adsorption_support.drawing_chemistry import drawing_from_source
from adsorption_support.ketcher_chemistry import from_ketcher, initial_payload
from adsorption_support.tests import test_gui as base_gui


@pytest.fixture
def tk_root(monkeypatch):
    yield from base_gui.tk_root.__wrapped__(monkeypatch)


class InlineProbe:
    def __init__(self, host, library, url):
        self.host, self.url = host, url
        self.requested = self.closed = False
        self.commands = []

    def show(self, visible=True):
        self.requested = visible

    def evaluate(self, command):
        self.commands.append(command)

    def focus(self):
        pass

    def close(self):
        self.closed = True


def wait(root, predicate):
    end = time.monotonic() + 8
    while not predicate() and time.monotonic() < end:
        root.update()
        time.sleep(.01)
    assert predicate()


@pytest.fixture
def app(tk_root, tmp_path, monkeypatch):
    settings = dict(gui.DEFAULTS, adsorbate="", poscar=str(tmp_path / "POSCAR"))
    monkeypatch.setattr(ketcher_runtime, "ensure_runtime", lambda: tmp_path)
    monkeypatch.setattr(ketcher_host, "prepare_webview", lambda *_: tmp_path / "probe")
    monkeypatch.setattr(ketcher_host, "InlineWebView", InlineProbe)
    value = gui.create_app(tk_root, lambda **_: {}, settings)
    editor = value._molecule_editor
    wait(tk_root, lambda: not editor.busy)
    editor.restore(drawing_from_source("c1ccccc1"))
    value.notebook.select(value.basic_tab)
    value.show_drawing()
    editor.open_ketcher()
    wait(tk_root, lambda: editor._ketcher.view is not None)
    yield value
    editor.close()


def packet(smiles, kind="review"):
    initial = initial_payload(drawing_from_source("smiles:" + smiles))
    drawing, info = from_ketcher(initial["molblock"])
    return dict(type=kind, drawing=drawing, info=info)


def test_embedded_canvas_uses_existing_host_and_hides_with_workspace(app, tk_root):
    editor = app._molecule_editor
    panel = editor._ketcher
    assert panel.view.host is editor.canvas
    assert panel.enabled and panel.view.requested
    # Tk windows created by the component are exactly zero.
    assert editor.hosted
    app.show_molecule_view()
    assert not panel.view.requested
    app.show_drawing()
    assert panel.view.requested
    panel.session.events.put({"type": "dirty"})
    wait(tk_root, lambda: panel.dirty)
    assert editor.has_draft and editor.checked_revision is None
    editor.check()
    assert "aeReview" in panel.view.commands[-1]
    panel.session.events.put(packet("c1ccc2ccccc2c1"))
    wait(tk_root, lambda: editor.checked_revision == editor.revision)
    assert len(editor.drawing["atoms"]) == 10 and not panel.dirty
    assert "C10H8" in panel.summary.get()
    before = deepcopy(editor.drawing)
    checked = editor.checked_revision
    panel.language.set("English")
    panel.change_language()
    assert "aeSetLanguage" in panel.view.commands[-1]
    assert editor.drawing == before and editor.checked_revision == checked
    panel.session.events.put({"type": "language", "language": "zh-CN"})
    wait(tk_root, lambda: panel.language.get() == "简体中文")
    editor.undo()
    assert "aeHistory(false)" in panel.view.commands[-1]
    editor.redo()
    assert "aeHistory(true)" in panel.view.commands[-1]
    summary = panel.summary.get()
    editor.open_ketcher()
    assert panel.enabled and panel.view.requested and panel.summary.get() == summary


@pytest.mark.parametrize("size", ["1500x940", "1080x760", "820x690"])
def test_only_embedded_editor_with_one_right_sidebar_survives_panel_restore(app, tk_root, size):
    from tkinter import Canvas

    tk_root.geometry(size)
    tk_root.update()
    panes = app.workspaces[str(app.basic_tab)]
    editor = app._molecule_editor
    assert not isinstance(editor.canvas, Canvas)
    assert not editor.canvas.bind("<ButtonPress-1>")
    assert not hasattr(editor, "show_basic_drawing")
    assert str(panes.left) not in panes.panes()
    assert str(app.molecule_input_card).startswith(str(panes.right))
    assert str(editor._ketcher.sidebar).startswith(str(panes.right))
    assert editor.canvas.winfo_width() > panes.right.winfo_width()
    panes.toggle()
    assert str(panes.right) not in panes.panes()
    app._focus_molecule_input()
    assert str(panes.right) in panes.panes()
    app._desktop_session = app._desktop_snapshot()
    app._restore_desktop_session()
    panes.toggle(panes.left)
    assert str(panes.left) not in panes.panes()
    assert editor._ketcher.enabled


def test_late_web_result_does_not_replace_new_input_or_clear_undo_history(app, tk_root):
    editor = app._molecule_editor
    before = deepcopy(editor.drawing)
    editor.supersede_save()
    data = packet("[OH-]")
    editor._ketcher.session.events.put(data)
    wait(tk_root, lambda: editor._ketcher.pending is not None)
    assert editor.drawing == before
    editor.open_ketcher()
    assert editor._ketcher.pending is None
    assert editor.drawing == data["drawing"] and editor.history[-1] == before
    assert app.values["adsorbate"].get() == ""


def test_close_waits_for_the_current_web_draft_acknowledgement(app, tk_root):
    panel = app._molecule_editor._ketcher
    callbacks = []
    assert not panel.prepare_close(lambda: callbacks.append("saved"))
    assert not callbacks and "aeFlush" in panel.view.commands[-1]
    panel.session.events.put({"type": "flushed"})
    wait(tk_root, lambda: callbacks)
    assert panel.prepare_close(lambda: None)
    assert not panel.closed


def test_load_error_stays_inline_and_retry_does_not_restore_a_basic_canvas(tk_root, tmp_path, monkeypatch):
    def fail(*_args):
        raise RuntimeError("宿主暂不可用")

    monkeypatch.setattr(ketcher_host, "prepare_webview", fail)
    monkeypatch.setattr(ketcher_host, "InlineWebView", InlineProbe)
    monkeypatch.setattr(ketcher_runtime, "ensure_runtime", lambda: tmp_path)
    value = gui.create_app(tk_root, lambda **_: {}, dict(gui.DEFAULTS, adsorbate=""))
    editor = value._molecule_editor
    editor.open_ketcher()
    wait(tk_root, lambda: not editor._ketcher.starting)
    assert editor._ketcher.view is None
    assert "宿主暂不可用" in editor.status.get()
    assert editor.loading_label.place_info()
    assert editor.ketcher_button.cget("text") == "重试载入绘图"
    monkeypatch.setattr(ketcher_host, "prepare_webview", lambda *_: tmp_path / "probe")
    editor.ketcher_button.invoke()
    wait(tk_root, lambda: editor._ketcher.view is not None)
    assert not editor.loading_label.place_info()
    assert editor.drawing == {"atoms": [], "bonds": [], "anchors": []}
    editor.close()


def test_reviewed_molecule_builds_actual_3d_and_unreviewed_edit_cancels_use(app, tk_root, tmp_path):
    editor = app._molecule_editor
    editor.directory = tmp_path
    editor._ketcher.session.events.put(packet("[OH-]"))
    wait(tk_root, lambda: editor.checked_revision == editor.revision)
    editor.accept()
    wait(tk_root, lambda: not editor.busy)
    path = Path(app.values["adsorbate"].get())
    assert path.is_file() and app.values["molecular_charge"].get() == "-1"
    assert editor._ketcher.epoch == editor._input_epoch
    editor._ketcher.session.events.put({"type": "dirty"})
    wait(tk_root, lambda: editor._ketcher.dirty)
    editor.accept()
    assert not editor.busy and app.values["adsorbate"].get() == str(path)
    assert "aeReview" in editor._ketcher.view.commands[-1]


def test_automatic_2d_sync_builds_3d_without_switching_away_from_drawing(app, tk_root):
    editor = app._molecule_editor
    panel = editor._ketcher
    panel.session.events.put(dict(packet("c1ccc2ccccc2c1"), automatic=True,
                                  revision=2, source_epoch=editor._input_epoch))
    wait(tk_root, lambda: not editor.busy and app.values["adsorbate"].get().endswith(".mol"))
    from rdkit import Chem
    graph = Chem.MolFromMolFile(app.values["adsorbate"].get(), removeHs=False)
    assert graph.GetNumAtoms() == 18 and graph.GetConformer().Is3D()
    assert not app.molecule_view_visible and panel.view.requested
    assert panel.epoch == editor._input_epoch
    # An out-of-order snapshot cannot replace a later edit or its 3D source.
    original = app.values["adsorbate"].get()
    panel.session.events.put({"type": "dirty", "revision": 4, "source_epoch": editor._input_epoch})
    panel.session.events.put(dict(packet("[OH-]"), automatic=True,
                                  revision=3, source_epoch=editor._input_epoch))
    wait(tk_root, lambda: panel.dirty)
    assert app.values["adsorbate"].get() == original
    assert app.molecule_preview.message == "二维已修改，正在同步三维结构…"
    assert not app._can_start_generation()
    app.preview_molecule_input()
    assert panel.want_3d and "aeReview" in panel.view.commands[-1]
    panel.session.events.put(dict(packet("[OH-]"), automatic=True,
                                  revision=4, source_epoch=editor._input_epoch))
    wait(tk_root, lambda: not editor.busy and app.values["molecular_charge"].get() == "-1")
    assert app.molecule_view_visible and not panel.want_3d


def test_input_to_2d_keeps_independent_draft_and_3d_anchor_round_trip(app, tk_root):
    editor = app._molecule_editor
    panel = editor._ketcher
    panel.dirty = True
    old = deepcopy(editor.drawing)
    editor.supersede_save()
    current = drawing_from_source("O=C=O")
    panel.sync_source(current)
    assert editor.drawing == old and panel.source_payload == current
    editor.ketcher_button.invoke()
    assert editor.drawing == current and not panel.dirty
    assert "aeSetMolecule" in panel.view.commands[-1]
    assert panel.session.source_epoch == editor._input_epoch
    # The same atom maps carry allowed and required anchors back from 3D.
    panel.sync_anchors([1], [1])
    panel.show_current()
    payload = initial_payload(editor.drawing)
    drawing, info = from_ketcher(payload["molblock"], previous=panel.session.initial["previous"])
    assert drawing["anchors"] == [0] and drawing["required_anchors"] == [0]
    panel.accept(dict(type="review", drawing=drawing, info=info))
    editor.accept()
    wait(tk_root, lambda: not editor.busy)
    assert app.values["anchors"].get() == "1"
    assert app.values["required_anchor_indices"].get() == "1"
