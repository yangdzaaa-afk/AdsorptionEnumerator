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
    panel.basic()
    assert not panel.enabled and not panel.view.requested
    assert all(w.winfo_manager() == "pack" for w in editor._basic_tool_rows)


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
