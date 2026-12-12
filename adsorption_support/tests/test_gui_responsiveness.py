"""Slow shared storage and log bursts must leave the Tk dispatcher available."""

import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from adsorption_support import gui, input_preflight, embedded_viewer
from adsorption_support import guided_setup


class Value:
    def __init__(self, value):
        self.value = value
        self.owner = threading.get_ident()

    def get(self):
        assert threading.get_ident() == self.owner, "Tk values were read by a worker"
        return self.value


@pytest.mark.parametrize("changed", [False, True])
def test_blocked_surface_stat_does_not_block_dispatch_or_apply_to_new_input(monkeypatch, changed):
    entered, release = threading.Event(), threading.Event()

    def slow_stat(*_args):
        assert threading.current_thread() is not threading.main_thread()
        entered.set()
        assert release.wait(3)
        return ("surface", 9, 123, "1,1,1", "slab")

    monkeypatch.setattr(input_preflight, "surface_request_key", slow_stat)
    app = SimpleNamespace(
        _closing=False,
        _surface_watch_worker=None,
        _surface_watch_next=0,
        _surface_preview_revision=1,
        _surface_validation={"key": None},
        events=queue.Queue(),
        values={
            name: Value(value)
            for name, value in (("poscar", "surface"), ("repeat", "1,1,1"), ("geometry_mode", "slab"))
        },
        root=Mock(),
        _poll=Mock(),
        _queue_surface_preview=Mock(),
    )
    app._queue_surface_watch = lambda: gui.AdsorptionApp._queue_surface_watch(app)
    try:
        app._queue_surface_watch()
        assert entered.wait(1)
        gui.AdsorptionApp._poll(app)
        assert not release.is_set()
        app.root.after.assert_called()
        if changed:
            app.values["poscar"].value = "new-surface"
            app._surface_preview_revision += 1
    finally:
        release.set()
        app._surface_watch_worker.join(timeout=2)
    assert not app._surface_watch_worker.is_alive()
    gui.AdsorptionApp._poll(app)
    if changed:
        app._queue_surface_preview.assert_not_called()
    else:
        app._queue_surface_preview.assert_called_once_with(show=False)


def test_log_burst_is_written_once_and_hidden_log_does_not_force_layout(monkeypatch):
    monkeypatch.setattr(gui, "time", SimpleNamespace(monotonic=lambda: 0.0))
    widget = Mock()
    widget.index.return_value = "102.0"
    widget.winfo_ismapped.return_value = False
    app = SimpleNamespace(
        _closing=False, events=queue.Queue(), root=Mock(), _poll=Mock(), log_text=widget, identity_text=Mock()
    )
    app._append_logs = lambda messages: gui.AdsorptionApp._append_logs(app, messages)
    app._show_log_tail = lambda: gui.AdsorptionApp._show_log_tail(app)
    messages = [f"日志 {index}" for index in range(100)]
    messages[50] = "分子身份：H2O"
    for message in messages:
        app.events.put(("log", message))
    gui.AdsorptionApp._poll(app)
    assert app.events.empty()
    widget.insert.assert_called_once_with("end", "".join(message + "\n" for message in messages))
    widget.see.assert_not_called()
    app.identity_text.set.assert_called_once_with("分子身份：H2O")
    app._show_log_tail()
    widget.see.assert_called_once_with("end")


def test_dispatch_yields_before_an_expensive_event_burst_is_exhausted():
    def update(_payload):
        time.sleep(0.003)

    app = SimpleNamespace(_closing=False, events=queue.Queue(), root=Mock(), _poll=Mock(), _update_identity=update)
    for _ in range(30):
        app.events.put(("identity", {}))
    gui.AdsorptionApp._poll(app)
    assert 0 < app.events.qsize() < 30
    app.root.after.assert_called_once()


def test_drag_uses_the_displayed_image_when_the_remote_preview_is_centered():
    preview = SimpleNamespace(
        _drag_op="rotate",
        _last_position=(100, 100),
        _size=lambda: (600, 400),
        _image=SimpleNamespace(width=lambda: 600, height=lambda: 400),
        canvas=SimpleNamespace(winfo_width=lambda: 1200, winfo_height=lambda: 800),
        _drag_delta=[0.0, 0.0],
        _motion_job=None,
        after=Mock(return_value="motion"),
        _flush_motion=Mock(),
    )
    embedded_viewer.EmbeddedPreview._drag(preview, SimpleNamespace(x=160, y=120))
    assert preview._drag_delta == [60.0, 20.0]


def test_repeated_input_wait_message_does_not_redraw_the_canvas():
    preview = SimpleNamespace(_message_visible=True, _status_text="正在更新", canvas=Mock(), _canvas_message=1)
    for _ in range(20):
        embedded_viewer.EmbeddedPreview._message(preview, "正在更新")
    preview.canvas.itemconfigure.assert_not_called()
    embedded_viewer.EmbeddedPreview._message(preview, "读取完成")
    preview.canvas.itemconfigure.assert_called_once()


def test_wrapping_does_not_rebuild_text_for_height_only_or_repeated_resize_events():
    label = Mock()
    label.winfo_ismapped.return_value = True
    guided_setup._wrap(label)
    changed = label.bind.call_args_list[0].args[1]
    for width in (1, 300, 300, 300, 400, 400, 100, 110):
        changed(SimpleNamespace(widget=label, width=width))
    assert label.configure.call_args_list == [
        call(wraplength=300), call(wraplength=400), call(wraplength=140)]


def test_hidden_page_defers_label_wrapping_until_it_is_shown_at_its_final_width():
    label = Mock()
    label.winfo_ismapped.return_value = False
    label.winfo_width.return_value = 350
    guided_setup._wrap(label)
    resized = label.bind.call_args_list[0].args[1]
    mapped = label.bind.call_args_list[1].args[1]
    for width in (1, 150, 200):
        resized(SimpleNamespace(width=width))
    label.configure.assert_not_called()
    label.winfo_ismapped.return_value = True
    mapped(SimpleNamespace())
    label.configure.assert_called_once_with(wraplength=350)
    mapped(SimpleNamespace())
    label.configure.assert_called_once()


def test_action_bar_reuses_its_existing_layout_for_repeated_events():
    substrate, molecule, start, cancel, back = Mock(), Mock(), Mock(), Mock(), Mock()
    app = SimpleNamespace(start_button=start, cancel_button=cancel, back_to_setup_button=back,
                          next_substrate_button=substrate, next_molecule_button=molecule,
                          site_tab="site", basic_tab="basic", enumeration_tab="generation", notebook=Mock(), running=False)
    app.notebook.select.return_value = "basic"
    for _ in range(3):
        gui.AdsorptionApp._workflow_page_changed(app)
    assert molecule.pack.call_count == molecule.pack_forget.call_count == 1
    app.notebook.select.return_value = "generation"
    gui.AdsorptionApp._workflow_page_changed(app)
    assert start.pack.call_count == 1
    app.notebook.select.return_value = "results"
    gui.AdsorptionApp._workflow_page_changed(app)
    assert back.pack.call_count == 1
    app.running = True
    gui.AdsorptionApp._workflow_page_changed(app)
    gui.AdsorptionApp._workflow_page_changed(app)
    assert cancel.pack.call_count == 1
    app.running = False
    gui.AdsorptionApp._workflow_page_changed(app)
    assert back.pack.call_count == 2


@pytest.mark.parametrize("overridden", [False, True])
def test_molecule_edits_clear_overrides_without_retriggering_unchanged_defaults(overridden):
    defaults = {"anchors": "heavy", "required_anchor_indices": "", "molecular_charge": "", "molecular_multiplicity": ""}
    values = {name: Mock() for name in (*defaults, "adsorbate")}
    for name, value in defaults.items():
        values[name].get.return_value = "override" if overridden else value
    values["adsorbate"].get.return_value = "smiles:O"
    app = SimpleNamespace(values=values, _input_sources={"adsorbate": "smiles:CO"},
                          _molecule_editor=Mock(),
                          _applying_settings=False, status=Mock(), _sync_input_selection=Mock())
    gui.AdsorptionApp._input_source_changed(app, "adsorbate")
    app._molecule_editor.supersede_save.assert_called_once_with()
    for name, value in defaults.items():
        if overridden:
            values[name].set.assert_called_once_with(value)
        else:
            values[name].set.assert_not_called()
