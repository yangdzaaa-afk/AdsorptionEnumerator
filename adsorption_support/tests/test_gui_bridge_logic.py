"""Public GUI/backend boundaries, without creating a native Tk interpreter."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from adsorption_support import gui, queue_panel


def test_queue_normalizes_editor_settings_before_calling_real_generator(monkeypatch, tmp_path):
    surface = tmp_path / "中文 表面"
    surface.write_text("read by generator", encoding="utf-8")
    values = dict(gui.DEFAULTS, poscar=str(surface), output=str(tmp_path / "outputs"))
    values.update({key: gui._display(value) for key, value in values.items()
                   if key not in {"site_types", "binding_kinds"} and not isinstance(value, bool)})
    received = []

    def strict_generate(poscar, adsorbate, output, seed, repeat, site_types,
                        offline, optimize, make_plot, options, log, progress, cancel_event):
        received.append((poscar, adsorbate, repeat, options, log, progress, cancel_event))
        return {"output": output}

    def open_panel(_parent, settings, callback, **_kwargs):
        return callback(**settings, log=None, progress=None, cancel_event=None)

    monkeypatch.setattr(queue_panel, "open_queue", open_panel)
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *args, **kwargs: pytest.fail(str(args)))
    app = SimpleNamespace(_closing=False, _destroyed=False, root=None,
                          _settings_snapshot=lambda: values,
                          generate_callback=strict_generate, _queue_panels=[])
    result = gui.AdsorptionApp.open_queue(app)
    assert result["output"] == str(tmp_path / "outputs")
    assert received[0][:3] == (str(surface), "CO2", (1, 1, 1))
    assert received[0][3]["pipeline"] == "periodic_contact_v3"
    assert app._queue_panels == [result]


def test_drop_uses_tcl_list_parsing_so_spaces_and_braces_are_preserved(tmp_path):
    app = SimpleNamespace(root=SimpleNamespace(tk=Mock()),
                          values={"poscar": Mock(), "adsorbate": Mock()},
                          _can_accept_drop=lambda: True, notebook=Mock(), basic_tab="basic", status=Mock())
    path = tmp_path / "中文 目录" / "{原始} 表面"
    path.parent.mkdir()
    path.write_text("POSCAR content checked by background preflight", encoding="utf-8")
    app.root.tk.splitlist.return_value = (str(path),)
    event = SimpleNamespace(data="Tcl list encoded by the native drop provider")
    assert gui.AdsorptionApp._drop_files(app, event) == "copy"
    app.root.tk.splitlist.assert_called_once_with(event.data)
    app.values["poscar"].set.assert_called_once_with(str(path))


def test_late_input_error_cannot_replace_newer_input_preview():
    import queue

    events = queue.Queue()
    events.put(("input_preview_error", ("surface", 1, "old failure")))
    app = SimpleNamespace(events=events, _input_preview_request=("surface", 2),
                          _closing=False,
                          input_status=Mock(), _preview_error=Mock(), root=Mock(),
                          _poll=Mock())
    gui.AdsorptionApp._poll(app)
    app.input_status.set.assert_not_called()
    app._preview_error.assert_not_called()


def test_current_comparison_pane_follows_last_selected_candidate(tmp_path):
    structure = tmp_path / "POSCAR"
    structure.write_text("fixture", encoding="utf-8")
    current = {"file": "POSCAR", "candidate_id": 8, "surface_side": "top"}
    app = SimpleNamespace(_closing=False, _current_index=0, _result_rows=[current],
                          result={"output": str(tmp_path)}, _run_metadata={},
                          _surface_key_cache={}, embedded_preview=Mock(),
                          _reference_window=Mock(), _reference_previews=[Mock(), Mock()],
                          _reference_index=0, _preview_error=Mock())
    gui.AdsorptionApp._load_selected_preview(app)
    assert Path(app._reference_previews[1].load.call_args.args[0]) == structure
    assert app._reference_previews[1].load.call_args.kwargs["candidate"] == current
