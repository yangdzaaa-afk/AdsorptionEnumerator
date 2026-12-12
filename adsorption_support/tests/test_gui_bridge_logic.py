"""Public GUI/backend boundaries, without creating a native Tk interpreter."""

from pathlib import Path
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

from adsorption_support import gui


def test_output_parent_is_a_file_keeps_path_in_log_and_explains_recovery(tmp_path):
    barrier = tmp_path / "已有文件"
    barrier.touch()
    output = barrier / "results"
    app = SimpleNamespace(events=queue.SimpleQueue())

    def generate(**kwargs):
        Path(kwargs["output"]).mkdir(parents=True)

    gui.AdsorptionApp._work(app, {"output": str(output)}, threading.Event(), callback=generate)
    event, (message, detail, cancelled, field) = app.events.get_nowait()
    assert event == "error" and not cancelled and field == "output"
    assert "已有文件" in detail
    assert "文件夹" in message and str(tmp_path) not in message


def test_queue_normalizes_editor_settings_before_calling_real_generator(tmp_path):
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

    app = SimpleNamespace(generate_callback=strict_generate, events=queue.SimpleQueue())
    result = gui.AdsorptionApp._generate_queued(app, **values)
    assert result["output"] == str(tmp_path / "outputs")
    assert received[0][:3] == (str(surface), "CO2", (1, 1, 1))
    assert received[0][3]["pipeline"] == "periodic_contact_v3"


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
    events = queue.Queue()
    events.put(("input_preview_error", ("surface", 1, "old failure")))
    app = SimpleNamespace(events=events, _input_preview_request=("surface", 2),
                          _closing=False, _surface_preview_revision=2,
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
                          _reference_window=Mock(), _reference_previews=[Mock()],
                          _reference_index=0, _preview_error=Mock())
    gui.AdsorptionApp._load_selected_preview(app)
    assert Path(app.embedded_preview.load.call_args.args[0]) == structure
    assert app.embedded_preview.load.call_args.kwargs["candidate"] == current
    app._reference_previews[0].load.assert_not_called()
