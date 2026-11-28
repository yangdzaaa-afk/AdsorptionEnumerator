"""Real offline terminal workflows, persistent selections and cooperative stop."""

from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

import pytest

from adsorption_support.result_selection import load_browser_state, load_run
from adsorption_support.task_store import TaskStore
from adsorption_support.terminal_results import ResultBrowser
from adsorption_support.terminal_ui import TerminalApp, indices, run_terminal


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def program():
    spec = importlib.util.spec_from_file_location("terminal_program", ROOT / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config(program, tmp_path):
    args = program.parser().parse_args(["--tui", "--poscar", str(ROOT / "adsorption_support/examples/POSCAR_Cu111"),
                                        "--output-dir", str(tmp_path / "生成 结果"), "--site-types", "ontop",
                                        "--conformers", "1", "--binding-kinds", "single", "--max-denticity", "1",
                                        "--off-symmetry", "0", "--distance-scales", "1", "--free-orientations", "0",
                                        "--azimuths", "0", "--tilts", "0", "--rolls", "0",
                                        "--budget-per-stratum", "1", "--no-opt", "--no-plot"])
    return program.cli_settings(args)


def replies(values):
    iterator = iter(values)
    def read(prompt):
        try:
            return next(iterator)
        except StopIteration:
            raise AssertionError(f"unexpected prompt: {prompt}") from None
    return read


def deny_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("terminal attempted network access")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.delenv("DISPLAY", raising=False)


@pytest.mark.parametrize("value,maximum,expected", [("1,3,5-7", 8, [1, 3, 5, 6, 7]),
                                                   ("2 2，4", 4, [2, 4]), ("-", 3, [])])
def test_atom_ranges(value, maximum, expected):
    assert indices(value, maximum) == expected


@pytest.mark.parametrize("value", ["0", "3-2", "1-999999999", "__import__('os')", "1.2"])
def test_invalid_or_executable_atom_input_rejected(value):
    with pytest.raises(ValueError):
        indices(value, 4)


def test_wizard_generate_browse_select_export_and_reopen_without_display_or_network(program, tmp_path, monkeypatch):
    deny_network(monkeypatch)
    settings = config(program, tmp_path)
    output = []
    # Menu, surface, molecular identity, region, sampling, final confirmation.
    answers = iter(["4", "1", "", "", "", "smiles:O", "", "", "y",
                    "n", "-", "any", "heavy", "-", "single", "1", "chon", "1", "5000", "1", "n", "", "y"])
    browser_commands = iter(["all", f'export "{tmp_path / "导出目录"}" directories', "q"])
    def read(prompt):
        if prompt == "结果命令 > ":
            return next(browser_commands)
        try:
            return next(answers)
        except StopIteration:
            return "0"
    assert run_terminal(program.generate, program.resolve, program.formula, initial=settings,
                        store_path=tmp_path / "配置/tasks.json", read=read, write=output.append) == 0
    run = next(Path(settings["output"]).glob("*/metadata.json")).parent
    _, rows, metadata = load_run(run)
    assert rows and metadata["effective_config"]["offline"] is True
    assert metadata["effective_config"]["make_plot"] is False
    state = load_browser_state(run)
    assert len(state["checked_files"]) == len(rows)
    selection = next((tmp_path / "导出目录").glob("*/selection.json"))
    assert json.loads(selection.read_text(encoding="utf-8"))["count"] == len(rows)
    assert len(list(selection.parent.glob("*/POSCAR"))) == len(rows)
    reopened = ResultBrowser(run, write=output.append)
    assert len(reopened.checked) == len(rows)
    assert reopened.current == rows[0]["file"]
    assert any("分子身份" in line for line in output)
    assert any("oxygen_donor_candidate" in line for line in output)


def test_co_ambiguity_and_species_state_are_explicit(program, tmp_path):
    app = TerminalApp(program.generate, program.resolve, program.formula, config(program, tmp_path),
                      store_path=tmp_path / "tasks.json", read=replies(["CO", "1", "", "", "y"]), write=lambda _: None)
    try:
        app.molecule_step()
        assert app.config["adsorbate"] == "name:CO"
        assert len(app.molecule) == 2
        assert app.source["identity"]["hydrogen_count"] == 0
    finally:
        app._temporary.cleanup()


def test_back_cancel_and_eof_save_recoverable_settings(program, tmp_path):
    settings = config(program, tmp_path)
    log = []
    app = TerminalApp(program.generate, program.resolve, program.formula, settings,
                      store_path=tmp_path / "tasks.json",
                      read=replies(["", "bottom", "2 2", "/back", "", "top", "1 1", "/cancel"]), write=log.append)
    try:
        assert app.wizard() is None
        draft = json.loads(app.draft_path.read_text(encoding="utf-8"))["settings"]
        assert draft["repeat"] == [1, 1, 1] and draft["options"]["surface_side"] == "top"
        restored = deepcopy(draft)
        restored.update(offline=False, make_plot=True)
        app.adopt(restored)
        assert app.config["offline"] and not app.config["make_plot"]
    finally:
        app._temporary.cleanup()


def test_library_is_offline_and_used_by_actual_generator(program, tmp_path, monkeypatch):
    deny_network(monkeypatch)
    app = TerminalApp(program.generate, program.resolve, program.formula, config(program, tmp_path),
                      store_path=tmp_path / "settings/tasks.json", write=lambda _: None)
    try:
        app.library = {"offline-water": "O"}
        app.config["adsorbate"] = "name:offline-water"
        result = app.execute(app.config)
        _, rows, metadata = load_run(result["output"])
        assert rows and metadata["resolved_as"] == "local_species_library"
        assert metadata["input"] == "name:offline-water"
        with pytest.raises(ValueError, match="离线"):
            app.resolve("unknown-species", app.cache)
    finally:
        app._temporary.cleanup()


def test_signal_stop_saves_partial_run_and_restores_handlers(program, tmp_path, monkeypatch):
    deny_network(monkeypatch)
    settings = config(program, tmp_path)
    settings["adsorbate"] = "smiles:O"
    before = signal.getsignal(signal.SIGINT)
    def controlled(**kwargs):
        progress = kwargs["progress"]
        def update(done, total, counts):
            if done >= 1:
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            progress(done, total, counts)
        kwargs["progress"] = update
        return program.generate(**kwargs)
    app = TerminalApp(controlled, program.resolve, program.formula, settings,
                      store_path=tmp_path / "tasks.json", write=lambda _: None)
    try:
        result = app.execute(settings)
        assert result["stats"]["status"] == "cancelled"
        assert result["stats"]["accepted"] > 0
        assert load_run(result["output"])[1]
        assert signal.getsignal(signal.SIGINT) == before
    finally:
        app._temporary.cleanup()


def test_batch_preserves_failures_and_resets_molecular_state(program, tmp_path, monkeypatch):
    deny_network(monkeypatch)
    settings = config(program, tmp_path)
    settings["adsorbate"] = "smiles:O"
    app = TerminalApp(program.generate, program.resolve, program.formula, settings,
                      store_path=tmp_path / "tasks.json", write=lambda _: None)
    try:
        app.execute(settings, inputs=["smiles:O", "name:no-local-record", "smiles:N"])
        queue = json.loads(next(Path(settings["output"]).glob("queue_*/queue.json")).read_text(encoding="utf-8"))
        assert [item["status"] for item in queue["items"]] == ["completed", "failed", "completed"]
        assert len(TaskStore(tmp_path / "tasks.json").load()["recent_tasks"]) == 2
    finally:
        app._temporary.cleanup()


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal delivery is Linux/macOS specific")
def test_real_sigterm_in_isolated_terminal_process_saves_candidates(tmp_path):
    code = """
import importlib.util, json, os, signal, sys
from pathlib import Path
from adsorption_support.terminal_ui import TerminalApp
spec = importlib.util.spec_from_file_location('signal_program', 'adsorption-C.py')
program = importlib.util.module_from_spec(spec)
spec.loader.exec_module(program)
config = program.cli_settings(program.parser().parse_args([
    '--poscar','adsorption_support/examples/POSCAR_Cu111','--adsorbate','smiles:O',
    '--output-dir',sys.argv[1], '--site-types','ontop','--conformers','1',
    '--max-denticity','1','--binding-kinds','single','--distance-scales','1',
    '--off-symmetry','0','--budget-per-stratum','1','--no-opt','--no-plot']))
def generate(**kwargs):
    progress = kwargs['progress']
    def update(done, total, counts):
        if done >= 1:
            os.kill(os.getpid(), signal.SIGTERM)
        progress(done, total, counts)
    kwargs['progress'] = update
    return program.generate(**kwargs)
app = TerminalApp(generate, program.resolve, program.formula, config,
                  store_path=Path(sys.argv[1]) / 'tasks.json', write=lambda _: None)
try:
    result = app.execute(config)
    print(json.dumps(result['stats']))
finally:
    app._temporary.cleanup()
"""
    result = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path / "stopped")],
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=30,
                            start_new_session=True)
    assert result.returncode == 0, result.stderr
    stats = json.loads(result.stdout)
    assert stats["status"] == "cancelled" and stats["accepted"] > 0


def test_entry_starts_without_gui_modules_and_rejects_online(tmp_path):
    guard = """
import importlib.abc, runpy, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'tkinter','tkinterdnd2','vtk','vtkmodules','PySide6'}:
            raise AssertionError('headless entry imported ' + fullname)
sys.meta_path.insert(0, Guard())
sys.argv = ['adsorption-C.py', '--tui', '--task-store', sys.argv[1]]
runpy.run_path('adsorption-C.py', run_name='__main__')
"""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg", "PYTHONIOENCODING": "ascii"}
    env.pop("DISPLAY", None)
    result = subprocess.run([sys.executable, "-B", "-c", guard, str(tmp_path / "tasks.json")], input="0\n",
                            cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stderr
    assert "离线终端版" in result.stdout
    rejected = subprocess.run([sys.executable, "-B", "adsorption-C.py", "--tui", "--online"],
                              cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert rejected.returncode == 2 and "离线" in rejected.stderr


def test_browser_filters_checks_notes_move_and_export(program, tmp_path):
    settings = config(program, tmp_path)
    settings["adsorbate"] = "smiles:O"
    result = program.generate(**settings, log=lambda _: None)
    browser = ResultBrowser(result["output"], write=lambda _: None)
    first = browser.rows[0]
    browser.command("all")
    browser.command(f"note {first['candidate_id']} 优先送算")
    browser.command("filter side=bottom")
    assert not browser.visible() and len(browser.checked) == len(browser.rows)
    browser.command("clear")
    browser.command(f"show {first['candidate_id']}")
    state = load_browser_state(result["output"])
    assert state["notes"][first["file"]] == "优先送算"
    original = Path(result["output"])
    moved = original.with_name("移动后的 结果")
    original.rename(moved)
    restored = ResultBrowser(moved, write=lambda _: None)
    restored.command(f'export "{tmp_path / "exports"}" flat')
    assert len(list((tmp_path / "exports").glob("*/*.vasp"))) == len(browser.rows)
