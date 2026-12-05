"""Graphical Linux entry and a stable, prompt-free JSON automation pipe."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from adsorption_support import launcher


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("arguments,expected", [
    ([], ["--gui"]), (["POSCAR"], ["--gui", "--poscar", "POSCAR"]),
    (["gui", "--poscar", "a b"], ["--gui", "--poscar", "a b"]),
    (["tui", "POSCAR"], ["--tui", "POSCAR"]),
    (["cli", "smiles:O", "--json"], ["--cli", "smiles:O", "--json"]),
    (["--cli", "smiles:O"], ["--cli", "smiles:O"]),
    (["view", "results"], ["view", "results"]), (["--help"], ["--help"]),
])
def test_linux_mode_routing(arguments, expected):
    assert launcher.linux_arguments(arguments) == expected


def test_graphical_launch_retains_caller_directory_and_no_terminal_questions(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.setattr(launcher, "check_dependencies", lambda: True)
    calls = []
    monkeypatch.setattr(launcher.subprocess, "run", lambda argv, **kw: calls.append((argv, kw)) or SimpleNamespace(returncode=0))
    assert launcher.linux_main(["POSCAR", "--conformers", "4"]) == 0
    assert calls[0][0][-5:] == ["--gui", "--poscar", "POSCAR", "--conformers", "4"]
    assert "cwd" not in calls[0][1]
    assert calls[0][1]["env"]["DISPLAY"] == ":99"
    assert os.getcwd() == str(tmp_path)


def test_missing_display_does_not_silently_return_to_terminal_wizard(monkeypatch, capsys):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected child"))
    assert launcher.linux_main([]) == 2
    assert "X11" in capsys.readouterr().err


def test_cli_does_not_check_or_import_desktop_dependencies(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(launcher, "check_dependencies", lambda: pytest.fail("Tk dependency check in CLI"))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=5))
    assert launcher.linux_main(["--cli", "smiles:O"]) == 5


def test_cli_gui_argument_prefill_reaches_real_desktop_entry(monkeypatch):
    spec = importlib.util.spec_from_file_location("prefill_program", ROOT/"adsorption-C.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    calls = []
    monkeypatch.setattr(app, "gui", calls.append)
    assert app.cli(["--gui", "--poscar", "my surface", "--adsorbate", "smiles:O", "--constrained-internal-samples", "2"]) == 0
    assert calls[0]["poscar"] == str(Path("my surface").resolve()) and calls[0]["adsorbate"] == "smiles:O"
    assert calls[0]["options"]["constrained_internal_samples"] == 2


def test_empty_graphical_entry_preserves_saved_desktop_preferences(monkeypatch):
    spec = importlib.util.spec_from_file_location("preference_program", ROOT/"adsorption-C.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    calls = []
    monkeypatch.setattr(app, "gui", lambda defaults=None: calls.append(defaults))
    assert app.cli(["--gui"]) == 0 and calls == [None]


def test_graphical_display_failure_has_an_actionable_message(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("display_failure_program", ROOT/"adsorption-C.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    def unavailable():
        raise RuntimeError("cannot connect to display")
    monkeypatch.setattr(app, "gui", unavailable)
    assert app.cli(["--gui"]) == 2
    assert "X11" in capsys.readouterr().err


def test_real_cli_json_is_one_document_and_progress_is_stderr(tmp_path):
    surface = ROOT/"adsorption_support/examples/POSCAR_Cu111"
    command = [sys.executable, str(ROOT/"adsorption-C.py"), "--cli", "--json", "--adsorbate", "smiles:O",
        "--poscar", str(surface), "--output-dir", str(tmp_path), "--offline", "--no-opt", "--no-plot",
        "--conformers", "1", "--site-types", "ontop", "--binding-kinds", "single", "--max-denticity", "1",
        "--distance-scales", "1", "--off-symmetry", "0", "--free-orientations", "0", "--max-candidates", "4"]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", input="", timeout=30)
    assert result.returncode == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["schema_version"] == "adsorption-cli-result-1" and document["exit_code"] == 0
    assert document["result"]["stats"]["sampled"] <= 4
    assert Path(document["result"]["metadata"]).is_file()
    assert "搜索覆盖" in result.stderr


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_real_cli_without_species_never_prompts_or_opens_tk(encoding):
    result = subprocess.run([sys.executable, str(ROOT/"adsorption-C.py"), "--cli"],
                            input="", capture_output=True, text=True, encoding="utf-8", timeout=15,
                            env=dict(os.environ, PYTHONIOENCODING=encoding, PYTHONUTF8="0"))
    assert result.returncode == 2
    assert "不会打开交互提示" in result.stderr and not result.stdout


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_cli_json_error_preserves_nonzero_exit_and_machine_readable_reason(tmp_path, encoding):
    result = subprocess.run([sys.executable, str(ROOT/"adsorption-C.py"), "--cli", "--json",
        "--adsorbate", "smiles:O", "--poscar", str(tmp_path/"missing"), "--output-dir", str(tmp_path/"output")],
        capture_output=True, text=True, encoding="utf-8", input="", timeout=15,
        env=dict(os.environ, PYTHONIOENCODING=encoding, PYTHONUTF8="0"))
    assert result.returncode == 2
    document = json.loads(result.stdout)
    assert document["exit_code"] == 2 and document["error"]
