"""Shared workflow controls, a real offline directory run and command install."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import pytest

from adsorption_support.backend_config import BackendOptions
from adsorption_support.result_selection import load_run
from adsorption_support.task_store import cli_argv
from adsorption_support.terminal_ui import TerminalApp
from adsorption_support.workflow import PRESET_VERSION, next_output_directory, recommended_settings, screening_plan_text, workflow_text
from adsorption_support.workflow_controls import fields, from_values


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def program():
    spec = importlib.util.spec_from_file_location("workflow_program", ROOT / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_is_editable_and_cli_replay_keeps_enabled_steps(program, tmp_path):
    base = program.cli_settings(program.parser().parse_args(["--cli", "name:CO2"]))
    base["options"]["conformers"] = 7
    base["backend"] = BackendOptions().as_dict()
    config = recommended_settings(base)
    assert config["options"]["conformers"] == 7
    assert config["options"]["workflow_preset"] == PRESET_VERSION
    assert config["backend"]["selection_budget"] == 20 and config["offline"]
    args = cli_argv(config)[2:]
    replay = program.cli_settings(program.parser().parse_args(args))
    assert BackendOptions.from_dict(replay["backend"]).as_dict() == config["backend"]
    assert replay["options"]["workflow_preset"] == PRESET_VERSION
    ui = fields(config["backend"], enabled=True)
    ui["selection_budget"] = 13
    ui["soap_enabled"] = False
    ui["model_enabled"] = False
    backend = from_values(ui)
    assert backend["selection_budget"] == 13 and not backend["postprocess"]
    assert "SOAP/模型后处理：未启用" in workflow_text({"backend": backend})
    ui["backend_enabled"] = False
    assert from_values(ui) is None


def test_single_point_workflow_text_is_distinct_from_pre_relaxation():
    backend = BackendOptions.from_dict({'model_mode': 'single_point', 'models': [
        {'kind': 'mace', 'path': 'test-only-local.model'}]}).as_dict()
    text = screening_plan_text({'backend': backend})
    assert '全库单点' in text and '坐标不变' in text
    assert '预弛豫' not in text
    assert '反馈补采' not in workflow_text({'backend': backend})
    values = fields(backend, enabled=True)
    assert from_values(values)['model_mode'] == 'single_point'


def test_missing_model_configuration_is_explained_and_invalid_combinations_rejected():
    ui = fields(enabled=True)
    ui["model_enabled"] = True
    with pytest.raises(ValueError, match="checkpoint"):
        from_values(ui)
    ui["soap_enabled"] = False
    with pytest.raises(ValueError, match="依赖 SOAP"):
        from_values(ui)
    with pytest.raises(ValueError, match="后处理"):
        BackendOptions.from_dict({"postprocess": False, "models": [{"kind": "mace"}]})


def test_installed_offline_model_defaults_and_explicit_override(tmp_path, monkeypatch):
    from adsorption_support import workflow
    package = tmp_path / "program/adsorption_support"
    package.mkdir(parents=True)
    installed = package.parent / ".backends/default-backend.json"
    installed.parent.mkdir()
    installed.write_text(json.dumps({"selection_budget": 7, "models": [
        {"kind": "mace", "path": "models/local.model", "python": "mace-env/bin/python", "name": "installed-mace"}]}), encoding="utf-8")
    monkeypatch.setattr(workflow, "__file__", str(package / "workflow.py"))
    monkeypatch.delenv("ADSORPTION_BACKEND_CONFIG", raising=False)
    defaults = workflow.recommended_backend()
    assert defaults["models"][0]["path"] == str(installed.parent / "models/local.model")
    assert defaults["models"][0]["python"] == str(installed.parent / "mace-env/bin/python")
    assert "installed-mace" in screening_plan_text({"backend": defaults})
    explicit = tmp_path / "geometry.json"
    explicit.write_text('{"selection_budget": 3}', encoding="utf-8")
    monkeypatch.setenv("ADSORPTION_BACKEND_CONFIG", str(explicit))
    assert workflow.recommended_backend()["selection_budget"] == 3
    saved = workflow.recommended_settings({"backend": {"models": [], "selection_budget": 11}})
    assert saved["backend"]["models"] == [] and saved["backend"]["selection_budget"] == 11
    assert "ML 未启用" in screening_plan_text(saved)
    assert "均已关闭" in screening_plan_text({"backend": {"postprocess": False}})


def test_directory_workflow_real_offline_generation_and_sibling_output(program, tmp_path, monkeypatch):
    pytest.importorskip("dscribe")
    slab_dir = tmp_path / "优化 slab"
    slab_dir.mkdir()
    source = ROOT / "adsorption_support/examples/POSCAR_Cu111"
    shutil.copyfile(source, slab_dir / "CONTCAR")
    shutil.copyfile(source, slab_dir / "POSCAR")
    config = program.cli_settings(program.parser().parse_args([
        "--tui", "--conformers", "1", "--site-types", "ontop", "--max-denticity", "1",
        "--binding-kinds", "single", "--budget-per-stratum", "1", "--off-symmetry", "0",
        "--free-orientations", "0", "--distance-scales", "1", "--no-opt", "--no-plot"]))
    backend = tmp_path / "backend.json"
    backend.write_text(json.dumps({"site_backends": ["native", "voronoi"], "selection_budget": 2,
                                   "soap": {"n_max": 3, "l_max": 2}}), encoding="utf-8")
    monkeypatch.setenv("ADSORPTION_BACKEND_CONFIG", str(backend))
    monkeypatch.chdir(slab_dir)
    def denied(*args, **kwargs):
        raise AssertionError("offline workflow contacted network")
    monkeypatch.setattr(socket, "create_connection", denied)
    answers = iter(["1", "smiles:O", "y", "-", "y", "all", "q"])
    log = []
    app = TerminalApp(program.generate, program.resolve, program.formula, config,
                      store_path=tmp_path / "user/tasks.json", read=lambda prompt: next(answers), write=log.append)
    try:
        app.directory_task()
        assert Path(app.config["poscar"]) == slab_dir / "CONTCAR"
        assert Path(app.config["output"]) == tmp_path / "adsorption_001"
        metadata_file = next((tmp_path / "adsorption_001").glob("*/metadata.json"))
        result, rows, metadata = load_run(metadata_file.parent)
        assert result["default_view"] == "recommended" and any(row["active_recommended"] for row in rows)
        assert metadata["effective_config"]["options"]["workflow_preset"] == PRESET_VERSION
        assert any("优化收敛：未核实" in line for line in log)
        assert next_output_directory(slab_dir / "CONTCAR").name == "adsorption_002"
    finally:
        app._temporary.cleanup()


def test_directory_batch_draft_restores_confirmed_list_and_modified_plan(program, tmp_path, monkeypatch):
    slab_dir = tmp_path / "slab"
    slab_dir.mkdir()
    shutil.copyfile(ROOT / "adsorption_support/examples/POSCAR_Cu111", slab_dir / "CONTCAR")
    monkeypatch.chdir(slab_dir)
    config = program.cli_settings(program.parser().parse_args(["--tui"]))
    answers = iter(["1", "smiles:O", "y", "smiles:N", "y", "-", "s"])
    app = TerminalApp(program.generate, program.resolve, program.formula, config,
                      store_path=tmp_path / "user/tasks.json", read=lambda prompt: next(answers), write=lambda text: None)
    try:
        app.directory_task()
        draft = json.loads(app.draft_path.read_text(encoding="utf-8"))
        assert draft["inputs"] == ["smiles:O", "smiles:N"] and draft["mode"] == "directory"
        app.config["backend"] = None
        app.read = lambda prompt: "s"
        app.directory_task(resume=True)
        restored = json.loads(app.draft_path.read_text(encoding="utf-8"))
        assert restored["inputs"] == draft["inputs"] and restored["settings"]["backend"] is None
    finally:
        app._temporary.cleanup()


@pytest.mark.skipif(os.name != "posix", reason="POSIX PATH launcher")
def test_installed_command_keeps_cwd_quotes_paths_and_does_not_replace_user_command(tmp_path):
    spec = importlib.util.spec_from_file_location("command_installer", ROOT / "tools/install_cli.py")
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    launcher = tmp_path / "程序 目录/start.sh"
    launcher.parent.mkdir()
    launcher.write_text('#!/bin/sh\npwd\nprintf "%s\\n" "$ADSORPTION_PYTHON" "$1"\n', encoding="utf-8")
    launcher.chmod(0o755)
    profile = tmp_path / ".bashrc"
    profile.write_text("# user-owned settings\nexport OTHER=unchanged\n", encoding="utf-8")
    command, _ = installer.install(launcher, bin_dir=tmp_path / "我的 bin", shell_init=profile, python=sys.executable)
    first = profile.read_text(encoding="utf-8")
    installer.install(launcher, bin_dir=command.parent, shell_init=profile, python=sys.executable)
    assert profile.read_text(encoding="utf-8") == first and first.count(installer.PATH_START) == 1
    result = subprocess.run([str(command), "a b"], cwd=tmp_path, capture_output=True, text=True, check=True,
                            env={**os.environ, "PATH": "/no-external-commands"})
    assert result.stdout.splitlines() == [str(tmp_path.resolve()), sys.executable, "a b"]
    command.write_text("#!/bin/sh\n# user's other tool\n", encoding="utf-8")
    with pytest.raises(ValueError, match="同名命令"):
        installer.install(launcher, bin_dir=command.parent)
