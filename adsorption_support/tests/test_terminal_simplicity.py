"""Daily interactions stay concise while complete scientific records remain available."""

import importlib.util
import json
from pathlib import Path

import pytest

from adsorption_support.terminal_results import ResultBrowser
from adsorption_support.terminal_ui import TerminalApp
from adsorption_support.tests.test_result_selection import make_run


ROOT = Path(__file__).resolve().parents[2]


def program():
    spec = importlib.util.spec_from_file_location("concise_terminal_program", ROOT / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def requires_real_soap():
    pytest.importorskip("dscribe", reason="真实 SOAP 终端集成测试需要 requirements-backend.txt")


def _assert_explicit_surface_daily_flow(tmp_path, monkeypatch, *, postprocess):
    p = program()
    surface = tmp_path / "POSCAR"
    surface.write_bytes((ROOT / "adsorption_support/examples/POSCAR_Cu111").read_bytes())
    backend = tmp_path / "backend.json"
    backend.write_text(json.dumps({"site_backends": ["native"], "selection_budget": 1,
                                   "relaxation_budget": 1, "descriptor_budget": 20,
                                   "postprocess": postprocess}), encoding="utf-8")
    monkeypatch.setenv("ADSORPTION_BACKEND_CONFIG", str(backend))
    monkeypatch.chdir(tmp_path)
    args = p.parser().parse_args(["--tui", str(surface), "--conformers", "1", "--site-types", "ontop",
        "--binding-kinds", "single", "--max-denticity", "1", "--off-symmetry", "0", "--free-orientations", "0",
        "--distance-scales", "1", "--azimuths", "0", "--tilts", "0", "--rolls", "0", "--no-opt",
        "--budget-per-stratum", "1"])
    initial = p.cli_settings(args)
    assert initial["poscar"] == str(surface)
    assert initial["adsorbate"] == ""
    answers = iter(["smiles:O", "y", "-", "y", "0", "0"])
    output, prompts = [], []
    def read(prompt):
        prompts.append(prompt)
        return next(answers)
    app = TerminalApp(p.generate, p.resolve, p.formula, initial, store_path=tmp_path / "config/tasks.json",
                      read=read, write=output.append, surface_hint=p.terminal_surface_argument(args))
    assert app.run() == 0
    assert sum("分子身份：" in line for line in output) == 1
    assert not any("选择表面" in prompt or "中间体 [POSCAR]" in prompt for prompt in prompts)
    text = "\n".join(output)
    assert "--backend-json" not in text and "--max-candidates" not in text
    assert "基底预检：planar_vacuum_found" not in text
    assert len(text.splitlines()) < 35
    root = Path(app.config["output"])
    log = next(root.glob("*/session-*.log")).read_text(encoding="utf-8")
    assert "重放命令：" in log and "--backend-json" in log
    assert "基底预检：" in log
    metadata_path = next(root.glob("*/metadata.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["stats"]["accepted"] > 0
    if postprocess:
        assert "选样后处理状态：" in log and metadata["backend_refinement"]["status"] == "completed"
    else:
        assert "选样后处理状态：" not in log and "backend_refinement" not in metadata


def test_explicit_surface_runs_daily_flow_without_cli_wall_or_duplicate_identity(tmp_path, monkeypatch):
    _assert_explicit_surface_daily_flow(tmp_path, monkeypatch, postprocess=False)


@pytest.mark.usefixtures("requires_real_soap")
def test_explicit_surface_daily_flow_with_real_soap(tmp_path, monkeypatch):
    _assert_explicit_surface_daily_flow(tmp_path, monkeypatch, postprocess=True)


def test_results_do_not_repeat_tables_after_errors_and_zero_returns(tmp_path):
    root, _ = make_run(tmp_path)
    output = []
    answers = iter(["bad-command", "0"])
    browser = ResultBrowser(root, read=lambda _: next(answers), write=output.append)
    browser.run()
    assert sum("未知命令" in line for line in output) == 1
    assert not any("编号 | 构型组/姿态" in line for line in output)
    assert len(output) < 10
    assert browser.command("2")
    assert any("编号 | 构型组/姿态" in line for line in output)


def test_zero_from_result_path_returns_without_trying_to_open_a_zero_directory(tmp_path):
    p = program()
    initial = p.cli_settings(p.parser().parse_args(["--tui"]))
    answers = iter(["2", "0", "0"])
    output = []
    app = TerminalApp(p.generate, p.resolve, p.formula, initial, store_path=tmp_path / "tasks.json",
                      read=lambda _: next(answers), write=output.append)
    assert app.run() == 0
    assert not any("操作未完成" in line for line in output)


def test_cli_molecular_positional_argument_keeps_its_original_meaning():
    p = program()
    args = p.parser().parse_args(["--cli", "name:CO2", "--poscar", "/work/POSCAR"])
    assert p.cli_settings(args)["adsorbate"] == "name:CO2"
    assert p.terminal_surface_argument(args) is None
