"""Windows-safe CPU fallback and explicit, locale-independent text protocols."""

import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from adsorption_support.runtime_budget import RuntimeBudget


ROOT = Path(__file__).resolve().parents[2]


def test_missing_load_average_uses_one_core_without_posix_sampling(monkeypatch, tmp_path):
    monkeypatch.delattr(os, "getloadavg", raising=False)
    budget = RuntimeBudget(20, cpu_max=10, directory=tmp_path)
    def unsupported_snapshot():
        pytest.fail("load-average fallback must not require POSIX process sampling")
    monkeypatch.setattr(budget, "snapshot", unsupported_snapshot)
    assert budget.available_cpu_budget() == 1
    assert budget.limit == 20 * 10**9


@pytest.mark.parametrize("value", [(), (float("nan"),), (float("inf"),), ("unavailable",)])
def test_unusable_load_average_does_not_admit_extra_threads(monkeypatch, tmp_path, value):
    monkeypatch.setattr(os, "getloadavg", lambda: value, raising=False)
    assert RuntimeBudget(20, directory=tmp_path).available_cpu_budget() == 1


def test_load_average_os_error_falls_back_without_hiding_other_task_errors(monkeypatch, tmp_path):
    def unavailable():
        raise OSError("not supported by this operating system")
    monkeypatch.setattr(os, "getloadavg", unavailable, raising=False)
    assert RuntimeBudget(20, directory=tmp_path).available_cpu_budget() == 1


@pytest.mark.parametrize("worker_name", ["model_worker", "site_worker"])
def test_json_worker_pins_its_pipes_to_utf8_with_a_cp1252_parent_environment(worker_name):
    if worker_name == "model_worker":
        code = """
from adsorption_support import model_worker as worker
def fake_load(config):
    print('中文诊断：“权重路径”')
    return object(), {'name': config['name']}
worker.load_model = fake_load
raise SystemExit(worker.main())
"""
        request = {"action": "load", "model": {"name": "中文权重：“测试”"}}
    else:
        code = """
from adsorption_support import site_worker as worker
def fake_sites(request):
    print('中文诊断：“表面路径”')
    return {'name': request['name'], 'sites': []}
worker.catkit_sites = fake_sites
raise SystemExit(worker.main())
"""
        request = {"name": "中文权重：“测试”"}
    # Match production's ASCII module invocation: Python must start before
    # worker main can configure its pipes, even with an ASCII filesystem locale.
    code = code.encode("ascii", errors="backslashreplace").decode("ascii")
    completed = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
        input=(json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8"),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0",
             "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}, timeout=30)
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    reply = json.loads(completed.stdout.decode("utf-8"))
    assert reply["ok"]
    assert (reply["model"] if worker_name == "model_worker" else reply)["name"] == "中文权重：“测试”"
    assert "中文诊断" in completed.stderr.decode("utf-8")


def test_text_file_boundaries_declare_encoding_in_production_and_fixtures():
    paths = [ROOT / "adsorption-C.py", *(ROOT / "adsorption_support").rglob("*.py"),
             *(ROOT / "tools").glob("*.py")]
    failures = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else (
                node.func.id if isinstance(node.func, ast.Name) else "")
            if any(keyword.arg == "encoding" for keyword in node.keywords):
                continue
            if name in {"read_text", "write_text"}:
                positional_encoding = 1 if name == "read_text" else 2
                if len(node.args) < positional_encoding:
                    failures.append(f"{path.relative_to(ROOT)}:{node.lineno} {name}")
            elif name in {"open", "fdopen"}:
                index = 0 if isinstance(node.func, ast.Attribute) and name == "open" else 1
                mode = next((keyword.value for keyword in node.keywords if keyword.arg == "mode"), None)
                if mode is None:
                    mode = node.args[index] if len(node.args) > index else ast.Constant(value="r")
                if isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" not in mode.value:
                    # fdopen/open's encoding is the fourth positional argument
                    # for builtin calls, third for Path.open.
                    positional_encoding = 3 if index == 0 else 4
                    if len(node.args) < positional_encoding:
                        failures.append(f"{path.relative_to(ROOT)}:{node.lineno} {name}")
    assert not failures, "Text I/O must explicitly declare encoding:\n" + "\n".join(failures)


def test_captured_production_subprocess_text_declares_encoding():
    failures = []
    for path in [ROOT / "adsorption-C.py", *(ROOT / "adsorption_support").glob("*.py"), *(ROOT / "tools").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in {"run", "Popen", "check_output"}:
                continue
            text_mode = any(keyword.arg in {"text", "universal_newlines"}
                            and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
                            for keyword in node.keywords)
            if text_mode and not any(keyword.arg == "encoding" for keyword in node.keywords):
                failures.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not failures, "Captured text subprocesses must declare encoding:\n" + "\n".join(failures)
