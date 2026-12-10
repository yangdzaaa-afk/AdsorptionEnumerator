"""Dependency-aware, path-independent launcher for the desktop application."""

from __future__ import annotations

import importlib
import importlib.util
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "adsorption-C.py"
REQUIREMENTS = ROOT / "requirements.txt"
CORE_MODULES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "pymatgen": "pymatgen",
    "ase": "ase",
    "rdkit": "rdkit",
}
OPTIONAL_MODULES = {
    "tkinterdnd2": ("系统文件拖放", "仍可点击“选择文件”导入；安装 requirements.txt 可启用拖放"),
    "xlsxwriter": ("XLSX 报告导出", "CSV 与 JSON 核心结果仍可用"),
    "PySide6": ("独立 Qt 三维窗口", "结果生成、列表和报告仍可用"),
    "vtkmodules": ("球棍三维渲染", "结果生成、列表和报告仍可用"),
    "pubchempy": ("在线 CAS/名称查询", "离线输入和本地分子文件仍可用"),
}


def _quote_command(arguments: list[str]) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline(arguments)
    return shlex.join(arguments)


def check_dependencies() -> bool:
    missing = [module for module in CORE_MODULES if importlib.util.find_spec(module) is None]
    if missing:
        print("无法启动：缺少核心 Python 组件。")
        for module in missing:
            print(f"  - {module}")
        print("核心组件缺失会阻止结构读取、候选生成和桌面界面启动。")
        command = [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)]
        print("请在终端运行：")
        print("  " + _quote_command(command))
        return False

    try:
        importlib.import_module("tkinter")
    except (ImportError, OSError) as error:
        print(f"无法启动桌面界面：Tk/tkinter 不可用（{error}）。")
        print("Windows：使用 Python 安装器的 Modify，启用 Tcl/Tk and IDLE。")
        print("macOS：使用带 Tk 的 Python 3.12，或为当前发行版安装匹配的 Tk 组件。")
        print("Linux：使用带 tkinter 的 Python，系统包通常为 python3-tk；SSH 需要 X11 转发。")
        print("仍可在终端通过 --cli 使用结构生成：")
        print("  " + _quote_command([sys.executable, str(SCRIPT), "--help"]))
        return False

    missing_optional = [module for module in OPTIONAL_MODULES
                        if importlib.util.find_spec(module) is None]
    if missing_optional:
        print("可选组件未安装；相关功能会降级，主程序仍可使用：")
        for module in missing_optional:
            feature, fallback = OPTIONAL_MODULES[module]
            print(f"  - {module}：{feature}不可用；{fallback}。")
        print()
    return True


def linux_arguments(arguments):
    """One graphical entry; explicit automation and terminal modes stay separate."""
    arguments = list(arguments)
    modes = {"gui": "--gui", "tui": "--tui", "cli": "--cli"}
    if arguments and arguments[0] in modes:
        return [modes[arguments[0]], *arguments[1:]]
    if arguments[:1] in (["view"], ["sites"]) or any(flag in arguments for flag in ("--cli", "--tui", "--gui", "--help", "-h")):
        return arguments
    if arguments and not arguments[0].startswith("-"):
        return ["--gui", "--poscar", arguments[0], *arguments[1:]]
    return ["--gui", *arguments]


def run_desktop(command, *, environment, cwd=None):
    """Own one desktop process group so terminal cancellation stays bounded."""
    options = {"env": environment, "start_new_session": os.name == "posix"}
    if cwd is not None:
        options["cwd"] = cwd
    process = subprocess.Popen(command, **options)
    try:
        return process.wait()
    except KeyboardInterrupt:
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if process.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                process.wait()
        finally:
            signal.signal(signal.SIGINT, previous)
        print("已取消打开图形工作台。", file=sys.stderr, flush=True)
        return 130


def linux_main(arguments):
    arguments = linux_arguments(arguments)
    graphical = "--gui" in arguments
    if graphical:
        if not os.environ.get("DISPLAY"):
            print("无法打开可视化工作台：当前会话没有 X11 显示连接。", file=sys.stderr)
            print("请在已启用 X11 转发的 SSH/MobaXterm 终端运行 adsorb；Linux 本地桌面可直接运行。", file=sys.stderr)
            print("无显示的自动化任务使用 adsorb --cli --adsorbate ...；文字向导使用 adsorb tui。", file=sys.stderr)
            return 2
        if not check_dependencies():
            return 2
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    if graphical:
        # This module is also executed as a script by the platform launchers.
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from adsorption_support.native_launcher import forwarded_display
        environment["DISPLAY"] = forwarded_display(environment["DISPLAY"])
        print("正在打开可视化工作台…（Ctrl+C 可取消）", flush=True)
        return run_desktop([sys.executable, str(SCRIPT), *arguments], environment=environment)
    return subprocess.run([sys.executable, str(SCRIPT), *arguments], env=environment, check=False).returncode


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["--linux-entry"]:
        return linux_main(arguments[1:])
    if not SCRIPT.is_file():
        print(f"找不到程序入口：{SCRIPT}")
        print("请将 adsorption-C.py 与 adsorption_support 文件夹保持在同一目录。")
        return 2
    if not check_dependencies():
        return 2
    return run_desktop([sys.executable, str(SCRIPT)], cwd=ROOT, environment=dict(os.environ))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("已取消启动。", file=sys.stderr, flush=True)
        raise SystemExit(130) from None
