"""Dependency-aware, path-independent launcher for the desktop application."""

from __future__ import annotations

import importlib
import importlib.util
import shlex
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


def main() -> int:
    if not SCRIPT.is_file():
        print(f"找不到程序入口：{SCRIPT}")
        print("请将 adsorption-C.py 与 adsorption_support 文件夹保持在同一目录。")
        return 2
    if not check_dependencies():
        return 2
    return subprocess.run([sys.executable, str(SCRIPT)], cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
