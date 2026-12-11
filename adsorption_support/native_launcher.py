"""Launch the optional native picker without importing graphics in the TUI."""

from __future__ import annotations

import os
from pathlib import Path
import re
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def forwarded_display(display):
    """Use a numeric loopback address when the minimal image lacks NSS.

    SSH uses localhost:N while the prior Unix-socket tests used :N. Keep the
    display/screen numbers and Xauthority unchanged. Try both loopback families
    because sshd may listen on only one of them.
    """
    match = re.fullmatch(r"localhost:(\d+)(\.\d+)?", display)
    if not match:
        return display
    number, screen = match.groups()
    port = 6000 + int(number)
    if port > 65535:
        return display
    for host, address in (("127.0.0.1", "127.0.0.1"), ("::1", "[::1]")):
        try:
            with socket.create_connection((host, port), timeout=1):
                return f"{address}:{number}{screen or ''}"
        except OSError:
            continue
    # Let Xlib report the unavailable display. No hostname lookup is needed.
    return f"127.0.0.1:{number}{screen or ''}"


def viewer_runtime():
    """Share the isolated renderer and its X11/Mesa setup with the full desktop."""
    configured = os.environ.get("ADSORPTION_VIEWER_PYTHON")
    installed = ROOT / ".backends/native-env/bin/python"
    python = configured or (str(installed) if installed.is_file() else sys.executable)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment.pop("ADSORPTION_X11_GUI_PID", None)
    raster = str(ROOT / ".backends/desktop-runtime/lib/libadsorb-x11.so")
    if environment.get("LD_PRELOAD"):
        libraries = [path for path in re.split(r"[\s:]+", environment["LD_PRELOAD"]) if path and path != raster]
        if libraries:
            environment["LD_PRELOAD"] = ":".join(libraries)
        else:
            environment.pop("LD_PRELOAD", None)
    environment.setdefault("QT_X11_NO_MITSHM", "1")
    environment.setdefault("QT_XCB_NO_MITSHM", "1")
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VTK_SMP_MAX_THREADS"):
        environment[name] = "1"
    environment.setdefault("LP_NUM_THREADS", "1")
    if Path(python).absolute() == installed.absolute():
        runtime = ROOT / ".backends/native-runtime"
        if sys.platform.startswith("linux") and runtime.is_dir():
            environment["DISPLAY"] = forwarded_display(environment.get("DISPLAY", ""))
        libraries = runtime / "lib"
        qt_libs = sorted((installed.parent.parent / "lib").glob("python*/site-packages/PySide6/Qt/lib"))
        paths = ([str(libraries)] if libraries.is_dir() else []) + [str(path) for path in qt_libs]
        acceleration = runtime / "acceleration"
        if (acceleration / "validated.json").is_file() and (acceleration / "lib/libOSMesa.so.8").is_file():
            paths.insert(0, str(acceleration / "lib"))
            environment.setdefault("GALLIUM_DRIVER", "llvmpipe")
        if environment.get("LD_LIBRARY_PATH"):
            paths.append(environment["LD_LIBRARY_PATH"])
        if paths:
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
        if (runtime / "fonts.conf").is_file():
            environment["FONTCONFIG_FILE"] = str(runtime / "fonts.conf")
        if (runtime / "xkb").is_dir():
            environment["XKB_CONFIG_ROOT"] = str(runtime / "xkb")
        if (libraries / "libOSMesa.so.8").is_file():
            # Render locally with Mesa and send ordinary Qt pixels over X11;
            # this also works when the forwarded display has no modern GLX.
            environment.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")
            environment.setdefault("ADSORPTION_VIEWER_PROFILE", "remote")
            environment.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
            environment.setdefault("QT_XCB_GL_INTEGRATION", "none")
        if (runtime / "locale/C.utf8").is_dir():
            environment.update(LOCPATH=str(runtime / "locale"), LC_ALL="C.utf8", LANG="C.utf8")
    return python, environment


def launch_picker(output, *, write=print):
    output = Path(output).expanduser().resolve(strict=True)
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("当前 SSH 会话未连接图形显示（DISPLAY 为空）。请在能够打开 VESTA 的同一终端运行 adsorb，"
                         "或启用 SSH X11 转发后重连；终端浏览和勾选仍可使用。")
    python, environment = viewer_runtime()
    write("打开三维勾选窗口；关闭窗口后返回终端，勾选和备注自动保存。")
    completed = subprocess.run([python, "-B", "-m", "adsorption_support.native_results", "--output", str(output)],
                               env=environment, cwd=ROOT, check=False)
    if completed.returncode:
        raise ValueError(f"三维窗口未正常结束（退出码 {completed.returncode}）。请检查上方图形或依赖信息；终端结果与勾选保留。")
    return completed.returncode


def view_command(argv=None, *, read=input, write=print):
    """Resolve a run from a path or a numbered current-directory task list."""
    import argparse
    parser = argparse.ArgumentParser(prog="adsorb view", description="打开原生三维结果勾选窗口")
    parser.add_argument("directory", nargs="?", default=".", help="任务目录或包含任务的目录")
    args = parser.parse_args(argv)
    root = Path(args.directory).expanduser().resolve(strict=True)
    if not (root / "metadata.json").is_file():
        runs = sorted(path.parent for path in root.glob("*/metadata.json") if (path.parent / "manifest.csv").is_file())
        if not runs:
            raise ValueError("此目录没有可打开的结果。请在任务目录运行 adsorb view，或给出结果路径。")
        if len(runs) > 1:
            for index, path in enumerate(runs, 1):
                write(f"{index}. {path.name}")
            number = int(read("选择结果编号 [1]: ").strip() or "1")
            if not 1 <= number <= len(runs):
                raise ValueError("结果编号超出范围。")
            root = runs[number - 1]
        else:
            root = runs[0]
    return launch_picker(root, write=write)
