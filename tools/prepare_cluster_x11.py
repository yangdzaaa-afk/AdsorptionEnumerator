"""Build and qualify the optional, GUI-only Tk/Xlib transport in this project."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    runtime = root / ".backends/desktop-runtime"
    record = json.loads((runtime / "x11-raster.json").read_text(encoding="utf-8"))
    library = runtime / "lib/libadsorb-x11.so"
    source = root / "native/x11_raster.c"
    if (record.get("schema") != "adsorption-xlib-raster-3" or record.get("pixel_cases") != 32
            or record.get("palette_cases") != 272 or record.get("tk_cases") != 18):
        raise ValueError("X11 像素验收记录不匹配")
    if any(
        path.is_symlink() or digest(path) != record[key]
        for path, key in ((library, "binary_sha256"), (source, "source_sha256"),
                          (root / "native/tk_errors.c", "tk_probe_sha256"))
    ):
        raise ValueError("X11 图像传输源文件或运行库校验失败")
    header = library.read_bytes()[:20]
    if header[:6] != b"\x7fELF\x02\x01" or int.from_bytes(header[18:20], "little") != 62:
        raise ValueError("X11 图像运行库不是 Linux x86_64 ELF")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--display", default=os.environ.get("DISPLAY"))
    parser.add_argument("--cc", default=os.environ.get("CC", "cc"))
    parser.add_argument("--tk-include", type=Path, help="包含公开 tk.h 和 tcl.h 的目录")
    parser.add_argument("--tk-runtime", type=Path, help="可选的既有 Tk 8.6 私有运行目录")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.verify:
        verify(root)
        return 0
    if not args.display:
        parser.error("需要有效的 X11 显示连接完成无窗口像素验收")
    includes = [args.tk_include] if args.tk_include else [Path(p) for p in (
        "/usr/include/tcl8.6", "/usr/include/tcl", "/public/apps/anaconda3/include")]
    include = next((path for path in includes if (path / "tk.h").is_file() and (path / "tcl.h").is_file()), None)
    if include is None:
        parser.error("需要 Tk 8.6 的公开开发头文件；可使用 --tk-include 指定既有目录")
    runtime = root / ".backends/desktop-runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="x11-qualification-", dir=runtime) as directory:
        staging = Path(directory)
        library = staging / "libadsorb-x11.so"
        harness = staging / "pixels"
        tk_harness = staging / "tk-errors"
        flags = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"]
        subprocess.run(
            [
                args.cc,
                *flags,
                "-shared",
                "-fPIC",
                str(root / "native/x11_raster.c"),
                "-o",
                str(library),
                "-ldl",
                "-pthread",
            ],
            check=True,
        )
        subprocess.run(
            [args.cc, *flags, str(root / "native/x11_raster_pixels.c"), "-o", str(harness), "-lX11", "-ldl"], check=True
        )
        subprocess.run(
            [args.cc, *flags, "-I" + str(include), str(root / "native/tk_errors.c"), "-o", str(tk_harness), "-lX11", "-ldl"],
            check=True,
        )
        environment = dict(os.environ, DISPLAY=args.display, ADSORPTION_X11_RASTER="1", ADSORPTION_X11_RASTER_STATS="1")
        tk_runtime = args.tk_runtime or runtime
        if (tk_runtime / "lib/libtk8.6.so").is_file():
            libraries = [str(tk_runtime / "lib")]
            graphics = tk_runtime.parent / "native-runtime"
            if (graphics / "lib").is_dir():
                libraries.append(str(graphics / "lib"))
            if environment.get("LD_LIBRARY_PATH"):
                libraries.append(environment["LD_LIBRARY_PATH"])
            environment.update(LD_LIBRARY_PATH=os.pathsep.join(libraries), TCL_LIBRARY=str(tk_runtime / "lib/tcl8.6"),
                               TK_LIBRARY=str(tk_runtime / "lib/tk8.6"))
            if (graphics / "fonts.conf").is_file():
                environment["FONTCONFIG_FILE"] = str(graphics / "fonts.conf")
        tested = subprocess.run(
            [str(harness), str(library)], env=environment, capture_output=True, text=True, encoding="utf-8", timeout=60
        )
        if tested.returncode:
            raise RuntimeError(f"X11 像素验收失败（退出码 {tested.returncode}）：" + tested.stdout + tested.stderr)
        pixels = json.loads(tested.stdout)
        if (pixels.get("pixel_cases") != 32 or pixels.get("palette_cases") != 272
                or "ADSORB_X11 source=" not in tested.stderr or "ADSORB_X11 palette=256" not in tested.stderr):
            raise RuntimeError("没有实际覆盖图像加速路径")
        preload = str(library) + (":" + environment["LD_PRELOAD"] if environment.get("LD_PRELOAD") else "")
        tk_environment = dict(environment, LD_PRELOAD=preload)
        tk_cases = 0
        for mode in ("enabled", "disabled", "nonowner"):
            tested_tk = subprocess.run([str(tk_harness), mode], env=tk_environment, capture_output=True,
                                       text=True, encoding="utf-8", timeout=60)
            if tested_tk.returncode:
                raise RuntimeError(f"Tk 同步验收失败（{mode}）：" + tested_tk.stdout + tested_tk.stderr)
            checked = json.loads(tested_tk.stdout)
            if (checked.get("tk_cases") != 6 or checked.get("errors_caught") != 2
                    or checked.get("enabled") != (mode == "enabled")
                    or (mode == "enabled" and "deferred-empty-handler-sync" not in tested_tk.stderr)):
                raise RuntimeError("Tk 同步验收未覆盖预期路径")
            tk_cases += checked["tk_cases"]
        record = {
            "schema": "adsorption-xlib-raster-3",
            "pixel_cases": 32,
            "palette_cases": 272,
            "tk_cases": tk_cases,
            "tk_probe_sha256": digest(root / "native/tk_errors.c"),
            "source_sha256": digest(root / "native/x11_raster.c"),
            "binary_sha256": digest(library),
            "glibc_symbols": sorted(
                set(item.decode() for item in re.findall(rb"GLIBC_\d+(?:\.\d+)+", library.read_bytes()))
            ),
            "scope": "current GUI PID only; Moba/X automatic; exact pixels; only empty Tk request intervals defer GC sync",
        }
        (runtime / "lib").mkdir(exist_ok=True)
        os.replace(library, runtime / "lib/libadsorb-x11.so")
        manifest = runtime / "x11-raster.json"
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(temporary, manifest)
    verify(root)
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
