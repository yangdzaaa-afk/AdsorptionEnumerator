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
    if (record.get("schema") != "adsorption-xlib-raster-2" or record.get("pixel_cases") != 32
            or record.get("palette_cases") != 272):
        raise ValueError("X11 像素验收记录不匹配")
    if any(
        path.is_symlink() or digest(path) != record[key]
        for path, key in ((library, "binary_sha256"), (source, "source_sha256"))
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
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.verify:
        verify(root)
        return 0
    if not args.display:
        parser.error("需要有效的 X11 显示连接完成无窗口像素验收")
    runtime = root / ".backends/desktop-runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="x11-qualification-", dir=runtime) as directory:
        staging = Path(directory)
        library = staging / "libadsorb-x11.so"
        harness = staging / "pixels"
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
        environment = dict(os.environ, DISPLAY=args.display, ADSORPTION_X11_RASTER="1", ADSORPTION_X11_RASTER_STATS="1")
        tested = subprocess.run(
            [str(harness), str(library)], env=environment, capture_output=True, text=True, encoding="utf-8", timeout=60
        )
        if tested.returncode:
            raise RuntimeError(f"X11 像素验收失败（退出码 {tested.returncode}）：" + tested.stdout + tested.stderr)
        pixels = json.loads(tested.stdout)
        if (pixels.get("pixel_cases") != 32 or pixels.get("palette_cases") != 272
                or "ADSORB_X11 source=" not in tested.stderr or "ADSORB_X11 palette=256" not in tested.stderr):
            raise RuntimeError("没有实际覆盖图像加速路径")
        record = {
            "schema": "adsorption-xlib-raster-2",
            "pixel_cases": 32,
            "palette_cases": 272,
            "source_sha256": digest(root / "native/x11_raster.c"),
            "binary_sha256": digest(library),
            "glibc_symbols": sorted(
                set(item.decode() for item in re.findall(rb"GLIBC_\d+(?:\.\d+)+", library.read_bytes()))
            ),
            "scope": "current GUI PID only; Moba/X automatic; exact 24/32-bit pixels; dense images unchanged",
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
