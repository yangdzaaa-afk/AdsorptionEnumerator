"""Stage the cluster viewer's graphics libraries without replacing container libc.

Run with a host Python (3.8+) after installing requirements-native.txt in
.backends/native-env. No root access or changes to shared applications are used.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CONTAINER_LIBS = {
    "ld-linux-x86-64.so.2", "libc.so.6", "libm.so.6", "libmvec.so.1",
    "libdl.so.2", "libpthread.so.0", "librt.so.1", "libutil.so.1",
    "libresolv.so.2", "libanl.so.1", "libstdc++.so.6", "libgcc_s.so.1",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def needed(path):
    result = subprocess.run(["readelf", "-d", str(path)], check=True, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    return re.findall(r"\(NEEDED\).*\[([^]]+)\]", result.stdout)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--strip-qt-abi-note", action="store_true",
                        help="stage a QtCore copy without its GNU minimum-kernel note; original wheel stays intact")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    site = next((root / ".backends/native-env/lib").glob("python*/site-packages"))
    qt = site / "PySide6/Qt"
    runtime = root / ".backends/native-runtime"
    library = runtime / "lib"
    library.mkdir(parents=True, exist_ok=True)
    # Extra offline packages, such as xcb-util-cursor, are extracted here.
    vendor = runtime / "vendor/lib"
    search = [qt / "lib", site / "vtkmodules", *sorted(site.glob("*.libs")), vendor,
              Path("/public/apps/deepmdkit-cpu/lib"), Path("/usr/lib64"), Path("/lib64")]
    seeds = [qt / "lib" / ("libQt6" + name + ".so.6") for name in ("Core", "Gui", "Widgets", "Test")]
    seeds += [qt / "plugins/platforms" / name for name in ("libqxcb.so", "libqoffscreen.so")]
    seeds += [site / "vtkmodules/libvtkRenderingOpenGL2.so"]
    seeds += [vendor / "libOSMesa.so.8"]
    records, visited, pending, missing = [], set(), list(seeds), set()
    while pending:
        source = pending.pop()
        if source in visited:
            continue
        visited.add(source)
        if not source.is_file():
            missing.add(str(source))
            continue
        if source.parent not in (qt / "lib", site / "vtkmodules", qt / "plugins/platforms"):
            destination = library / source.name
            shutil.copy2(source, destination, follow_symlinks=True)
            records.append({"source": str(source), "file": str(destination.relative_to(runtime)),
                            "sha256": digest(destination)})
        for name in needed(source):
            if name in CONTAINER_LIBS:
                continue
            found = next((directory / name for directory in search if (directory / name).is_file()), None)
            if found is None:
                missing.add(name)
            else:
                pending.append(found)
    if missing:
        raise SystemExit("Missing graphics dependencies: " + ", ".join(sorted(missing)))
    if args.strip_qt_abi_note:
        source = qt / "lib/libQt6Core.so.6"
        destination = library / source.name
        subprocess.run(["objcopy", "--remove-section", ".note.ABI-tag", str(source), str(destination)], check=True)
        records.append({"source": str(source), "source_sha256": digest(source),
                        "file": str(destination.relative_to(runtime)), "sha256": digest(destination),
                        "adaptation": "removed .note.ABI-tag from private copy; verify on target kernel"})
    # VTK uses OSMesa without a display; Qt sends its rendered pixels over X11.
    fonts = runtime / "fonts"
    fonts.mkdir(exist_ok=True)
    for source in (Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/cjkuni-uming/uming.ttc")):
        if source.is_file():
            shutil.copy2(source, fonts / source.name)
    (runtime / "fonts.conf").write_text(
        '<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>'
        '<dir>' + str(fonts) + '</dir><cachedir prefix="xdg">fontconfig</cachedir></fontconfig>', encoding="utf-8")
    xkb = Path("/usr/share/X11/xkb")
    if xkb.is_dir():
        shutil.copytree(xkb, runtime / "xkb", dirs_exist_ok=True)
    # The site's existing CP2K image contains compiled C.utf8 locale data,
    # verified with this container's glibc. Python UTF-8 mode alone cannot
    # provide the native locale required by Qt.
    utf8_locale = Path("/public/apps/cp2k-2023/usr/lib/locale/C.utf8")
    if utf8_locale.is_dir():
        shutil.copytree(utf8_locale, runtime / "locale/C.utf8", dirs_exist_ok=True)
    (runtime / "manifest.json").write_text(json.dumps({"libraries": records,
        "container_provides": sorted(CONTAINER_LIBS)}, indent=2), encoding="utf-8")
    print("Staged {} graphics libraries in {}".format(len(records), runtime))


if __name__ == "__main__":
    main()
