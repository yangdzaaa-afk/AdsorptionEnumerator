"""Native Xlib qualification runs without importing either Tk or VTK."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux Xlib transport")
def test_native_transport_preserves_real_pixels_and_qualifies_binary(tmp_path):
    if not os.environ.get("DISPLAY") or not shutil.which("cc"):
        pytest.skip("requires X11 display and C compiler")
    (tmp_path / "native").mkdir()
    for name in ("x11_raster.c", "x11_raster_pixels.c", "tk_errors.c"):
        shutil.copyfile(ROOT / "native" / name, tmp_path / "native" / name)
    command = [sys.executable, str(ROOT / "tools/prepare_cluster_x11.py"), "--root", str(tmp_path)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["pixel_cases"] == 32
    assert json.loads(result.stdout)["palette_cases"] == 272
    assert json.loads(result.stdout)["tk_cases"] == 15
    assert subprocess.run([*command, "--verify"], capture_output=True, timeout=10).returncode == 0
    # The loader itself must not pull Xlib into unrelated Python subprocesses.
    library = tmp_path / ".backends/desktop-runtime/lib/libadsorb-x11.so"
    smoke = subprocess.run([sys.executable, "-c", "print('loaded')"],
                           env=dict(os.environ, LD_PRELOAD=str(library)), capture_output=True, timeout=10)
    assert smoke.returncode == 0 and smoke.stdout.strip() == b"loaded", smoke.stderr
    library.write_bytes(library.read_bytes() + b"tampered")
    assert subprocess.run([*command, "--verify"], capture_output=True, timeout=10).returncode != 0


def test_verifier_rejects_unqualified_or_wrong_platform_runtime(tmp_path):
    spec = importlib.util.spec_from_file_location("prepare_cluster_x11", ROOT / "tools/prepare_cluster_x11.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    runtime = tmp_path / ".backends/desktop-runtime"
    (runtime / "lib").mkdir(parents=True)
    (tmp_path / "native").mkdir()
    source = tmp_path / "native/x11_raster.c"
    source.write_text("source", encoding="utf-8")
    probe = tmp_path / "native/tk_errors.c"
    probe.write_text("probe", encoding="utf-8")
    library = runtime / "lib/libadsorb-x11.so"
    library.write_bytes(b"not-elf")
    record = {"schema": "adsorption-xlib-raster-3", "pixel_cases": 32, "palette_cases": 272, "tk_cases": 15,
              "tk_probe_sha256": helper.digest(probe),
              "source_sha256": helper.digest(source), "binary_sha256": helper.digest(library)}
    manifest = runtime / "x11-raster.json"
    manifest.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="ELF"):
        helper.verify(tmp_path)
    record["pixel_cases"] = 0
    manifest.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="像素"):
        helper.verify(tmp_path)
