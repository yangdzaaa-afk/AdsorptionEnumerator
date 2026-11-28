"""Isolated native-render benchmarks; report timings without machine-specific limits.

Run ``python -m pytest -s test_viewer_performance.py`` for readable timings.
Each parameter gets its own process and temporary working directory, bounded
by a timeout. The benchmark includes GPU readback and the pixel copy used by
the native canvas, while importing no Qt widgets or opening a UI window.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import zlib

import pytest


_MARKER = "VIEWER_BENCHMARK_JSON="
_TIMEOUT_SECONDS = 60


def synthetic_scene(atom_count):
    """Two explicit Cu layers plus CO2; every atom initially occupies a top layer."""
    import numpy as np

    substrate_count = atom_count - 3
    per_layer = math.ceil(substrate_count / 2)
    side = math.ceil(math.sqrt(per_layer))
    coords = []
    for index in range(substrate_count):
        local = index % per_layer
        coords.append([(local % side) * 2.55, (local // side) * 2.55, (index // per_layer) * 2.1])
    center = (side - 1) * 2.55 / 2
    coords.extend([[center - 1.16, center, 5.2], [center, center, 5.2], [center + 1.16, center, 5.2]])
    return {
        "coords": coords,
        "symbols": ["Cu"] * substrate_count + ["O", "C", "O"],
        "adsorbate_indices": list(range(substrate_count, atom_count)),
        "anchor_indices": [substrate_count + 1],
        "bonds": [
            {"i": substrate_count, "j": substrate_count + 1, "order": 2.0, "source": "provided"},
            {"i": substrate_count + 1, "j": substrate_count + 2, "order": 2.0, "source": "provided"},
        ],
        "bond_source": "provided",
        "contacts": [],
        "cell": np.diag([side * 2.55 + 2, side * 2.55 + 2, 20]).tolist(),
        "normal": [0, 0, 1],
        "radii": [1.32] * substrate_count + [0.66, 0.76, 0.66],
        "colors": ["#C88033"] * substrate_count + ["#FF0D0D", "#909090", "#FF0D0D"],
    }


def _maximum_rss_mb():
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024**2 if sys.platform == "darwin" else 1024)
    except ImportError:
        return None


def benchmark_renderer(atom_count, frames=5):
    """Measure two 5-frame camera sequences and include native-canvas readback."""
    import numpy as np
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkRenderingCore import vtkRenderWindow, vtkWindowToImageFilter

    from adsorption_support.viewer import MolecularRenderer

    scene = synthetic_scene(atom_count)
    window = vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetSize(600, 450)
    started = time.perf_counter()
    drawing = MolecularRenderer(scene, window)
    build_ms = (time.perf_counter() - started) * 1000
    drawing.focus("whole")
    results = {
        "atom_count": atom_count,
        "visible_atom_count": len(drawing.visible_indices),
        "visible_substrate_count": sum(i not in drawing.adsorbate for i in drawing.visible_indices),
        "actor_count": drawing.renderer.GetActors().GetNumberOfItems(),
        "view_prop_count": drawing.renderer.GetViewProps().GetNumberOfItems(),
        "mapper_type": drawing.atom_actor.GetMapper().GetClassName(),
        "glyph_instancing": bool(drawing.atom_actor.GetMapper().IsA("vtkGlyph3DMapper")),
        "build_ms": build_ms,
        "render_window": window.GetClassName(),
        "machine": platform.machine(),
        "phases": {},
    }
    try:
        for phase, interacting, size in (
            ("interactive", True, (600, 450)),
            ("rest_quality", False, (1200, 900)),
        ):
            drawing.set_interaction_quality(interacting)
            window.SetSize(*size)
            started = time.perf_counter()
            window.Render()
            first_frame_ms = (time.perf_counter() - started) * 1000
            capture = vtkWindowToImageFilter()
            capture.SetInput(window)
            capture.SetInputBufferTypeToRGB()
            capture.ReadFrontBufferOff()
            capture.ShouldRerenderOff()
            frame_ms = []
            render_ms = []
            checksums = []
            camera = drawing.renderer.GetActiveCamera()
            for _ in range(frames):
                started = time.perf_counter()
                camera.Azimuth(4.0)
                camera.Elevation(0.8)
                camera.OrthogonalizeViewUp()
                drawing.renderer.ResetCameraClippingRange()
                window.Render()
                render_finished = time.perf_counter()
                capture.Modified()
                capture.Update()
                image = capture.GetOutput()
                width, height, _ = image.GetDimensions()
                pixels = vtk_to_numpy(image.GetPointData().GetScalars())
                pixels = pixels.reshape(height, width, 3)[::-1].copy()
                copied = time.perf_counter()
                render_ms.append((render_finished - started) * 1000)
                frame_ms.append((copied - started) * 1000)
                checksums.append(zlib.crc32(pixels))
                if pixels.shape != (size[1], size[0], 3) or not np.isfinite(pixels).all():
                    raise AssertionError("offscreen renderer returned invalid native-canvas pixels")
            results["phases"][phase] = {
                "size": list(size),
                "frames": frames,
                "first_frame_ms": first_frame_ms,
                "frame_ms": frame_ms,
                "median_frame_ms": statistics.median(frame_ms),
                "max_frame_ms": max(frame_ms),
                "median_render_ms": statistics.median(render_ms),
                "median_fps": 1000 / statistics.median(frame_ms),
                "distinct_frame_checksums": len(set(checksums)),
                "sphere_theta_resolution": drawing.sphere_source.GetThetaResolution(),
                "sphere_phi_resolution": drawing.sphere_source.GetPhiResolution(),
                "ssao_enabled": bool(drawing.renderer.GetUseSSAO()),
            }
        results["peak_rss_mb"] = _maximum_rss_mb()
        return results
    finally:
        window.Finalize()


def run_isolated_benchmark(atom_count, frames=5):
    package_root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(package_root), environment.get("PYTHONPATH", "")]
    )
    with tempfile.TemporaryDirectory(prefix="adsorption-viewer-benchmark-") as directory:
        process = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "--atoms", str(atom_count), "--frames", str(frames)],
            cwd=directory,
            env=environment,
            text=True,
            capture_output=True,
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    if process.returncode:
        raise AssertionError(
            f"isolated viewer benchmark failed ({process.returncode})\n"
            f"stdout:\n{process.stdout[-3000:]}\nstderr:\n{process.stderr[-3000:]}"
        )
    records = [line.removeprefix(_MARKER) for line in process.stdout.splitlines() if line.startswith(_MARKER)]
    if len(records) != 1:
        raise AssertionError(f"isolated benchmark did not return one result: {process.stdout[-3000:]}")
    return json.loads(records[0])


@pytest.mark.skipif(importlib.util.find_spec("vtkmodules") is None, reason="VTK is not installed")
@pytest.mark.parametrize("atom_count", [50, 500, 2000, 4000])
def test_offscreen_camera_sequence_reports_timings_and_keeps_actor_count_bounded(atom_count):
    result = run_isolated_benchmark(atom_count)
    print(_MARKER + json.dumps(result, sort_keys=True))
    assert result["atom_count"] == atom_count
    assert result["glyph_instancing"]
    # These bound architecture/resource growth, not hardware-dependent speed.
    assert result["actor_count"] <= 32
    assert result["visible_substrate_count"] <= 2000
    assert result["visible_atom_count"] >= 3
    for measurements in result["phases"].values():
        assert measurements["frames"] == 5
        assert len(measurements["frame_ms"]) == 5
        assert all(math.isfinite(value) and value > 0 for value in measurements["frame_ms"])
        assert measurements["distinct_frame_checksums"] > 1
    assert result["phases"]["interactive"]["ssao_enabled"] is False
    assert result["phases"]["interactive"]["sphere_theta_resolution"] <= 16
    assert result["phases"]["rest_quality"]["sphere_theta_resolution"] >= 24


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--atoms", type=int, default=50)
    parser.add_argument("--frames", type=int, default=5)
    arguments = parser.parse_args()
    if not arguments.worker:
        parser.error("use --worker for one measurement, or run this file with pytest -s")
    print(_MARKER + json.dumps(benchmark_renderer(arguments.atoms, arguments.frames)), flush=True)
