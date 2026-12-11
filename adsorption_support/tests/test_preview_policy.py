"""The SSH preview budget preserves aspect ratio and local rendering quality."""

import pytest
from types import SimpleNamespace
from unittest.mock import Mock

from adsorption_support import preview_worker


@pytest.mark.parametrize("size", [(1600, 1200), (1100, 460), (300, 800), (280, 210)])
@pytest.mark.parametrize("interacting", [False, True])
def test_remote_preview_bounds_preserve_the_requested_aspect_ratio(size, interacting):
    result = preview_worker._bounded_size(size, interacting, remote=True)
    maximum = (400, 300) if interacting else (720, 540)
    assert result[0] <= maximum[0] and result[1] <= maximum[1]
    assert result[0] / result[1] == pytest.approx(size[0] / size[1], rel=0.005)


def test_local_viewport_budget_is_retained():
    assert preview_worker._bounded_size((1600, 1200), remote=False) == (1600, 1200)
    assert preview_worker._bounded_size((1600, 1200), True, remote=False) == (650, 488)
    assert preview_worker._bounded_size((280, 110), remote=False) == (280, 110)


@pytest.mark.parametrize("render_size", [(720, 540), (400, 300)])
def test_pan_distance_does_not_depend_on_temporary_render_resolution(render_size):
    camera = SimpleNamespace(
        GetDirectionOfProjection=lambda: (0., 0., -1.),
        GetViewUp=lambda: (0., 1., 0.),
        GetParallelProjection=lambda: True,
        GetParallelScale=lambda: 10,
        GetPosition=lambda: (0, 0, 10),
        GetFocalPoint=lambda: (0, 0, 0),
        SetPosition=Mock(),
        SetFocalPoint=Mock(),
    )
    drawing = SimpleNamespace(
        window=SimpleNamespace(GetSize=lambda: render_size),
        renderer=SimpleNamespace(GetActiveCamera=lambda: camera, ResetCameraClippingRange=Mock()),
    )
    preview_worker._apply_camera_command(drawing, {"op": "pan", "dx": 72, "dy": 54}, (720, 540))
    assert camera.SetPosition.call_args.args == pytest.approx((-8 / 3, 2, 10))
    assert camera.SetFocalPoint.call_args.args == pytest.approx((-8 / 3, 2, 0))


@pytest.mark.parametrize("display", ["localhost:35.0", "127.0.0.1:35.0", "[::1]:35.0"])
def test_forwarded_linux_display_uses_remote_preview(monkeypatch, display):
    monkeypatch.setattr(preview_worker.sys, "platform", "linux")
    monkeypatch.delenv("ADSORPTION_VIEWER_PROFILE", raising=False)
    monkeypatch.setenv("DISPLAY", display)
    assert preview_worker.remote_preview()
    monkeypatch.setenv("ADSORPTION_VIEWER_PROFILE", "local")
    assert not preview_worker.remote_preview()
