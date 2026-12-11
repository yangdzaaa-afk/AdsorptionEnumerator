"""The optional window never makes graphics a terminal dependency."""

from types import SimpleNamespace
from contextlib import nullcontext

import pytest

from adsorption_support import native_launcher
from adsorption_support.result_selection import save_browser_state
from adsorption_support.terminal_results import ResultBrowser
from adsorption_support.tests.test_result_selection import make_run


def test_missing_display_keeps_terminal_and_source_intact(tmp_path, monkeypatch):
    root, _ = make_run(tmp_path)
    monkeypatch.setattr(native_launcher.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(ValueError, match="VESTA"):
        native_launcher.launch_picker(root)


def test_native_launch_keeps_virtualenv_path_and_x11_environment(tmp_path, monkeypatch):
    root, _ = make_run(tmp_path)
    project = tmp_path / "project"
    qt_lib = project / ".backends/native-env/lib/python3.12/site-packages/PySide6/Qt/lib"
    native_libs = project / ".backends/native-runtime/lib"
    qt_lib.mkdir(parents=True)
    native_libs.mkdir(parents=True)
    (native_libs / "libOSMesa.so.8").touch()
    (native_libs.parent / "fonts.conf").touch()
    acceleration = native_libs.parent / "acceleration"
    (acceleration / "lib").mkdir(parents=True)
    (acceleration / "lib/libOSMesa.so.8").touch()
    (acceleration / "validated.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(native_launcher, "ROOT", project)
    monkeypatch.setattr(native_launcher.sys, "platform", "linux")
    monkeypatch.setattr(native_launcher.socket, "create_connection", lambda *a, **kw: nullcontext())
    interpreter = str(project / ".backends/native-env/bin/python")
    monkeypatch.setenv("ADSORPTION_VIEWER_PYTHON", interpreter)
    monkeypatch.setenv("DISPLAY", "localhost:10.0")
    monkeypatch.setenv("XAUTHORITY", "/home/user/.Xauthority")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")
    calls = []
    monkeypatch.setattr(native_launcher.subprocess, "run", lambda *args, **kwargs:
                        calls.append((args, kwargs)) or SimpleNamespace(returncode=0))
    assert native_launcher.launch_picker(root, write=lambda _: None) == 0
    argv = calls[0][0][0]
    assert argv[0] == interpreter and argv[-1] == str(root.resolve())
    assert calls[0][1]["env"]["DISPLAY"] == "127.0.0.1:10.0"
    assert native_launcher.os.environ["DISPLAY"] == "localhost:10.0"
    assert calls[0][1]["env"]["XAUTHORITY"] == "/home/user/.Xauthority"
    library_path = calls[0][1]["env"]["LD_LIBRARY_PATH"].split(native_launcher.os.pathsep)
    assert library_path == [str(acceleration / "lib"), str(native_libs), str(qt_lib), "/existing/lib"]
    assert calls[0][1]["env"]["GALLIUM_DRIVER"] == "llvmpipe"
    assert calls[0][1]["env"]["VTK_DEFAULT_OPENGL_WINDOW"] == "vtkOSOpenGLRenderWindow"
    assert calls[0][1]["env"]["ADSORPTION_VIEWER_PROFILE"] == "remote"
    assert calls[0][1]["env"]["FONTCONFIG_FILE"] == str(native_libs.parent / "fonts.conf")


def test_forwarded_display_supports_ipv6_only_sshd_and_keeps_cookie(monkeypatch):
    calls = []
    def connect(address, **kwargs):
        calls.append(address)
        if address[0] == "127.0.0.1":
            raise ConnectionRefusedError()
        return nullcontext()
    monkeypatch.setattr(native_launcher.socket, "create_connection", connect)
    assert native_launcher.forwarded_display("localhost:28.0") == "[::1]:28.0"
    assert calls == [("127.0.0.1", 6028), ("::1", 6028)]


def test_unavailable_forwarded_display_still_avoids_broken_hostname_lookup(monkeypatch):
    def refused(*args, **kwargs):
        raise ConnectionRefusedError()
    monkeypatch.setattr(native_launcher.socket, "create_connection", refused)
    assert native_launcher.forwarded_display("localhost:28") == "127.0.0.1:28"


@pytest.mark.parametrize("display", [":1", "127.0.0.1:28.0", "[::1]:28.0", "other-host:1", "localhost:99999"])
def test_other_displays_are_kept_without_network_probe(display, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("unrelated display must not be probed")
    monkeypatch.setattr(native_launcher.socket, "create_connection", unexpected)
    assert native_launcher.forwarded_display(display) == display


def test_custom_interpreter_uses_its_own_graphics_libraries(tmp_path, monkeypatch):
    root, _ = make_run(tmp_path)
    monkeypatch.setenv("ADSORPTION_VIEWER_PYTHON", str(tmp_path / "custom/bin/python"))
    monkeypatch.setenv("DISPLAY", "localhost:10.0")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/custom/lib")
    calls = []
    monkeypatch.setattr(native_launcher.subprocess, "run", lambda *a, **kw:
                        calls.append(kw) or SimpleNamespace(returncode=0))
    native_launcher.launch_picker(root, write=lambda _: None)
    assert calls[0]["env"]["LD_LIBRARY_PATH"] == "/custom/lib"


@pytest.mark.parametrize("other", ["", "/other/lib.so"])
def test_renderer_drops_only_the_tk_transport_and_its_process_owner(monkeypatch, other):
    # Exercise POSIX ELF loader tokens on every host, including Windows CI.
    monkeypatch.setattr(native_launcher, "ROOT", native_launcher.Path("/project"))
    raster = str(native_launcher.ROOT / ".backends/desktop-runtime/lib/libadsorb-x11.so")
    monkeypatch.setenv("LD_PRELOAD", f"{raster}:{other}")
    monkeypatch.setenv("ADSORPTION_X11_GUI_PID", "123")
    _, environment = native_launcher.viewer_runtime()
    assert environment.get("LD_PRELOAD", "") == other
    assert "ADSORPTION_X11_GUI_PID" not in environment
    assert environment["QT_XCB_NO_MITSHM"] == "1"
    assert native_launcher.os.environ["LD_PRELOAD"] == f"{raster}:{other}"


def test_viewer_keeps_explicit_mesa_thread_setting(monkeypatch):
    monkeypatch.setenv("LP_NUM_THREADS", "0")
    _, environment = native_launcher.viewer_runtime()
    assert environment["LP_NUM_THREADS"] == "0"


def test_returning_from_native_window_restores_shared_checks_and_notes(tmp_path, monkeypatch):
    root, rows = make_run(tmp_path)
    browser = ResultBrowser(root, write=lambda _: None)
    def pick(output, **kwargs):
        save_browser_state(output, [rows[1]["file"]], rows[1]["file"], notes={rows[1]["file"]: "从三维窗口勾选"})
    monkeypatch.setattr(native_launcher, "launch_picker", pick)
    browser.command("v")
    assert browser.checked == {rows[1]["file"]}
    assert browser.current == rows[1]["file"]
    assert browser.notes[rows[1]["file"]] == "从三维窗口勾选"


def test_view_command_selects_task_beneath_current_directory(tmp_path, monkeypatch):
    root, _ = make_run(tmp_path)
    opened = []
    monkeypatch.setattr(native_launcher, "launch_picker", lambda output, **kwargs: opened.append(output) or 0)
    assert native_launcher.view_command([str(root.parent)]) == 0
    assert opened == [root]
