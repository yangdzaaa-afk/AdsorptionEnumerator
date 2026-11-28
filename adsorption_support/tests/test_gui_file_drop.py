"""Real Tk/tkdnd callbacks and surface import; run separately from VTK tests."""

from pathlib import Path
import shutil
import time

import pytest

from adsorption_support import gui


def wait_for(root, predicate):
    deadline = time.monotonic() + 10
    while not predicate() and time.monotonic() < deadline:
        root.update()
        time.sleep(.01)
    assert predicate(), "Surface input did not finish"


@pytest.fixture
def native_app(tmp_path, monkeypatch):
    pytest.importorskip("tkinterdnd2")
    try:
        root = gui.tk.Tk()
    except gui.tk.TclError as error:
        pytest.skip(f"No Tk display: {error}")

    class Preview(gui.ttk.Frame):
        def __init__(self, parent, **callbacks):
            super().__init__(parent, height=280, width=320)
            self.path = None
            self.state = {}

        def clear(self, message=""):
            self.path = None

        def load(self, path, **kwargs):
            self.path = Path(path)

        def set_selection(self, groups):
            self.selection = groups

        def get_state(self):
            return self.state

        def close(self):
            pass

    monkeypatch.setattr(gui, "make_embedded_preview", Preview)
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    app = gui.create_app(root, lambda **kwargs: pytest.fail("Drop must not start generation"),
                         dict(gui.DEFAULTS, poscar="", output=str(tmp_path / "outputs")))
    root.update()
    assert app._file_drop is not None
    try:
        yield root, app
        assert not errors
    finally:
        app.close()
        wait_for(root, lambda: app._destroyed)


def native_drop(root, target, *paths):
    """Use tkdnd's native dispatch, including %D and drop-target routing.

    This calls the same Tcl event pipeline used by Cocoa/OLE/XDND after the
    OS delivers file data. It does not emulate a physical Finder mouse drag.
    """
    types = root.tk.call("tkdnd::platform_specific_types", ("DND_Files",))
    root.tk.call("tkdnd::generic::HandleEnter", str(target), "test-source", types, types, ("copy",), 1)
    data = root.tk.call("string", "range", tuple(str(path) for path in paths), 0, "end")
    root.tk.call("tkdnd::generic::SetDroppedData", data)
    x, y = target.winfo_rootx() + 3, target.winfo_rooty() + 3
    action = root.tk.call("tkdnd::generic::HandlePosition", str(target), "test-source", 1, x, y)
    dropped = root.tk.call("tkdnd::generic::HandleDrop", str(target), "test-source", 1, x, y, 0)
    return action, dropped


@pytest.mark.parametrize("name", ["POSCAR", "CONTCAR", "{原始} 表面结构", "surface.xyz"])
def test_native_drop_into_surface_card_reads_content_and_starts_preflight(native_app, tmp_path, name):
    root, app = native_app
    folder = tmp_path / "中文 带空格目录"
    folder.mkdir()
    path = folder / name
    shutil.copy2(Path(gui.__file__).parent / "examples/POSCAR_Cu111", path)
    original = path.read_bytes()
    app.values["surface_region_indices"].set("2,7")
    target = app.surface_drop_zone
    assert root.tk.call("bind", str(target), "<<DropTargetTypes>>")
    assert native_drop(root, target, path) == ("copy", "copy")
    assert app.values["poscar"].get() == str(path)
    assert app.values["surface_region_indices"].get() == ""
    assert str(app.start_button.cget("state")) == "disabled"
    wait_for(root, lambda: app._surface_generation_state()[0] == "ready")
    wait_for(root, lambda: app.input_preview.path is not None)
    assert app._input_display_context["kind"] == "surface"
    assert str(app.start_button.cget("state")) == "normal"
    assert path.read_bytes() == original
    assert not Path(app.values["output"].get()).exists()


def test_native_multiple_files_folder_and_busy_drop_preserve_current_input(native_app, tmp_path):
    root, app = native_app
    first, second = tmp_path / "POSCAR", tmp_path / "CONTCAR"
    first.touch()
    second.touch()
    target = app._entries["poscar"]
    assert native_drop(root, target, first, second) == ("copy", "refuse_drop")
    assert "收到 2 个" in app.status.get()
    assert app.values["poscar"].get() == ""
    assert native_drop(root, target, tmp_path) == ("copy", "refuse_drop")
    assert "文件夹" in app.status.get()
    app.running = True
    assert native_drop(root, target, first) == ("refuse_drop", "refuse_drop")
    app.running = False
    assert app.values["poscar"].get() == ""


def test_native_hover_changes_drop_zone_and_returns_to_idle(native_app):
    root, app = native_app
    target = app.surface_drop_zone
    types = root.tk.call("tkdnd::platform_specific_types", ("DND_Files",))
    root.tk.call("tkdnd::generic::HandleEnter", str(target), "test-source", types, types, ("copy",), 1)
    root.tk.call("tkdnd::generic::SetDroppedData", "")
    root.tk.call("tkdnd::generic::HandlePosition", str(target), "test-source", 1,
                 target.winfo_rootx() + 3, target.winfo_rooty() + 3)
    assert target.cget("style") == "ActiveFileDrop.TLabel"
    assert "松开" in app.file_drop_text.get()
    root.tk.call("tkdnd::generic::HandleLeave")
    assert target.cget("style") == "FileDrop.TLabel"
