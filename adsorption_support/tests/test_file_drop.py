"""Native file-list decoding and registration contracts without a Tk window."""

from types import SimpleNamespace
from unittest.mock import Mock
import tkinter as tk

import pytest

from adsorption_support.file_drop import dropped_file, register_file_targets
from adsorption_support import gui


@pytest.fixture
def tcl():
    return tk.Tcl()


def file_list(tcl, *paths):
    return tcl.call("string", "range", tuple(str(path) for path in paths), 0, "end")


@pytest.mark.parametrize("name", ["POSCAR", "CONTCAR", "表面结构", "{原始} 表面.vasp", "有 空格[1];$特殊结构"])
def test_drop_decodes_exact_single_filename(tcl, tmp_path, name):
    path = tmp_path / name
    path.write_text("structure", encoding="utf-8")
    assert dropped_file(tcl, file_list(tcl, path)) == path.resolve()


def test_local_file_url_is_decoded_once(tcl, tmp_path):
    path = tmp_path / "中文 空格 %20 结构"
    path.write_text("structure", encoding="utf-8")
    assert dropped_file(tcl, file_list(tcl, path.as_uri())) == path.resolve()


def test_multiple_files_and_folders_have_specific_errors(tcl, tmp_path):
    first, second = tmp_path / "POSCAR", tmp_path / "CONTCAR"
    first.touch()
    second.touch()
    with pytest.raises(ValueError, match="收到 2 个"):
        dropped_file(tcl, file_list(tcl, first, second))
    with pytest.raises(ValueError, match="文件夹"):
        dropped_file(tcl, file_list(tcl, tmp_path))
    with pytest.raises(ValueError, match="找不到"):
        dropped_file(tcl, file_list(tcl, tmp_path / "missing"))


def test_failed_drop_does_not_replace_existing_input(tcl, tmp_path):
    app = SimpleNamespace(root=SimpleNamespace(tk=tcl), _can_accept_drop=lambda: True,
                          values={"poscar": Mock()}, status=Mock())
    assert gui.AdsorptionApp._drop_files(app, SimpleNamespace(data=file_list(tcl, tmp_path)), field="poscar") == "refuse_drop"
    app.values["poscar"].set.assert_not_called()
    assert "文件夹" in app.status.set.call_args.args[0]


def test_surface_target_uses_content_independently_of_extension(tcl, tmp_path):
    path = tmp_path / "surface.xyz"
    path.write_text("valid POSCAR may have a custom extension", encoding="utf-8")
    app = SimpleNamespace(root=SimpleNamespace(tk=tcl), _can_accept_drop=lambda: True,
                          values={"poscar": Mock(), "adsorbate": Mock()}, status=Mock(),
                          notebook=Mock(), basic_tab="basic")
    assert gui.AdsorptionApp._drop_files(app, SimpleNamespace(data=file_list(tcl, path)), field="poscar") == "copy"
    app.values["poscar"].set.assert_called_once_with(str(path))
    app.values["adsorbate"].set.assert_not_called()


def test_busy_tasks_refuse_drop_before_reading_or_changing_input():
    app = SimpleNamespace(_can_accept_drop=lambda: False, values=Mock())
    assert gui.AdsorptionApp._drop_files(app, SimpleNamespace(data="unused"), field="poscar") == "refuse_drop"
    app.values.assert_not_called()


def test_native_registration_routes_children_and_uses_copy_action(monkeypatch):
    from tkinterdnd2 import TkinterDnD

    monkeypatch.setattr(TkinterDnD, "require", Mock(return_value="2.10.3"))
    root = Mock()
    card, child = Mock(), Mock()
    card.winfo_children.return_value = [child]
    child.winfo_children.return_value = []
    callbacks = {}
    child.dnd_bind.side_effect = lambda name, callback: callbacks.update({name: callback})
    accept = [True]
    on_drop, hover = Mock(return_value="copy"), Mock()
    register_file_targets(root, [(card, "poscar")], on_drop,
                          can_accept=lambda: accept[0], on_hover=hover)
    root.winfo_children.assert_not_called()
    child.drop_target_register.assert_called_once_with("DND_Files")
    event = SimpleNamespace(data="file-list", widget=child)
    assert callbacks["<<DropEnter>>"](event) == "copy"
    hover.assert_called_with("poscar", True)
    assert callbacks["<<Drop>>"](event) == "copy"
    assert on_drop.call_args.kwargs == {"field": "poscar"}
    accept[0] = False
    assert callbacks["<<DropPosition>>"](event) == "refuse_drop"
    assert callbacks["<<Drop>>"](event) == "refuse_drop"
    assert on_drop.call_count == 1
