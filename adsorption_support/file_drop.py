"""Native file drop registration on the existing Tk interpreter."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import url2pathname
import tkinter as tk


def dropped_file(tcl, data):
    """Decode one native file-list item, preserving spaces, braces and Unicode."""
    try:
        files = tcl.splitlist(data)
    except tk.TclError as error:
        raise ValueError("未能识别拖入的文件，请重新拖入一个本地结构文件。") from error
    if len(files) != 1:
        raise ValueError(f"请每次拖入一个结构文件；本次收到 {len(files)} 个。")
    raw = str(files[0])
    if raw.lower().startswith("file:"):
        uri = urlsplit(raw)
        if uri.netloc not in {"", "localhost"}:
            raise ValueError("请拖入本机文件。")
        raw = url2pathname(uri.path)
        # url2pathname performs percent-decoding on POSIX and Windows.
    elif "://" in raw:
        raise ValueError("请拖入本地文件，不能使用网页链接。")
    try:
        path = Path(raw).expanduser()
        if path.is_dir():
            raise ValueError("拖入的是文件夹；请拖入其中的 POSCAR 或 CONTCAR 文件。")
        if not path.is_file():
            raise ValueError("找不到拖入的本地文件，请确认它仍然存在。")
        return path.resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError("无法读取拖入的文件路径，请重新选择文件。") from error


def register_file_targets(root, targets, on_drop, *, can_accept, on_hover=None):
    """Load tkdnd and register actual OS targets, including each card's children.

    ``targets`` contains input cards and their destination fields. Every
    child is registered so dropping onto the label, entry or button behaves
    alike. Callback results are native actions, not Tk's ordinary event-binding
    ``break`` token. The existing Tk root only owns the Tcl interpreter.
    """
    from tkinterdnd2 import DND_FILES, TkinterDnD

    version = TkinterDnD.require(root)
    registered = []
    seen = set()

    def descendants(widget):
        yield widget
        for child in widget.winfo_children():
            yield from descendants(child)

    def enter(event, field):
        if not can_accept():
            return "refuse_drop"
        if on_hover is not None:
            on_hover(field, True)
        return "copy"

    def leave(event, field):
        if on_hover is not None:
            on_hover(field, False)

    def drop(event, field):
        leave(event, field)
        if not can_accept():
            return "refuse_drop"
        return on_drop(SimpleNamespace(data=event.data, widget=event.widget), field=field)

    try:
        for parent, field in targets:
            for widget in descendants(parent):
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<DropEnter>>", lambda event, f=field: enter(event, f))
                widget.dnd_bind("<<DropPosition>>", lambda event, f=field: "copy" if can_accept() else "refuse_drop")
                widget.dnd_bind("<<DropLeave>>", lambda event, f=field: leave(event, f))
                widget.dnd_bind("<<Drop>>", lambda event, f=field: drop(event, f))
                if str(widget) not in seen:
                    seen.add(str(widget))
                    registered.append(widget)
    except (tk.TclError, RuntimeError):
        for widget in registered:
            try:
                widget.drop_target_unregister()
            except tk.TclError:
                pass
        raise
    return {"version": str(version), "widgets": registered}
