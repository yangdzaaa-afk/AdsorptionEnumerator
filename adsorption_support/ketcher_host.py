"""Inline web component on the Tk main thread. No new window or event loop."""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading


def prepare_webview(cache):
    """Compile the small system-WebKit adapter off the GUI thread."""
    from .bundle_runtime import native_editor
    bundled = native_editor()
    if bundled is not None:
        return bundled
    if sys.platform != "darwin":
        raise RuntimeError("当前平台尚未配置内嵌绘图宿主。可通过右侧文本或分子文件输入，再检查三维。")
    compiler = shutil.which("clang")
    if not compiler:
        raise RuntimeError("内嵌绘图需要本机 Apple Command Line Tools。")
    source = Path(__file__).resolve().parent.parent / "native" / "ketcher_webview.m"
    key = hashlib.sha256(source.read_bytes() + platform.machine().encode()).hexdigest()[:16]
    target = Path(cache).parent / ("inline-webkit-" + key)
    target.mkdir(parents=True, exist_ok=True)
    library = target / "editor.dylib"
    if not library.is_file():
        with tempfile.TemporaryDirectory(prefix="compile-", dir=target) as folder:
            output = Path(folder) / "editor.dylib"
            result = subprocess.run([compiler, "-dynamiclib", "-fobjc-arc", "-framework", "Cocoa",
                "-framework", "WebKit", "-mmacosx-version-min=12.0", str(source), "-o", str(output)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            if result.returncode:
                raise RuntimeError("本机内嵌绘图适配器未能编译。请检查 Apple Command Line Tools 后重试。")
            output.replace(library)
    return library


class InlineWebView:
    def __init__(self, host, library, url):
        self._main()
        import _tkinter
        self.host = host
        self.root = host.winfo_toplevel()
        self.requested = True
        self.closed = False
        self._layout_timer = None
        self.library = ctypes.CDLL(str(library))
        self.library.ae_web_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.library.ae_web_create.restype = ctypes.c_void_p
        self.library.ae_web_frame.argtypes = [ctypes.c_void_p, *([ctypes.c_double] * 4), ctypes.c_int]
        for name in ("ae_web_destroy", "ae_web_focus"):
            getattr(self.library, name).argtypes = [ctypes.c_void_p]
        for name in ("ae_web_eval", "ae_web_snapshot"):
            getattr(self.library, name).argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        tk = ctypes.CDLL(_tkinter.__file__)
        control = tk.TkMacOSXGetRootControl
        control.argtypes, control.restype = [ctypes.c_void_p], ctypes.c_void_p
        host.update_idletasks()
        view = control(self.root.winfo_id())
        if not view:
            raise RuntimeError("当前 Tk 无法提供内嵌绘图视图。")
        self.handle = self.library.ae_web_create(view, url.encode("utf-8"))
        if not self.handle:
            raise RuntimeError("本机 WebView 无法载入绘图。")
        self._bindings = [(host, event, host.bind(event, self._schedule_layout, add=True))
                          for event in ("<Configure>", "<Map>", "<Unmap>")]
        self._bindings.append((self.root, "<Configure>", self.root.bind("<Configure>", self._schedule_layout, add=True)))
        self.layout()

    @staticmethod
    def _main():
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("内嵌绘图只能在 Tk 主线程操作。")

    def _schedule_layout(self, _event=None):
        if not self.closed and self._layout_timer is None:
            self._layout_timer = self.host.after_idle(self.layout)

    def layout(self):
        self._main()
        self._layout_timer = None
        if self.closed:
            return
        self.library.ae_web_frame(
            self.handle, self.host.winfo_rootx() - self.root.winfo_rootx(),
            self.host.winfo_rooty() - self.root.winfo_rooty(),
            self.host.winfo_width(), self.host.winfo_height(),
            int(self.requested and self.host.winfo_viewable()))

    def show(self, visible=True):
        self.requested = bool(visible)
        self.layout()

    def evaluate(self, code):
        self._main()
        if not self.closed:
            self.library.ae_web_eval(self.handle, code.encode("utf-8"))

    def focus(self):
        self._main()
        if not self.closed:
            self.library.ae_web_focus(self.handle)

    def close(self):
        self._main()
        if self.closed:
            return
        self.closed = True
        if self._layout_timer is not None:
            self.host.after_cancel(self._layout_timer)
        for widget, event, binding in self._bindings:
            widget.unbind(event, binding)
        self.library.ae_web_destroy(self.handle)
