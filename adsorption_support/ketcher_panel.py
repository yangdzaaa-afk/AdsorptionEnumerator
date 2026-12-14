"""Ketcher inside the existing drawing pane, with main-thread native lifetime."""
from __future__ import annotations

from copy import deepcopy
import json
import queue
import threading
from tkinter import StringVar, messagebox, ttk


class KetcherPanel:
    def __init__(self, editor):
        self.editor = editor
        self.session = self.view = None
        self.pending = None
        self.starting = self.enabled = self.dirty = self.visible = False
        self.closed = self.attempted = False
        self.epoch = None
        self.events = queue.Queue()
        self.abort = threading.Event()
        self.timer = None
        self.deferred = []
        self.flushed = False
        self._close_callback = self._close_timer = None
        self.summary = StringVar(editor.window, value="在画布中绘制后核对化学身份。")
        from .ketcher_localization import LANGUAGES, stored_language
        self.language = StringVar(editor.window, value=LANGUAGES[stored_language(editor.directory)])
        self.sidebar = ttk.LabelFrame(editor._drawing_right, text="本次绘图", padding=10)
        self.sidebar.pack(fill="x", before=editor._drawing_spin)
        summary = ttk.Label(self.sidebar, textvariable=self.summary, wraplength=240, justify="left")
        summary.pack(fill="x")
        note = ttk.Label(self.sidebar, text="使用后在「三维与锚点」选择结合原子。", wraplength=240, justify="left")
        note.pack(fill="x", pady=(8, 8))
        self.sidebar.bind("<Configure>", lambda e: [w.configure(wraplength=max(100, e.width - 24))
                                                   for w in (summary, note)])
        self.language_control = ttk.Combobox(self.sidebar, textvariable=self.language,
                                            values=tuple(LANGUAGES.values()), state="readonly", width=10)
        self.language_control.pack(fill="x", pady=(0, 8))
        self.language_control.bind("<<ComboboxSelected>>", self.change_language)
        editor.ketcher_button = ttk.Button(self.sidebar, text="重新载入绘图", command=self.launch)
        editor.ketcher_button.pack(fill="x", pady=2)
        ttk.Button(self.sidebar, text="恢复绘图…", command=editor.restore_ketcher_draft).pack(fill="x", pady=2)

    def workspace(self, visible):
        self.visible = bool(visible)
        if self.view:
            self.view.show(self.visible and self.enabled)
        if (visible and not self.attempted and not self.editor.busy
                and self.editor.canvas.winfo_viewable()):
            self.launch()

    @property
    def unreviewed(self):
        return self.dirty or bool(self.session and self.session.dirty_reported)

    def load_draft(self, content):
        if not isinstance(json.loads(content), dict) or len(content.encode("utf-8")) > 1_000_000:
            raise ValueError("KET 草稿无效或过大。")
        if self.view:
            self.activate()
            self.view.evaluate("window.aeLoadKet && window.aeLoadKet(" + json.dumps(content) + ")")

    def launch(self):
        editor = self.editor
        if editor.busy or self.closed:
            return
        if self.pending:
            packet, self.pending = self.pending, None
            self.epoch = editor._input_epoch
            self.accept(packet)
            return
        if self.view:
            self.activate()
            self.view.focus()
            return
        if self.starting:
            return
        self.attempted = self.starting = True
        self.epoch = editor._input_epoch
        drawing, directory, inbox, abort = deepcopy(editor.drawing), editor.directory, self.events, self.abort
        source = editor.source_text()
        editor.ketcher_button.configure(state="disabled", text="正在载入绘图…")
        editor.status.set("正在载入分子绘图…")

        def prepare():
            session = None
            try:
                from .ketcher_bridge import KetcherSession
                from .ketcher_host import prepare_webview
                from .ketcher_runtime import ensure_runtime, host_cache_path
                library = prepare_webview(host_cache_path())
                runtime = ensure_runtime()
                if abort.is_set():
                    return
                initial = drawing
                if not initial.get("atoms") and source:
                    from .drawing_chemistry import drawing_from_source
                    try:
                        initial = drawing_from_source(source)
                    except (ValueError, OSError):
                        pass  # Keep an editable empty canvas for an unresolved input.
                session = KetcherSession(runtime, initial, directory)
                if abort.is_set():
                    session.close()
                    return
                inbox.put((session, library, None))
                if abort.is_set():
                    session.close()
            except Exception as error:
                if session:
                    session.close()
                inbox.put((None, None, str(error)))
        threading.Thread(target=prepare, name="ketcher-prepare", daemon=True).start()
        self.schedule()

    def schedule(self):
        if self.timer is None and not self.closed:
            self.timer = self.editor.timer_host.after(50, self.poll)

    def activate(self):
        editor = self.editor
        if not self.enabled:
            self.summary.set("画布已就绪。画完后核对身份，再生成三维。")
        self.enabled = True
        editor.loading_label.place_forget()
        if self.view:
            self.view.show(self.visible)
        editor.ketcher_button.configure(text="继续当前绘图", state="normal")

    def review(self):
        if self.view:
            self.view.evaluate("window.aeReview && window.aeReview()")

    def accept(self, packet):
        editor = self.editor
        if self.epoch != editor._input_epoch:
            self.pending = packet
            editor.ketcher_button.configure(text="载入保留的草稿…", state="normal")
            editor.status.set("当前分子已更换。绘图草稿保留，点「载入保留的草稿」可明确载入。")
            return
        if editor.busy:
            self.deferred.append(packet)
            return
        editor.checkpoint()
        editor.restore(packet["drawing"])
        editor.checked_revision = editor.revision
        editor.checked_valences = packet["info"]["valences"]
        self.dirty = False
        info = packet["info"]
        self.summary.set(f"{info['formula']}\n电荷 {info['charge']} · 氢 {info['hydrogens']}\n"
                         f"自由基电子 {info['radicals']}\n{info['stereochemistry']}\n"
                         f"锚点 {info['anchors'] or '请在三维中选择'}")
        editor.status.set(f"已核对 {info['formula']}。多重度 {info['spin_multiplicity'] or '未知'}；可以生成三维。")
        editor._update_actions()
        if packet.get("type") == "return":
            editor.accept()

    def poll(self):
        self.timer = None
        if self.closed:
            return
        editor = self.editor
        if self.starting:
            try:
                session, library, error = self.events.get_nowait()
            except queue.Empty:
                pass
            else:
                self.starting = False
                editor.ketcher_button.configure(text="重试载入绘图", state="normal")
                if error:
                    editor.status.set(f"内嵌绘图未能载入：{error}")
                    self.summary.set(editor.status.get())
                else:
                    try:
                        from .ketcher_host import InlineWebView
                        from .ketcher_localization import LANGUAGES
                        self.session = session
                        session.initial["language"] = next(k for k, v in LANGUAGES.items() if v == self.language.get())
                        self.view = InlineWebView(editor.canvas, library, session.url + "?embedded=1")
                        self.activate()
                        editor.status.set("可选模板、在键上并环、编辑电荷和立体键。")
                    except Exception as exc:
                        session.close()
                        self.session = None
                        editor.status.set(f"内嵌绘图未能载入：{exc}")
                        self.summary.set(editor.status.get())
        if self.deferred and not editor.busy:
            packets, self.deferred = self.deferred, []
            for packet in packets:
                self.accept(packet)
        if self.session:
            while True:
                try:
                    packet = self.session.events.get_nowait()
                except queue.Empty:
                    break
                if packet["type"] == "dirty":
                    self.flushed = False
                    self.dirty = True
                    editor.checked_revision = None
                    if editor.saving:
                        editor.pending_operation = None
                    self.summary.set("绘图已变动。请重新核对当前分子。")
                    editor.status.set("绘图已修改，请核对化学身份。")
                    editor._update_actions()
                elif packet["type"] == "error":
                    self.summary.set(packet["message"])
                    editor.status.set(packet["message"])
                elif packet["type"] == "language":
                    from .ketcher_localization import LANGUAGES
                    self.language.set(LANGUAGES[packet["language"]])
                elif packet["type"] == "flushed":
                    self.flushed = True
                    callback, self._close_callback = self._close_callback, None
                    if self._close_timer is not None:
                        editor.timer_host.after_cancel(self._close_timer)
                        self._close_timer = None
                    if callback:
                        callback()
                        return
                else:
                    self.accept(packet)
        if self.starting or self.session:
            self.schedule()

    def spin(self, value):
        if self.view and self.enabled:
            self.view.evaluate("window.aeSetSpin && window.aeSetSpin(" + json.dumps(value) + ")")

    def change_language(self, _event=None):
        from .ketcher_localization import LANGUAGES, save_language
        code = next(k for k, v in LANGUAGES.items() if v == self.language.get())
        save_language(self.editor.directory, code)
        if self.view:
            self.view.evaluate("window.aeSetLanguage && window.aeSetLanguage(" + json.dumps(code) + ")")

    def history(self, redo=False):
        if self.view:
            self.view.evaluate("window.aeHistory && window.aeHistory(" + ("true" if redo else "false") + ")")

    def prepare_close(self, callback):
        if not self.view or self.flushed or self.closed:
            return True
        if self._close_callback is None:
            self._close_callback = callback
            self.editor.status.set("正在保存当前绘图草稿…")
            self.view.evaluate("window.aeFlush && window.aeFlush()")

            def timed_out():
                self._close_timer = self._close_callback = None
                if messagebox.askyesno("当前绘图尚未保存",
                        "绘图工具未能确认保存最后的修改。仍然关闭工作台？",
                        parent=self.editor.window, default="no"):
                    self.flushed = True
                    callback()
            self._close_timer = self.editor.timer_host.after(8000, timed_out)
        return False

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.abort.set()
        if self._close_timer is not None:
            self.editor.timer_host.after_cancel(self._close_timer)
        if self.timer is not None:
            self.editor.timer_host.after_cancel(self.timer)
        if self.view:
            self.view.close()
        if self.session:
            self.session.close()
        try:
            session, _, _ = self.events.get_nowait()
            if session:
                session.close()
        except queue.Empty:
            pass
