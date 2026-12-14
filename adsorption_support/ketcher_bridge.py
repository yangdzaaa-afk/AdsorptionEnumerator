"""Loopback-only component bridge. Worker threads exchange plain data with Tk."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path, PurePosixPath
import queue
import secrets
import threading
from urllib.parse import unquote, urlsplit
import uuid

from .ketcher_chemistry import checked_payload, initial_payload
ASSETS = Path(__file__).with_name("assets") / "ketcher"


class KetcherSession:
    def __init__(self, runtime, drawing, directory):
        from .ketcher_localization import stored_language
        self.runtime = Path(runtime).resolve()
        self.initial = initial_payload(drawing)
        self.initial["language"] = stored_language(directory)
        self.directory = Path(directory)
        self.events = queue.Queue()
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.finished = self.closed = False
        self.dirty_reported = False
        self.source_epoch = 0
        self.edit_revision = -1
        self.draft = Path(directory) / ("ketcher-" + uuid.uuid4().hex + ".ket")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.server.daemon_threads = True
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.url = f"{self.origin}/{self.token}/"
        self.thread = threading.Thread(target=self.server.serve_forever, name="ketcher-local", daemon=True)
        self.thread.start()
        self.process = None

    def _handler(self):
        session = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def end_headers(self):
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy",
                    "default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval'; "
                    "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self' blob: data:; "
                    "worker-src 'self' blob:; frame-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'self'")
                super().end_headers()

            def route(self):
                if self.headers.get("Host") != session.origin.removeprefix("http://"):
                    return None
                path = unquote(urlsplit(self.path).path)
                prefix = "/" + session.token + "/"
                if not path.startswith(prefix):
                    return None
                return path[len(prefix):]

            def reply(self, value, status=200):
                content = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                route = self.route()
                if route is None:
                    self.send_error(404)
                    return
                if route == "api/initial":
                    self.reply({k: v for k, v in session.initial.items() if k != "previous"})
                    return
                if route == "api/saved":
                    self.reply({"saved": session.draft.is_file(), "path": str(session.draft)})
                    return
                if route == "api/draft-file":
                    path = session.draft
                else:
                    root = session.runtime if route.startswith("ketcher/") else ASSETS
                    relative = route.removeprefix("ketcher/") if route.startswith("ketcher/") else route
                    relative = relative or "index.html"
                    parts = PurePosixPath(relative)
                    if parts.is_absolute() or ".." in parts.parts or "\\" in relative:
                        self.send_error(404)
                        return
                    path = (root / relative).resolve()
                    if not path.is_relative_to(root) or not path.is_file():
                        self.send_error(404)
                        return
                try:
                    data = path.read_bytes()
                    from .ketcher_localization import BUNDLE, bilingual_bundle
                    if route == "ketcher/" + BUNDLE:
                        data = bilingual_bundle(data)
                except (OSError, ValueError) as error:
                    session.events.put({"type": "error", "message": str(error)})
                    self.send_error(404)
                    return
                self.send_response(200)
                if route == "api/draft-file":
                    self.send_header("Content-Disposition", 'attachment; filename="molecule.ket"')
                self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                data = {}
                route = self.route()
                if (route not in {"api/language", "api/dirty", "api/flushed", "api/draft", "api/review", "api/return"}
                        or self.headers.get("Origin") not in (None, session.origin)
                        or self.headers.get("X-Editor-Session") != session.token
                        or self.headers.get_content_type() != "application/json"):
                    self.reply({"error": "编辑器会话不匹配。"}, 403)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 2_000_000:
                        raise ValueError("绘图请求过大或无内容。")
                    data = json.loads(self.rfile.read(size).decode("utf-8"))
                    if not isinstance(data, dict):
                        raise ValueError("绘图请求必须为对象。")
                    with session.lock:
                        if session.finished or session.closed:
                            self.reply({"error": "此草稿已返回，请从工作台重新打开绘图。"}, 409)
                            return
                        if data.get("source_epoch", session.source_epoch) != session.source_epoch:
                            self.reply({"error": "此结果属于旧分子，已忽略。"}, 409)
                            return
                        revision = data.get("revision")
                        if revision is not None:
                            if not isinstance(revision, int) or isinstance(revision, bool) or revision < session.edit_revision:
                                self.reply({"error": "二维绘图已更新，已忽略旧转换。"}, 409)
                                return
                            session.edit_revision = revision
                        if route == "api/language":
                            from .ketcher_localization import save_language
                            save_language(session.directory, data.get("language"))
                            session.events.put({"type": "language", "language": data["language"]})
                            self.reply({"ok": True})
                            return
                        if route == "api/dirty":
                            session.events.put({"type": "dirty", "revision": data.get("revision"),
                                                "source_epoch": data.get("source_epoch")})
                            session.dirty_reported = True
                            self.reply({"ok": True})
                            return
                        if route == "api/flushed":
                            session.events.put({"type": "flushed"})
                            self.reply({"ok": True})
                            return
                        # Retain the full native KET even when molecular validation fails.
                        ket = data.get("ket")
                        if not isinstance(ket, str) or len(ket.encode("utf-8")) > 1_000_000:
                            raise ValueError("绘图草稿无效。")
                        if not isinstance(json.loads(ket), dict):
                            raise ValueError("绘图草稿无效。")
                        from .task_store import atomic_json
                        atomic_json(session.draft, json.loads(ket))
                        if route == "api/draft":
                            if data.get("checkpoint") is True:
                                saved = session.directory / ("drawing-checkpoint-" + uuid.uuid4().hex + ".ket")
                                atomic_json(saved, json.loads(ket))
                            self.reply({"path": str(session.draft)})
                            return
                        drawing, info = checked_payload(data, session.initial["previous"])
                        proof = hashlib.sha256(data["molblock"].encode("utf-8") +
                                               str(data.get("spin", "")).encode("utf-8") + ket.encode("utf-8")).hexdigest()
                        if route == "api/return":
                            if data.get("proof") != proof:
                                raise ValueError("绘图已变动，请重新核对化学身份再返回。")
                        session.dirty_reported = False
                        session.events.put({"type": "return" if route == "api/return" else "review",
                                            "drawing": deepcopy(drawing), "info": info, "draft_path": str(session.draft),
                                            "revision": data.get("revision"), "source_epoch": data.get("source_epoch"),
                                            "automatic": data.get("automatic") is True})
                        self.reply({**info, "proof": proof, "draft_path": str(session.draft)})
                except (ValueError, KeyError, TypeError, OSError) as error:
                    session.events.put({"type": "error", "message": str(error),
                                        "revision": data.get("revision") if isinstance(data, dict) else None,
                                        "source_epoch": data.get("source_epoch") if isinstance(data, dict) else None})
                    self.reply({"error": str(error)}, 422)
        return Handler

    def close(self):
        if self.closed:
            return
        self.closed = True
        # Stop only our server. User-owned browsers and documents stay open.
        threading.Thread(target=self.server.shutdown, name="ketcher-stop", daemon=True).start()
        self.server.server_close()
