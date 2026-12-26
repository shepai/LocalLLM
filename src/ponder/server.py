"""Web server: a chat page plus a small JSON API. Standard library only.

    shep serve                 this PC; prints a SHEP address with its access key
    shep serve --lan           also your home network
    shep serve --tunnel        also a public https address (Cloudflare quick tunnel)

Chats, settings and written files are saved in ~/.shep (or $SHEP_HOME), shared with the desktop app.

Pages on other sites (by default https://shepai.github.io) may use the API from the visitor's
browser (CORS). Whenever that's allowed, every API call needs the access key.

API (send  Authorization: Bearer <token>  if a token is set)
    GET    /                        the chat page
    GET    /logo.png                the persona's logo
    GET    /api/info                {"name", "creator", "model", "auth", "effort", "efforts"}
    GET    /api/settings            saved settings (theme, colours, effort, ...)
    POST   /api/settings            {"theme": "dark", ...}  -> saved settings
    GET    /api/chats               [{"id", "title", "updated", "count"}, ...] newest first
    POST   /api/chats               {"title"?} -> new chat
    GET    /api/chats/<id>          the whole chat
    POST   /api/chats/<id>          {"title": "..."}  rename
    DELETE /api/chats/<id>          delete it (and files it wrote)
    POST   /api/ask                 {"question": "...", "chat_id"?: "...", "history"?: [...],
                                     "effort"?: "low"|"medium"|"high"|"extra",
                                     "files"?: [{"name": "notes/a.md", "data": "<base64>"}],
                                     "output"?: true}
                                    -> newline-delimited JSON events:
                                       {"type": "chat", "chat_id"}          (first)
                                       {"type": "queued", "position": n}
                                       {"type": "progress", "stage", "message", "t"}   (many; t = seconds in)
                                       {"type": "token", "text", "reset"}   (the answer as it's written)
                                       {"type": "ping"}                     (every 15 s, keeps proxies open)
                                       {"type": "result", "answer", "sources", "files", "files_id", ...}
                                       {"type": "error", "message"}
    GET    /api/files/<id>.zip      files SHEP wrote, zipped (no token needed: the id is the key)
    GET    /api/files/<id>/<path>   one of those files
"""
from __future__ import annotations

import base64
import binascii
import hmac
import json
import sys
import threading
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set

from . import __version__
from .config import EFFORTS
from .files import load_bytes, safe_relpath, zip_outputs
from .llm import LLMError
from .service import Assistant
from .store import ChatStore

WEB = Path(__file__).parent / "web"
PAGE = WEB / "index.html"
MAX_BODY = 40_000_000          # base64 uploads are ~4/3 the size of the files
MAX_JSON = 1_000_000           # everything that isn't /api/ask
MAX_UPLOAD_BYTES = 25_000_000
MAX_UPLOAD_FILES = 200
MAX_QUESTION = 4000
PING_SECONDS = 15.0


class _Handler(BaseHTTPRequestHandler):
    server_version = "ponder"
    server: "PonderHTTPServer"

    # quieter logs: one line per request
    def log_message(self, fmt: str, *args: Any) -> None:
        if not self.server.quiet:
            sys.stderr.write(f"  [http] {self.address_string()} {fmt % args}\n")

    # -- cross-site access (CORS) --------------------------------------------
    def _allowed_origin(self) -> Optional[str]:
        origin = (self.headers.get("Origin") or "").strip().lower()
        return origin if origin and origin in self.server.origins else None

    def end_headers(self) -> None:
        origin = self._allowed_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Expose-Headers", "Content-Disposition")
            self.send_header("Vary", "Origin")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        origin = self._allowed_origin()
        if not origin:
            self.send_response(403)
            self.send_header("Content-Length", "0")
            return self.end_headers()
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        if self.headers.get("Access-Control-Request-Private-Network"):
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -- helpers -----------------------------------------------------------
    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, ctype: str, filename: Optional[str] = None,
                    cache: str = "no-store") -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def _authorised(self) -> bool:
        token = self.server.token
        if not token:
            return True
        header = self.headers.get("Authorization", "")
        given = header[7:].strip() if header.lower().startswith("bearer ") else ""
        return hmac.compare_digest(given.encode(), token.encode())

    def _read_json(self, limit: int = MAX_JSON) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > limit:
            self._send_json(413, {"error": "request too big"})
            return None
        try:
            data = json.loads(self.rfile.read(length))
        except ValueError:
            self._send_json(400, {"error": "send JSON"})
            return None
        if not isinstance(data, dict):
            self._send_json(400, {"error": "send a JSON object"})
            return None
        return data

    def _path(self) -> str:
        return urllib.parse.unquote(self.path.split("?", 1)[0])

    # -- GET ---------------------------------------------------------------
    def do_GET(self) -> None:
        path = self._path()
        store = self.server.store
        if path in ("/", "/index.html"):
            return self._send_bytes(PAGE.read_bytes(), "text/html; charset=utf-8")
        if path in ("/logo.png", "/favicon.png"):
            logo = self.server.assistant.persona.logo_path
            if not logo:
                return self._send_json(404, {"error": "no logo"})
            return self._send_bytes(logo.read_bytes(), "image/png", cache="max-age=3600")
        if path.startswith("/api/files/"):
            return self._send_output(path[len("/api/files/"):])
        if path == "/api/health":
            return self._send_json(200, {"ok": True, "waiting": self.server.assistant.waiting})
        if path == "/api/info":
            a = self.server.assistant
            return self._send_json(200, {
                "name": a.persona.name, "creator": a.persona.creator, "model": a.config.model,
                "auth": bool(self.server.token), "effort": a.config.effort, "efforts": list(EFFORTS),
                "version": __version__,
                "logo": bool(a.persona.logo_path),
                "modes": a.describe_modes(), "default_mode": a.modes.default,
                "traits": a.persona.describe_traits(),
            })
        if not path.startswith("/api/"):
            return self._send_json(404, {"error": "not found"})
        if not self._authorised():
            return self._send_json(401, {"error": "missing or wrong token"})
        if path == "/api/settings":
            return self._send_json(200, store.settings())
        if path == "/api/chats":
            return self._send_json(200, store.list_chats())
        if path.startswith("/api/chats/"):
            chat = store.get(path[len("/api/chats/"):])
            return self._send_json(200, chat) if chat else self._send_json(404, {"error": "no such chat"})
        self._send_json(404, {"error": "not found"})

    def _send_output(self, rest: str) -> None:
        store = self.server.store
        if rest.endswith(".zip") and "/" not in rest:
            files = store.load_outputs(rest[:-4])
            if not files:
                return self._send_json(404, {"error": "unknown files"})
            return self._send_bytes(zip_outputs(files), "application/zip", "shep-files.zip")
        oid, _, rel = rest.partition("/")
        wanted = safe_relpath(rel)
        match = [f for f in store.load_outputs(oid) or [] if f.path == wanted]
        if not match:
            return self._send_json(404, {"error": "unknown file"})
        f = match[0]
        name = rel.rsplit("/", 1)[-1]
        inline = "inline=1" in (self.path.split("?", 1)[1] if "?" in self.path else "")
        ctype = {"image": "image/" + ("jpeg" if name.lower().endswith((".jpg", ".jpeg")) else "png"),
                 "model": "model/stl"}.get(f.kind, "text/plain; charset=utf-8" if not f.is_binary
                                           else "application/octet-stream")
        self._send_bytes(f.as_bytes(), ctype, None if inline or f.kind == "image" else name,
                         cache="private, max-age=86400")

    # -- DELETE ------------------------------------------------------------
    def do_DELETE(self) -> None:
        path = self._path()
        if not self._authorised():
            return self._send_json(401, {"error": "missing or wrong token"})
        if path.startswith("/api/chats/"):
            ok = self.server.store.delete(path[len("/api/chats/"):])
            return self._send_json(200 if ok else 404, {"deleted": ok})
        self._send_json(404, {"error": "not found"})

    # -- POST --------------------------------------------------------------
    def do_POST(self) -> None:
        path = self._path()
        if not path.startswith("/api/"):
            return self._send_json(404, {"error": "not found"})
        if not self._authorised():
            return self._send_json(401, {"error": "missing or wrong token"})
        store = self.server.store
        if path == "/api/ask":
            return self._ask()
        data = self._read_json()
        if data is None:
            return
        if path == "/api/settings":
            return self._send_json(200, store.save_settings(data))
        if path == "/api/chats":
            chat = store.create(str(data.get("title") or "New chat"), mode=data.get("mode"))
            return self._send_json(200, chat)
        if path.startswith("/api/chats/"):
            cid = path[len("/api/chats/"):]
            ok = True
            if "title" in data:
                ok = store.rename(cid, str(data.get("title", "")))
            if ok and "mode" in data:
                if data["mode"] not in self.server.assistant.modes.modes:
                    return self._send_json(400, {"error": "unknown mode"})
                ok = store.set_mode(cid, str(data["mode"]))
            return self._send_json(200 if ok else 404, {"updated": ok, "renamed": ok})
        self._send_json(404, {"error": "not found"})

    def _ask(self) -> None:
        store = self.server.store
        data = self._read_json(MAX_BODY)
        if data is None:
            return
        question = str(data.get("question", "")).strip()
        history = data.get("history") or []
        effort = data.get("effort") or None
        output = bool(data.get("output"))
        uploads = data.get("files") or []
        chat_id = data.get("chat_id") or None
        mode = data.get("mode") or None
        if mode is not None and mode not in self.server.assistant.modes.modes:
            return self._send_json(400, {"error": f"unknown mode {mode!r}"})
        if not isinstance(history, list) or not isinstance(uploads, list):
            return self._send_json(400, {"error": "history and files must be lists"})
        if not question:
            return self._send_json(400, {"error": "empty question"})
        if len(question) > MAX_QUESTION:
            return self._send_json(400, {"error": f"question too long (max {MAX_QUESTION} chars)"})
        if effort is not None and effort not in EFFORTS:
            return self._send_json(400, {"error": f"effort must be one of {', '.join(EFFORTS)}"})
        if len(uploads) > MAX_UPLOAD_FILES:
            return self._send_json(400, {"error": f"too many files (max {MAX_UPLOAD_FILES})"})
        raw_files = []
        total = 0
        try:
            for u in uploads:
                blob = base64.b64decode(str(u.get("data", "")), validate=True)
                total += len(blob)
                raw_files.append((str(u.get("name", "upload.txt")), blob))
        except (binascii.Error, ValueError, AttributeError):
            return self._send_json(400, {"error": "files must be [{name, data(base64)}]"})
        if total > MAX_UPLOAD_BYTES:
            return self._send_json(400, {"error": f"files too big (max {MAX_UPLOAD_BYTES // 1_000_000} MB)"})
        inputs = load_bytes(raw_files, max_files=MAX_UPLOAD_FILES)
        if raw_files and not inputs:
            return self._send_json(400, {"error": "none of the attached files contain readable text"})

        # the conversation: saved chats carry their own history
        chat = store.get(chat_id) if chat_id else None
        if chat_id and chat is None:
            return self._send_json(404, {"error": "no such chat"})
        if chat is None:
            chat = store.create(question, mode=mode or self.server.assistant.modes.default)
        else:
            history = ChatStore.model_history(chat)
            if mode and mode != chat.get("mode"):
                store.set_mode(chat["id"], mode)
        mode = mode or chat.get("mode") or self.server.assistant.modes.default

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")  # stop nginx buffering the stream
        self.end_headers()

        gone = False
        lock = threading.Lock()     # drafters and the pinger write from other threads
        finished = threading.Event()

        def emit(obj: Dict[str, Any]) -> None:
            nonlocal gone
            line = (json.dumps(obj) + "\n").encode()
            with lock:
                if gone:
                    return
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    gone = True  # browser closed; the run finishes (and is saved) anyway

        def ping() -> None:
            while not finished.wait(self.server.ping_seconds):
                emit({"type": "ping"})

        emit({"type": "chat", "chat_id": chat["id"]})
        threading.Thread(target=ping, daemon=True).start()
        try:
            result = self.server.assistant.ask(
                question,
                history,
                on_event=lambda stage, msg, d: emit({"type": "progress", "stage": stage, "message": msg,
                                                     "t": d.get("t")}),
                on_token=lambda text, reset: emit({"type": "token", "text": text, "reset": reset}),
                on_queue=lambda pos: emit({"type": "queued", "position": pos}),
                effort=effort,
                files=inputs,
                output=output,
                mode=mode,
                personality=store.settings().get("personality"),
            )
            payload = result.to_dict()
            if result.files:
                payload["files_id"] = store.save_outputs(result.files)
            store.append(chat["id"], [
                {"role": "user", "content": question, "attachments": [f.path for f in inputs]},
                {"role": "assistant", "content": result.answer, "sources": payload["sources"],
                 "files": [{"path": f["path"], "size": f["size"]} for f in payload["files"]],
                 "files_id": payload.get("files_id"), "file_problems": result.file_problems,
                 "bibtex": payload["bibtex"], "effort": result.effort, "elapsed": payload["elapsed"],
                 "mode": result.mode, "chat_mode": mode},
            ])
            emit({"type": "result", "chat_id": chat["id"], **payload})
        except LLMError as e:
            emit({"type": "error", "message": str(e)})
        except Exception as e:  # keep the server alive whatever happens
            traceback.print_exc()
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            finished.set()


class PonderHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, assistant: Assistant, token: Optional[str] = None, quiet: bool = False,
                 store: Optional[ChatStore] = None, origins: Iterable[str] = ()):
        super().__init__(address, _Handler)
        self.assistant = assistant
        self.token = token or None
        self.quiet = quiet
        self.store = store or ChatStore()
        self.origins: Set[str] = {o.rstrip("/").lower() for o in origins if o}
        self.ping_seconds = PING_SECONDS
        if self.origins and not self.token:
            raise ValueError("other sites may only use the API when an access key is set")


def serve(assistant: Assistant, host: str = "127.0.0.1", port: int = 8000,
          token: Optional[str] = None, quiet: bool = False, store: Optional[ChatStore] = None,
          site: Optional[str] = None, origins: Iterable[str] = (), tunnel: bool = False,
          new_key: bool = False) -> None:
    """Run the server. With a site (https://shepai.github.io by default from the CLI), pages there may
    use it from your browser, and an access key is made (and kept in ~/.shep/server_key) if none is given."""
    from .share import Tunnel, TunnelError, banner, lan_ip, load_key, site_origin

    store = store or ChatStore()
    allowed = [site_origin(o) for o in ([site] if site else []) + list(origins)]
    network = host not in ("127.0.0.1", "localhost", "::1")
    if not token and (allowed or network or tunnel):
        token = load_key(store.home, new=new_key)
    httpd = PonderHTTPServer((host, port), assistant, token, quiet, store, allowed)
    name = assistant.persona.name
    local = f"http://localhost:{httpd.server_port}"
    lan = None
    if network:
        ip = lan_ip()
        lan = f"http://{ip}:{httpd.server_port}" if ip else None
    tun: Optional[Tunnel] = None
    public = None
    if tunnel:
        print("  starting a Cloudflare tunnel for a public https address...", file=sys.stderr)
        tun = Tunnel(httpd.server_port)
        try:
            public = tun.start()
        except TunnelError as e:
            print(f"  tunnel: {e}", file=sys.stderr)
            tun = None
    print(banner(name, local, token, site, lan=lan, public=public, lan_hint=not network,
                 tunnel_hint=not tunnel), file=sys.stderr)
    print(f"\n  chats and settings are saved in {httpd.store.home}", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if tun:
            tun.stop()
