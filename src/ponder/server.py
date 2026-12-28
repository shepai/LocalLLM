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
import re
import secrets
import shutil
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from . import __version__
from .cancel import Stopped
from .jobs import Job, JobBoard
from .push import Pusher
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
UPLOAD_MB = 200                # default size limit for one pre-uploaded file (shep serve --max-upload-mb)
UPLOADS_KEEP = 24 * 3600       # pre-uploaded files nobody used are deleted after a day
UPLOADS_TOTAL = 4_000_000_000  # stop accepting uploads past this much on disk
_UPLOAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,40}$")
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
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-File-Name")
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
        if path == "/shep-sw.js":
            return self._send_bytes((PAGE.parent / "shep-sw.js").read_bytes(), "text/javascript; charset=utf-8",
                                    cache="no-cache")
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
                "jobs": True, "push": self.server.pusher.available,
                "uploads": True, "max_upload_mb": self.server.max_upload_mb,
                "keep_days": self.server.store.content.days,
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
        if path == "/api/jobs":
            return self._send_json(200, self.server.jobs.list())
        if path.startswith("/api/jobs/") and path.endswith("/events"):
            job = self.server.jobs.get(path[len("/api/jobs/"):-len("/events")])
            if job is None:
                return self._send_json(404, {"error": "no such job (it may have finished over 30 minutes ago)"})
            query = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
            try:
                start = max(0, int((query.get("from") or ["0"])[0]))
            except ValueError:
                start = 0
            return self._stream_job(job, start)
        if path == "/api/push/key":
            pusher = self.server.pusher
            if not pusher.available:
                return self._send_json(200, {"available": False})
            return self._send_json(200, {"available": True, "key": pusher.vapid.public})
        self._send_json(404, {"error": "not found"})

    def _send_output(self, rest: str) -> None:
        store = self.server.store
        oid = rest[:-4] if rest.endswith(".zip") and "/" not in rest else rest.partition("/")[0]
        gone = store.content.expired(oid)
        if gone:
            return self._send_json(410, {"error": f"these files were removed on {gone.get('deleted', '')[:10]} "
                                                  f"(SHEP keeps written files for {store.content.days} days)"})
        if rest.endswith(".zip") and "/" not in rest:
            ready = store.content.zip_for(oid)
            if ready is not None:
                return self._send_bytes(ready.read_bytes(), "application/zip", f"shep-{oid[:8]}.zip")
            files = store.load_outputs(oid)
            if not files:
                return self._send_json(404, {"error": "unknown files"})
            return self._send_bytes(zip_outputs(files), "application/zip", f"shep-{oid[:8]}.zip")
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
        if path.startswith("/api/uploads/"):
            uid = path[len("/api/uploads/"):]
            if not _UPLOAD_ID.match(uid):
                return self._send_json(400, {"error": "bad upload id"})
            d = self.server.uploads_dir / uid
            existed = d.is_dir()
            shutil.rmtree(d, ignore_errors=True)
            return self._send_json(200, {"deleted": existed})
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
        if path == "/api/uploads":
            return self._upload()
        m = re.match(r"^/api/jobs/([\w-]+)/stop$", path)
        if m:
            job = self.server.jobs.get(m.group(1))
            if job is None:
                return self._send_json(404, {"error": "no such job (it may have finished long ago)"})
            return self._send_json(200, {"stopping": job.stop(), "done": job.done})
        data = self._read_json()
        if data is None:
            return
        if path == "/api/settings":
            return self._send_json(200, store.save_settings(data))
        if path.startswith("/api/push/"):
            return self._push(path[len("/api/push/"):], data)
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
        upload_ids = data.get("uploads") or []
        chat_id = data.get("chat_id") or None
        mode = data.get("mode") or None
        if mode is not None and mode not in self.server.assistant.modes.modes:
            return self._send_json(400, {"error": f"unknown mode {mode!r}"})
        if not isinstance(history, list) or not isinstance(uploads, list) or not isinstance(upload_ids, list):
            return self._send_json(400, {"error": "history, files and uploads must be lists"})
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
        used_uploads = []
        for uid in upload_ids[:MAX_UPLOAD_FILES]:
            found = self._uploaded(str(uid))
            if found is None:
                return self._send_json(400, {"error": "an attached file is no longer on the server: attach it again"})
            raw_files.append(found)
            used_uploads.append(str(uid))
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
        last: Dict[str, Any] = next((m for m in reversed(chat.get("messages") or []) if m.get("role") == "assistant"), {})
        run_mode = mode
        if mode != "cad" and last.get("mode") == "design" and last.get("files_id") and wants_edit(question) \
                and any(str(f.get("path", "")).lower().endswith(".stl") for f in last.get("files") or []):
            run_mode = "cad"            # models found from chat: edit them with the 3D design tools
        if run_mode == "cad" and wants_edit(question) and not any(f.path.lower().endswith(".stl") for f in inputs):
            from .files import model_input
            for name, stl_bytes in store.previous_models(chat, question):   # "make it bigger": edit the last model
                f = model_input(f"F{len(inputs) + 1}", name, stl_bytes)
                if f:
                    inputs.append(f)

        job = self.server.jobs.create(chat["id"], question, mode, [f.path for f in inputs])
        job.add({"type": "chat", "chat_id": chat["id"], "job_id": job.id})
        threading.Thread(target=self._run_job, args=(job, chat, question, history, effort, inputs, output, run_mode,
                                                     used_uploads), daemon=True).start()
        self._stream_job(job, 0)

    def _run_job(self, job: Job, chat: Dict[str, Any], question: str, history: Any, effort: Optional[str],
                 inputs: Any, output: bool, mode: str, used_uploads: Optional[List[str]] = None) -> None:
        """Answer in the background: the run carries on (and is saved) whoever is watching."""
        store = self.server.store
        emit = job.add
        partial: List[str] = []

        def token(text: str, reset: bool) -> None:
            if reset:
                partial.clear()
            partial.append(text)
            emit({"type": "token", "text": text, "reset": reset})
        try:
            result = self.server.assistant.ask(
                question,
                history,
                on_event=lambda stage, msg, d: emit({"type": "progress", "stage": stage, "message": msg,
                                                     "t": d.get("t")}),
                on_token=token,
                on_queue=lambda pos: emit({"type": "queued", "position": pos}),
                effort=effort,
                files=inputs,
                output=output,
                mode=mode,
                personality=store.settings().get("personality"),
                workspace=store.home / "workspaces" / chat["id"],      # code runs here, kept for the chat
                cancel=job.cancel,
            )
            payload = result.to_dict()
            if result.files and mode == "code" and result.mode != "code":
                # code written without running it: put it in the chat's project folder too, so "run it" works
                from .runner import Workspace
                ws = Workspace(store.home / "workspaces" / chat["id"])
                for f in result.files:
                    try:
                        if f.data is not None:
                            ws.put(f.path, f.data)
                        else:
                            ws.write(f.path, f.content)
                    except (ValueError, OSError):
                        pass
            if result.files:
                payload["files_id"] = store.save_outputs(result.files, chat["id"])
                payload["files_expires"] = store.content.expires(payload["files_id"])
            store.append(chat["id"], [
                {"role": "user", "content": question, "attachments": [f.path for f in inputs]},
                {"role": "assistant", "content": result.answer, "sources": payload["sources"],
                 "files": [{"path": f["path"], "size": f["size"]} for f in payload["files"]],
                 "files_id": payload.get("files_id"), "files_expires": payload.get("files_expires"),
                 "file_problems": result.file_problems,
                 "bibtex": payload["bibtex"], "effort": result.effort, "elapsed": payload["elapsed"],
                 "mode": result.mode, "chat_mode": mode},
            ])
            emit({"type": "result", "chat_id": chat["id"], **payload})
            self._notify(job, f"{self.server.assistant.persona.name} has answered", _snippet(question, result.answer))
        except Stopped:
            so_far = "".join(partial).strip()
            answer = (so_far + "\n\n" if so_far else "") + "*Stopped before finishing.*"
            store.append(chat["id"], [
                {"role": "user", "content": question, "attachments": [f.path for f in inputs]},
                {"role": "assistant", "content": answer, "stopped": True, "chat_mode": mode},
            ])
            emit({"type": "stopped", "chat_id": chat["id"], "answer": answer})
        except Exception as e:  # keep the server alive whatever happens
            if not isinstance(e, LLMError):
                traceback.print_exc()
            message = str(e) if isinstance(e, LLMError) else f"{type(e).__name__}: {e}"
            emit({"type": "error", "message": message})
            self._notify(job, f"{self.server.assistant.persona.name} hit a problem", _snippet(question, message))
        finally:
            job.finish()
            for uid in used_uploads or []:      # the temp copies have done their job
                shutil.rmtree(self.server.uploads_dir / uid, ignore_errors=True)

    def _upload(self) -> None:
        """Save one file's raw bytes into ~/.shep/uploads/<id>/<name>, for a question to use later."""
        srv = self.server
        try:
            length = int(self.headers.get("Content-Length") or -1)
        except ValueError:
            length = -1
        if length < 0:
            return self._send_json(411, {"error": "send the file with a Content-Length"})
        limit = srv.max_upload_mb * 1_000_000
        if length > limit:
            return self._send_json(413, {"error": f"that file is over {srv.max_upload_mb} MB, the limit for one file "
                                                  f"(change it with shep serve --max-upload-mb)"})
        srv.clean_uploads()
        if srv.uploads_size() + length > UPLOADS_TOTAL:
            return self._send_json(507, {"error": "the temporary upload folder is full: remove some attachments"})
        name = safe_relpath(urllib.parse.unquote(self.headers.get("X-File-Name") or "upload.bin"), strict=False) \
            or "upload.bin"
        uid = secrets.token_urlsafe(9)
        target = srv.uploads_dir / uid / name
        target.parent.mkdir(parents=True, exist_ok=True)
        left = length
        with open(target, "wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left:
            shutil.rmtree(target.parents[len(PurePosixPath(name).parts) - 1], ignore_errors=True)
            return self._send_json(400, {"error": "the upload was cut short"})
        self._send_json(200, {"id": uid, "name": name, "size": length})

    def _uploaded(self, uid: str) -> Optional[Tuple[str, bytes]]:
        if not _UPLOAD_ID.match(uid):
            return None
        d = self.server.uploads_dir / uid
        files = [p for p in d.rglob("*") if p.is_file()] if d.is_dir() else []
        if not files:
            return None
        return files[0].relative_to(d).as_posix(), files[0].read_bytes()

    def _notify(self, job: Job, title: str, body: str) -> None:
        pusher = self.server.pusher
        if pusher.available and pusher.subscriptions():
            pusher.send_later({"kind": "answer", "title": title, "body": body, "chat_id": job.chat_id,
                               "job_id": job.id}, log=lambda m: print(f"  {m}", file=sys.stderr))

    def _stream_job(self, job: Job, start: int) -> None:
        """Send a job's events from `start`, then live ones until it ends (pinging while it's quiet)."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")  # stop nginx buffering the stream
        self.end_headers()
        i = start
        try:
            while True:
                events, done = job.wait(i, self.server.ping_seconds)
                if events:
                    self.wfile.write("".join(json.dumps(e) + "\n" for e in events).encode())
                    i += len(events)
                elif not done:
                    self.wfile.write(b'{"type": "ping"}\n')
                self.wfile.flush()
                if done and i >= len(job.events):
                    return
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return   # the page went away; the job carries on and can be picked up again

    def _push(self, action: str, data: Dict[str, Any]) -> None:
        pusher = self.server.pusher
        if not pusher.available:
            return self._send_json(501, {"error": "push notifications need the cryptography package on the SHEP "
                                                  "server: pip install cryptography"})
        try:
            if action == "subscribe":
                pusher.subscribe(data.get("subscription") or {}, str(data.get("page") or ""), str(data.get("icon") or ""))
                return self._send_json(200, {"subscribed": True})
            if action == "unsubscribe":
                return self._send_json(200, {"unsubscribed": pusher.unsubscribe(str(data.get("endpoint") or ""))})
            if action == "test":
                endpoint = str(data.get("endpoint") or "")
                subs = [s for s in pusher.subscriptions() if not endpoint or s["endpoint"] == endpoint]
                name = self.server.assistant.persona.name
                results = [pusher.send_one(s, {"kind": "test", "title": f"{name} notifications are on",
                                               "body": "You'll get one like this when an answer is ready."})
                           for s in subs]
                return self._send_json(200, {"sent": sum(ok for ok, _ in results),
                                             "problems": [why for ok, why in results if not ok]})
        except ValueError as e:
            return self._send_json(400, {"error": str(e)})
        self._send_json(404, {"error": "not found"})


EDIT_WORDS = re.compile(
    r"\b(it|this|that|them|these|those|model\s*\d+|edit|change|modify|tweak|adjust|scale|resize|bigger|smaller|"
    r"taller|shorter|wider|thinner|thicker|longer|hole|holes|cut|drill|add|remove|mirror|rotate|flip|hollow|split|"
    r"chop|trim|merge|combine|engrave|emboss|text|fillet|chamfer|mount|base|stand)\b", re.I)


def wants_edit(question: str) -> bool:
    """A follow-up that sounds like it's about the model already made (not a fresh "design a cup")."""
    low = question.lower()
    if re.search(r"\b(new|another|different|from scratch|instead)\b", low) and not re.search(r"\bmodel\s*\d", low):
        return False
    return bool(EDIT_WORDS.search(low))


def _snippet(question: str, answer: str) -> str:
    text = re.sub(r"```.*?```", "[code]", answer or "", flags=re.S)
    text = re.sub(r"[#*_`>\[\]]|\(https?://[^)]*\)", "", text)
    text = " ".join(text.split())
    q = " ".join(question.split())
    return (q[:80] + ("…" if len(q) > 80 else "") + "\n" + text[:160] + ("…" if len(text) > 160 else "")).strip()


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
        self.jobs = JobBoard()
        self.pusher = Pusher(self.store.home)
        self.ping_seconds = PING_SECONDS
        if self.origins and not self.token:
            raise ValueError("other sites may only use the API when an access key is set")
        self.max_upload_mb = UPLOAD_MB
        self.uploads_dir = self.store.home / "uploads"
        self.clean_uploads()

    def clean_uploads(self) -> None:
        """Delete pre-uploaded files older than a day."""
        if not self.uploads_dir.is_dir():
            return
        cutoff = time.time() - UPLOADS_KEEP
        for d in self.uploads_dir.iterdir():
            try:
                if d.stat().st_mtime < cutoff:
                    shutil.rmtree(d, ignore_errors=True) if d.is_dir() else d.unlink()
            except OSError:
                pass

    def uploads_size(self) -> int:
        if not self.uploads_dir.is_dir():
            return 0
        return sum(p.stat().st_size for p in self.uploads_dir.rglob("*") if p.is_file())


def serve(assistant: Assistant, host: str = "127.0.0.1", port: int = 8000,
          token: Optional[str] = None, quiet: bool = False, store: Optional[ChatStore] = None,
          site: Optional[str] = None, origins: Iterable[str] = (), tunnel: bool = False,
          new_key: bool = False, max_upload_mb: int = UPLOAD_MB, keep_days: Optional[int] = None) -> None:
    """Run the server. With a site (https://shepai.github.io by default from the CLI), pages there may
    use it from your browser, and an access key is made (and kept in ~/.shep/server_key) if none is given."""
    from .share import (Tunnel, TunnelError, TunnelKeeper, address, banner, connect_link, lan_ip, load_key,
                        site_origin)

    store = store or ChatStore()
    allowed = [site_origin(o) for o in ([site] if site else []) + list(origins)]
    network = host not in ("127.0.0.1", "localhost", "::1")
    if not token and (allowed or network or tunnel):
        token = load_key(store.home, new=new_key)
    httpd = PonderHTTPServer((host, port), assistant, token, quiet, store, allowed)
    httpd.max_upload_mb = max(1, max_upload_mb)
    if keep_days:
        httpd.store.content.days = max(1, keep_days)
    removed = httpd.store.content.clean()
    from .runner import clean_workspaces
    clean_workspaces(httpd.store.home / "workspaces", httpd.store.content.days)
    if removed:
        print(f"  cleared out {len(removed)} answer(s)' files older than {httpd.store.content.days} days",
              file=sys.stderr)

    def daily_clean() -> None:
        while True:
            time.sleep(6 * 3600)
            httpd.store.content.clean()
            clean_workspaces(httpd.store.home / "workspaces", httpd.store.content.days)
    threading.Thread(target=daily_clean, daemon=True).start()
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
    keeper = None
    if tun:
        def new_address(url: str) -> None:
            addr = address(url, token)
            link = connect_link(site, addr) if site else addr
            print(f"\n  the tunnel dropped, so it was restarted. NEW address:\n    {addr}\n  connect link: {link}",
                  file=sys.stderr)
            pusher = httpd.pusher
            if pusher.available and pusher.subscriptions():
                pusher.send_later({"kind": "address", "title": f"{name} has a new address",
                                   "body": "The tunnel restarted. Tap to reconnect.", "connect": addr},
                                  log=lambda m: print(f"  {m}", file=sys.stderr))
        keeper = TunnelKeeper(tun, new_address).start()
    print(f"\n  chats and settings are saved in {httpd.store.home}", file=sys.stderr)
    print(f"  files SHEP writes are kept {httpd.store.content.days} days in {httpd.store.content.root} "
          f"(list: index.csv)", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if keeper:
            keeper.stop()
            keeper.tunnel.stop()
        elif tun:
            tun.stop()
