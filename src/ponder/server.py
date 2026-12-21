"""Web server: a chat page plus a small JSON API. Standard library only.

    ponder serve --host 0.0.0.0 --port 8000

API
    GET  /                 the chat page
    GET  /api/info         {"name", "creator", "model", "auth"}
    POST /api/ask          {"question": "...", "history": [{"role", "content"}, ...],
                            "effort": "low" | "medium" | "high" | "extra"   (optional)}
                           -> streamed newline-delimited JSON:
                              {"type": "queued", "position": n}
                              {"type": "progress", "stage": "...", "message": "..."}   (many)
                              {"type": "result", "answer", "sources", "mode", ...}
                              {"type": "error", "message": "..."}
If a token is set, send it as  Authorization: Bearer <token>.
"""
from __future__ import annotations

import hmac
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

from .config import EFFORTS
from .llm import LLMError
from .service import Assistant

PAGE = Path(__file__).parent / "web" / "index.html"
MAX_BODY = 256_000
MAX_QUESTION = 4000


class _Handler(BaseHTTPRequestHandler):
    server_version = "ponder"
    server: "PonderHTTPServer"

    # quieter logs: one line per request
    def log_message(self, fmt: str, *args: Any) -> None:
        if not self.server.quiet:
            sys.stderr.write(f"  [http] {self.address_string()} {fmt % args}\n")

    def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorised(self) -> bool:
        token = self.server.token
        if not token:
            return True
        header = self.headers.get("Authorization", "")
        given = header[7:].strip() if header.lower().startswith("bearer ") else ""
        return hmac.compare_digest(given.encode(), token.encode())

    # -- GET ---------------------------------------------------------------
    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/info":
            a = self.server.assistant
            self._send_json(200, {
                "name": a.persona.name,
                "creator": a.persona.creator,
                "model": a.config.model,
                "auth": bool(self.server.token),
                "effort": a.config.effort,
                "efforts": list(EFFORTS),
            })
        elif path == "/api/health":
            self._send_json(200, {"ok": True, "waiting": self.server.assistant.waiting})
        else:
            self._send_json(404, {"error": "not found"})

    # -- POST --------------------------------------------------------------
    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/api/ask":
            return self._send_json(404, {"error": "not found"})
        if not self._authorised():
            return self._send_json(401, {"error": "missing or wrong token"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            return self._send_json(400, {"error": "bad request size"})
        try:
            data = json.loads(self.rfile.read(length))
            question = str(data.get("question", "")).strip()
            history = data.get("history") or []
            effort = data.get("effort") or None
            if not isinstance(history, list):
                raise ValueError
        except (ValueError, AttributeError):
            return self._send_json(400, {"error": "send JSON: {\"question\": \"...\"}"})
        if not question:
            return self._send_json(400, {"error": "empty question"})
        if len(question) > MAX_QUESTION:
            return self._send_json(400, {"error": f"question too long (max {MAX_QUESTION} chars)"})
        if effort is not None and effort not in EFFORTS:
            return self._send_json(400, {"error": f"effort must be one of {', '.join(EFFORTS)}"})

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")  # stop nginx buffering the stream
        self.end_headers()

        gone = False

        def emit(obj: Dict[str, Any]) -> None:
            nonlocal gone
            if gone:
                return
            try:
                self.wfile.write((json.dumps(obj) + "\n").encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                gone = True  # browser closed; the run finishes anyway

        try:
            result = self.server.assistant.ask(
                question,
                history,
                on_event=lambda stage, msg, _d: emit({"type": "progress", "stage": stage, "message": msg}),
                on_queue=lambda pos: emit({"type": "queued", "position": pos}),
                effort=effort,
            )
            emit({"type": "result", **result.to_dict()})
        except LLMError as e:
            emit({"type": "error", "message": str(e)})
        except Exception as e:  # keep the server alive whatever happens
            traceback.print_exc()
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})


class PonderHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, assistant: Assistant, token: Optional[str] = None, quiet: bool = False):
        super().__init__(address, _Handler)
        self.assistant = assistant
        self.token = token or None
        self.quiet = quiet


def serve(assistant: Assistant, host: str = "127.0.0.1", port: int = 8000,
          token: Optional[str] = None, quiet: bool = False) -> None:
    httpd = PonderHTTPServer((host, port), assistant, token, quiet)
    shown = "localhost" if host in ("0.0.0.0", "::") else host
    print(f"{assistant.persona.name} is up at http://{shown}:{httpd.server_port}  (Ctrl+C to stop)",
          file=sys.stderr)
    if host not in ("127.0.0.1", "localhost", "::1") and not token:
        print("  warning: listening on the network with no token. Set PONDER_TOKEN or --token.",
              file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
