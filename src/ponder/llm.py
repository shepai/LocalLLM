"""Minimal Ollama client over plain HTTP (no extra dependencies)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Set


class LLMError(RuntimeError):
    pass


REPEAT = ("token repeat limit", "repeat limit reached", "repetition detected", "repeated tokens")


class RepetitionError(LLMError):
    """The model got stuck repeating itself, even after retries with a repeat penalty."""


@dataclass
class ChatResponse:
    content: str
    thinking: str = ""
    done_reason: str = ""          # "length" when the reply hit the max_tokens limit (it's cut off)


class LLM(Protocol):
    """Anything with this interface can drive the Researcher (handy for tests)."""

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.7,
        schema: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
    ) -> ChatResponse: ...

    def embed(self, model: str, texts: List[str]) -> List[List[float]]: ...


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        *,
        timeout: float = 900.0,
        num_ctx: int = 16384,
        keep_alive: str = "10m",
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self._no_think: Set[str] = set()  # models that rejected the think flag
        # swap(previous, next) -> True when the two models don't fit on the GPU together: SHEP then
        # unloads the previous one first, so the next isn't squeezed half onto the CPU
        self.swap: Optional[Any] = None
        self._last: Optional[str] = None
        # fit_ctx(model, wanted) -> a context that fits the GPU (set by the Assistant when it knows the VRAM)
        self.fit_ctx: Optional[Any] = None
        # on_note(text): tell the person about a change, e.g. a smaller context after a crash
        self.on_note: Optional[Any] = None
        self.caps_file: Optional[str] = None      # where crash-learned limits are kept (~/.shep/ctx_limits.json)
        self._caps: Optional[Dict[str, int]] = None

    # -- context size --------------------------------------------------------
    CTX_STEPS = (32768, 24576, 16384, 12288, 8192, 6144, 4096)

    def _caps_path(self) -> str:
        if self.caps_file:
            return self.caps_file
        home = os.environ.get("SHEP_HOME") or os.path.join(os.path.expanduser("~"), ".shep")
        return os.path.join(home, "ctx_limits.json")

    def ctx_caps(self) -> Dict[str, int]:
        """The largest context each model ran at without crashing (learned from crashes)."""
        if self._caps is None:
            try:
                with open(self._caps_path(), encoding="utf-8") as f:
                    raw = json.load(f)
                self._caps = {str(k): int(v) for k, v in raw.items() if int(v) >= 2048}
            except (OSError, ValueError, TypeError, AttributeError):
                self._caps = {}
        return self._caps

    def _save_cap(self, model: str, ctx: int) -> None:
        caps = self.ctx_caps()
        caps[model] = ctx
        try:
            os.makedirs(os.path.dirname(self._caps_path()), exist_ok=True)
            with open(self._caps_path(), "w", encoding="utf-8") as f:
                json.dump(caps, f, indent=1)
        except OSError:
            pass

    def context_for(self, model: str, wanted: Optional[int] = None) -> int:
        """The context this model will really get: the one asked for, made to fit the GPU, and never
        above a size it crashed at before."""
        ctx = int(wanted or self.num_ctx)
        cap = self.ctx_caps().get(model)
        if cap:
            ctx = min(ctx, cap)
        if self.fit_ctx:
            try:
                ctx = min(ctx, int(self.fit_ctx(model, ctx)))
            except Exception:
                pass
        return max(2048, ctx)

    def _note(self, text: str) -> None:
        if self.on_note:
            try:
                self.on_note(text)
            except Exception:
                pass

    supports_streaming = True   # chat(..., on_token=...) streams the reply
    supports_options = True     # chat(..., num_ctx=...) sets the context per call

    # -- low level ---------------------------------------------------------
    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise LLMError(f"Ollama HTTP {e.code} on {path}: {body}") from e
        except urllib.error.URLError as e:
            raise LLMError(
                f"Can't reach Ollama at {self.base_url} ({e.reason}). Is `ollama serve` running?"
            ) from e

    # -- public ------------------------------------------------------------
    def list_models(self) -> List[str]:
        data = self._request("GET", "/api/tags")
        return [m["name"] for m in data.get("models", [])]

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = 0.7,
        schema: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
        on_token: Optional[Any] = None,
        num_ctx: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatResponse:
        """One chat turn. With on_token, the reply streams: on_token(text, "content"|"thinking")."""
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": on_token is not None,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperature, "num_ctx": self.context_for(model, num_ctx)},
        }
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        if schema is not None:
            payload["format"] = schema
        if think is not None and model not in self._no_think:
            payload["think"] = think
        send = self._stream_chat if on_token is not None else (lambda p, _cb: self._request("POST", "/api/chat", p))
        if self.swap and self._last and self._last != model:
            try:
                if self.swap(self._last, model):
                    self.unload(self._last)
            except Exception:
                pass
        self._last = model
        data = self._send_with_retries(send, payload, on_token, model)
        msg = data.get("message", {})
        return ChatResponse(content=msg.get("content", ""), thinking=msg.get("thinking", "") or "",
                            done_reason=str(data.get("done_reason") or ""))

    def _send_with_retries(self, send: Any, payload: Dict[str, Any], on_token: Any, model: str) -> Dict[str, Any]:
        """Send, handling what Ollama can throw back: a model that rejects the think flag (retry without
        it), and a reply stuck repeating itself, which Ollama aborts ("token repeat limit reached"):
        retry with a repeat penalty and more randomness, which breaks the loop."""
        tries = 0
        while True:
            try:
                return self._send_once_more_if_crashed(send, payload, on_token)
            except LLMError as e:
                msg = str(e).lower()
                if "think" in payload and "think" in msg:
                    self._no_think.add(model)
                    payload.pop("think")
                    continue
                if any(s in msg for s in REPEAT) and tries < 2:
                    tries += 1
                    opts = payload["options"]
                    opts["repeat_penalty"] = (1.15, 1.3)[tries - 1]
                    opts["repeat_last_n"] = 256
                    opts["temperature"] = max(float(opts.get("temperature") or 0), (0.6, 0.9)[tries - 1])
                    self._note(f"{model} got stuck repeating itself: trying again with a repeat penalty "
                               f"({opts['repeat_penalty']}) and temperature {opts['temperature']}")
                    continue
                if any(s in msg for s in REPEAT):
                    raise RepetitionError(f"{e}\n\n{model} kept repeating itself, even with a repeat penalty.") from e
                raise

    CRASH = ("process has terminated", "CUDA error", "unexpectedly stopped", "out of memory", "cudaMalloc",
             "failed to allocate", "exit status 0xc0000409")

    def _send_once_more_if_crashed(self, send: Any, payload: Dict[str, Any], on_token: Any) -> Dict[str, Any]:
        """Ollama's model process sometimes crashes while loading, often because GPU memory is tight
        (on Windows a CUDA error). Unload everything and try again: first at the same size, then with a
        smaller context each time (16K -> 12K -> 8K -> 6K -> 4K). A size that worked after a crash is
        remembered for that model, so the next question starts there."""
        model = str(payload.get("model"))
        first: Optional[LLMError] = None
        tried_same = False
        while True:
            try:
                data = send(payload, on_token)
                if first is not None and payload["options"]["num_ctx"] < self._first_ctx:
                    self._save_cap(model, payload["options"]["num_ctx"])
                return data
            except LLMError as e:
                if not any(s in str(e) for s in self.CRASH):
                    raise
                if first is None:
                    first, self._first_ctx = e, int(payload["options"]["num_ctx"])
                for m in self.loaded():
                    self.unload(str(m.get("name") or m.get("model") or ""))
                time.sleep(3)
                ctx = int(payload["options"]["num_ctx"])
                smaller = next((s for s in self.CTX_STEPS if s < ctx), None)
                if not tried_same:
                    tried_same = True             # a one-off hiccup: try the same size once
                    continue
                if smaller is None or smaller < 4096:
                    raise LLMError(f"{e}\n\nOllama's model process kept crashing on {model}, down to a "
                                   f"{ctx // 1024}K context. Restart Ollama (quit it from the system tray and open "
                                   "it again); if it keeps happening, update the NVIDIA driver and Ollama, or set "
                                   "OLLAMA_MAX_LOADED_MODELS=1.") from first
                payload["options"]["num_ctx"] = smaller
                self._note(f"{model} crashed loading with a {ctx // 1024}K context: trying again with "
                           f"{smaller // 1024}K (SHEP remembers this for next time)")
    _first_ctx = 0

    def unload(self, model: str) -> None:
        """Free a model's GPU memory now (keep_alive 0)."""
        if not model:
            return
        try:
            self._request("POST", "/api/generate", {"model": model, "keep_alive": 0})
        except LLMError:
            pass

    def _stream_chat(self, payload: Dict[str, Any], on_token: Any) -> Dict[str, Any]:
        req = urllib.request.Request(self.base_url + "/api/chat", data=json.dumps(payload).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        content, thinking = [], []
        done_reason = ""
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for line in resp:
                    if not line.strip():
                        continue
                    msg = json.loads(line)
                    if msg.get("error"):
                        raise LLMError(f"Ollama error: {msg['error']}")
                    part = msg.get("message") or {}
                    if part.get("thinking"):
                        thinking.append(part["thinking"])
                        on_token(part["thinking"], "thinking")
                    if part.get("content"):
                        content.append(part["content"])
                        on_token(part["content"], "content")
                    if msg.get("done"):
                        done_reason = str(msg.get("done_reason") or "")
                        break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise LLMError(f"Ollama HTTP {e.code} on /api/chat: {body}") from e
        except urllib.error.URLError as e:
            raise LLMError(
                f"Can't reach Ollama at {self.base_url} ({e.reason}). Is `ollama serve` running?"
            ) from e
        return {"message": {"content": "".join(content), "thinking": "".join(thinking)}, "done_reason": done_reason}

    def model_sizes(self) -> Dict[str, int]:
        """Downloaded models and their size on disk in bytes (roughly their VRAM need)."""
        data = self._request("GET", "/api/tags")
        return {m["name"]: int(m.get("size") or 0) for m in data.get("models", [])}

    def loaded(self) -> List[Dict[str, Any]]:
        """Models currently in memory: [{"name", "size", "size_vram"}] (size_vram < size = partly on CPU)."""
        data = self._request("GET", "/api/ps")
        return [{"name": m.get("name") or m.get("model"), "size": int(m.get("size") or 0),
                 "size_vram": int(m.get("size_vram") or 0)} for m in data.get("models", [])]

    def pull(self, model: str, on_progress: Optional[Any] = None) -> None:
        """Download a model, calling on_progress(status, completed_bytes, total_bytes)."""
        req = urllib.request.Request(
            self.base_url + "/api/pull", data=json.dumps({"model": model, "stream": True}).encode(),
            method="POST", headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=None) as resp:
                for line in resp:
                    if not line.strip():
                        continue
                    msg = json.loads(line)
                    if msg.get("error"):
                        raise LLMError(f"pulling {model}: {msg['error']}")
                    if on_progress:
                        on_progress(msg.get("status", ""), msg.get("completed") or 0, msg.get("total") or 0)
        except urllib.error.HTTPError as e:
            raise LLMError(f"pulling {model}: HTTP {e.code} {e.read().decode('utf-8', 'replace')}") from e
        except urllib.error.URLError as e:
            raise LLMError(f"Can't reach Ollama at {self.base_url} ({e.reason}). Is `ollama serve` running?") from e

    def embed(self, model: str, texts: List[str]) -> List[List[float]]:
        data = self._request(
            "POST", "/api/embed", {"model": model, "input": texts, "keep_alive": self.keep_alive}
        )
        return data.get("embeddings", [])
