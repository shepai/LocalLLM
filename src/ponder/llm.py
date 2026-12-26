"""Minimal Ollama client over plain HTTP (no extra dependencies)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Set


class LLMError(RuntimeError):
    pass


@dataclass
class ChatResponse:
    content: str
    thinking: str = ""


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
            "options": {"temperature": temperature, "num_ctx": num_ctx or self.num_ctx},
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
        try:
            data = self._send_once_more_if_crashed(send, payload, on_token)
        except LLMError as e:
            # Non-thinking models reject the flag: remember that and retry without it.
            if "think" in payload and "think" in str(e).lower():
                self._no_think.add(model)
                payload.pop("think")
                data = self._send_once_more_if_crashed(send, payload, on_token)
            else:
                raise
        msg = data.get("message", {})
        return ChatResponse(content=msg.get("content", ""), thinking=msg.get("thinking", "") or "")

    def _send_once_more_if_crashed(self, send: Any, payload: Dict[str, Any], on_token: Any) -> Dict[str, Any]:
        """Ollama's model process sometimes crashes while loading (on Windows often a CUDA error when
        GPU memory is tight). Unload everything, wait a moment and try once more."""
        try:
            return send(payload, on_token)
        except LLMError as e:
            if "process has terminated" not in str(e) and "CUDA error" not in str(e):
                raise
            for m in self.loaded():
                self.unload(str(m.get("name") or m.get("model") or ""))
            time.sleep(3)
            try:
                return send(payload, on_token)
            except LLMError as e2:
                raise LLMError(f"{e2}\n\nOllama's model process crashed twice loading {payload.get('model')}. "
                               "Restart Ollama (quit it from the system tray and open it again); if it keeps "
                               "happening, update the NVIDIA driver and Ollama, or set OLLAMA_MAX_LOADED_MODELS=1.") from e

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
                        break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise LLMError(f"Ollama HTTP {e.code} on /api/chat: {body}") from e
        except urllib.error.URLError as e:
            raise LLMError(
                f"Can't reach Ollama at {self.base_url} ({e.reason}). Is `ollama serve` running?"
            ) from e
        return {"message": {"content": "".join(content), "thinking": "".join(thinking)}}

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
