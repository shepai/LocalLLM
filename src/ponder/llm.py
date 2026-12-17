"""Minimal Ollama client over plain HTTP (no extra dependencies)."""
from __future__ import annotations

import json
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
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.7,
        schema: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
    ) -> ChatResponse:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx},
        }
        if schema is not None:
            payload["format"] = schema
        if think is not None and model not in self._no_think:
            payload["think"] = think
        try:
            data = self._request("POST", "/api/chat", payload)
        except LLMError as e:
            # Non-thinking models reject the flag: remember that and retry without it.
            if "think" in payload and "think" in str(e).lower():
                self._no_think.add(model)
                payload.pop("think")
                data = self._request("POST", "/api/chat", payload)
            else:
                raise
        msg = data.get("message", {})
        return ChatResponse(content=msg.get("content", ""), thinking=msg.get("thinking", "") or "")

    def embed(self, model: str, texts: List[str]) -> List[List[float]]:
        data = self._request(
            "POST", "/api/embed", {"model": model, "input": texts, "keep_alive": self.keep_alive}
        )
        return data.get("embeddings", [])
