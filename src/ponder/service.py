"""A thread-safe front door shared by the web server and the Discord bot.

One shared Ollama client, and a queue so several people asking at once don't fight over the
GPU: by default one question runs at a time and the rest wait their turn.
"""
from __future__ import annotations

import threading
from typing import Callable, List, Optional

from .agent import Message, Researcher, Result
from .config import Config
from .fetch import Fetcher
from .llm import LLM, OllamaClient
from .persona import Persona
from .scratchpad import EventHandler
from .search import SearchBackend


class Assistant:
    def __init__(
        self,
        config: Optional[Config] = None,
        *,
        persona: Optional[Persona] = None,
        llm: Optional[LLM] = None,
        search: Optional[SearchBackend] = None,
        fetcher: Optional[Fetcher] = None,
        max_concurrent: int = 1,
    ):
        self.config = config or Config()
        c = self.config
        self.persona = persona or Persona.load(c.persona_path)
        self.llm = llm or OllamaClient(c.ollama_url, timeout=c.request_timeout,
                                       num_ctx=c.num_ctx, keep_alive=c.keep_alive)
        self.search = search
        self.fetcher = fetcher
        self._slots = threading.BoundedSemaphore(max(1, max_concurrent))
        self._lock = threading.Lock()
        self._waiting = 0

    @property
    def waiting(self) -> int:
        return self._waiting

    def ask(
        self,
        question: str,
        history: Optional[List[Message]] = None,
        on_event: Optional[EventHandler] = None,
        on_queue: Optional[Callable[[int], None]] = None,
        effort: Optional[str] = None,
    ) -> Result:
        """Run one question, waiting for a free slot first if needed.
        `effort` ("low" ... "extra") overrides the default effort for this question only."""
        config = self.config
        if effort and effort != config.effort:
            config = config.with_effort(effort)  # raises ValueError for an unknown level
        if not self._slots.acquire(blocking=False):
            with self._lock:
                self._waiting += 1
                position = self._waiting
            if on_queue:
                on_queue(position)
            try:
                self._slots.acquire()
            finally:
                with self._lock:
                    self._waiting -= 1
        try:
            researcher = Researcher(
                config, llm=self.llm, search=self.search, fetcher=self.fetcher,
                persona=self.persona, on_event=on_event,
            )
            return researcher.run(question, history)
        finally:
            self._slots.release()
