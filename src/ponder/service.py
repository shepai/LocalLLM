"""A thread-safe front door shared by the web server and the Discord bot.

One shared Ollama client, and a queue so several people asking at once don't fight over the
GPU: by default one question runs at a time and the rest wait their turn.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .agent import Message, Researcher, Result
from .config import Config
from .fetch import Fetcher
from .files import InputFile
from .llm import LLM, OllamaClient
from .modes import Mode, ModeSet, Resolved, load_modes, resolve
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
        modes: Optional[ModeSet] = None,
        papers: Optional[SearchBackend] = None,
        openscad: Any = None,
    ):
        self.config = config or Config()
        c = self.config
        self.persona = persona or Persona.load(c.persona_path)
        self.llm = llm or OllamaClient(c.ollama_url, timeout=c.request_timeout,
                                       num_ctx=c.num_ctx, keep_alive=c.keep_alive)
        self.search = search
        self.fetcher = fetcher
        self.modes = modes or load_modes()
        self.papers = papers
        self.openscad = openscad
        self._installed: Optional[List[str]] = None
        self._installed_at = 0.0
        self._slots = threading.BoundedSemaphore(max(1, max_concurrent))
        self._lock = threading.Lock()
        self._waiting = 0

    @property
    def waiting(self) -> int:
        return self._waiting

    # -- modes -------------------------------------------------------------------------
    def installed_models(self, refresh: bool = False) -> Optional[List[str]]:
        """Models Ollama has downloaded (cached for a minute). None if we can't tell."""
        lister = getattr(self.llm, "list_models", None)
        if lister is None:
            return None
        if refresh or self._installed is None or time.time() - self._installed_at > 60:
            try:
                self._installed = list(lister())
                self._installed_at = time.time()
            except Exception:
                return self._installed
        return self._installed

    def resolve_mode(self, mode_id: Optional[str]) -> Tuple[Mode, Resolved]:
        mode = self.modes.get(mode_id)
        return mode, resolve(mode, self.installed_models())

    def config_for(self, mode: Mode, resolved: Resolved, effort: Optional[str]) -> Config:
        """The base config with this mode's models and effort (things you set yourself win)."""
        c = dataclasses.replace(self.config, drafters=list(self.config.drafters))
        for role, name in resolved.models.items():
            if role not in self.config.explicit_models:
                setattr(c, role, name)
        if "model" not in self.config.explicit_models:
            # the mode's main model also drafts, judges and writes unless you chose those yourself
            for role in ("writer_model", "judge_model"):
                if role not in self.config.explicit_models:
                    setattr(c, role, None)
            c.drafters = [dataclasses.replace(d, model=None) if d.model is None else d for d in c.drafters]
        wanted = effort or (None if "effort" in self.config.explicit_models else mode.effort)
        if wanted and wanted != c.effort:
            c = c.with_effort(wanted)
        return c

    def describe_modes(self) -> List[Dict[str, Any]]:
        out = []
        for mid in self.modes.ids():
            mode, res = self.resolve_mode(mid)
            out.append({"id": mid, "name": mode.name, "description": mode.description,
                        "effort": mode.effort, "write_files": mode.write_files, "tools": list(mode.tools),
                        "tier": res.tier, "models": res.models, "missing": res.missing})
        return out

    def ask(
        self,
        question: str,
        history: Optional[List[Message]] = None,
        on_event: Optional[EventHandler] = None,
        on_queue: Optional[Callable[[int], None]] = None,
        effort: Optional[str] = None,
        files: Optional[List[InputFile]] = None,
        output: bool = False,
        mode: Optional[str] = None,
    ) -> Result:
        """Run one question, waiting for a free slot first if needed.
        `effort` ("low" ... "extra") overrides the default effort for this question only."""
        chat_mode, resolved = self.resolve_mode(mode)
        config = self.config_for(chat_mode, resolved, effort)  # raises ValueError for an unknown effort
        if resolved.missing and on_event:
            on_event("models", "not downloaded yet: " + ", ".join(resolved.missing)
                     + " — run `shep models pull`", {})
        elif resolved.tier in ("lite", "mixed") and on_event:
            on_event("models", f"using lite models for {chat_mode.name}: "
                     + ", ".join(sorted(set(resolved.models.values()))), {})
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
                persona=self.persona, on_event=on_event, mode=chat_mode,
                papers=self.papers, openscad=self.openscad,
            )
            return researcher.run(question, history, files, output)
        finally:
            self._slots.release()
