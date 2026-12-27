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


def fit_context(model: str, wanted: int, vram: float, sizes: Optional[Dict[str, int]]) -> int:
    """The biggest context (up to `wanted`) at which `model` fits in the GPU on its own. If even the
    smallest doesn't fit, it's going to run partly on the CPU anyway: keep what was asked for."""
    from .gpu import need_gb
    steps = [s for s in (32768, 24576, 16384, 12288, 8192, 6144, 4096) if s <= wanted] or [wanted]
    if wanted not in steps:
        steps.insert(0, wanted)
    for ctx in steps:
        need = need_gb([model], ctx, sizes)
        if need is None:
            return wanted                  # size unknown: don't guess
        if need <= vram * 0.97:
            return ctx
    return wanted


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
        pymesh: Any = None,
        images: Any = None,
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
        self.pymesh = pymesh
        self.images = images
        self._installed: Optional[List[str]] = None
        self._installed_at = 0.0
        self._sizes: Optional[Dict[str, int]] = None
        self._warned_spill: set = set()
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

    def model_sizes(self) -> Optional[Dict[str, int]]:
        getter = getattr(self.llm, "model_sizes", None)
        if getter is None:
            return None
        if self._sizes is None or time.time() - getattr(self, "_sizes_at", 0.0) > 60:
            try:
                self._sizes = getter()
                self._sizes_at = time.time()
            except Exception:
                pass
        return self._sizes

    def _set_swapping(self, c: Config) -> None:
        """Tell the Ollama client to unload a model before loading one it doesn't fit beside."""
        if not hasattr(self.llm, "swap"):
            return
        try:
            from .gpu import detect_vram_gb, fits
            vram = detect_vram_gb()
            sizes = self.model_sizes()
        except Exception:
            return
        if not vram:
            self.llm.swap = None
            return
        ctx = c.num_ctx
        self.llm.swap = lambda a, b: not fits([a, b], ctx, vram, sizes)
        if hasattr(self.llm, "fit_ctx") and "num_ctx" not in c.explicit_models:
            self.llm.fit_ctx = lambda model, wanted: fit_context(model, wanted, vram, sizes)

    def _share_note(self, c: Config) -> Optional[str]:
        """If the main and fast models won't fit in VRAM together, use the main model for both
        so Ollama doesn't swap models on every step. Returns a note saying so, or None."""
        fast = c.fast_model
        if c.share_models == "never" or not fast or fast == c.model:
            return None
        if "fast_model" in self.config.explicit_models:
            return None
        if c.share_models != "always":
            from .gpu import detect_vram_gb, fits
            vram = detect_vram_gb()
            ok = fits([c.model, fast], c.num_ctx, vram, self.model_sizes())
            if ok is None or ok:
                return None
            note = (f"{c.model} and {fast} don't both fit in your {vram or 0:.0f} GB GPU, so "
                    f"{c.model} does every step (no swapping)")
        else:
            note = f"{c.model} does every step"
        c.fast_model = c.model
        return note

    def config_for(self, mode: Mode, resolved: Resolved, effort: Optional[str]) -> Config:
        """The base config with this mode's models and effort (things you set yourself win)."""
        c = dataclasses.replace(self.config, drafters=list(self.config.drafters))
        for role, name in resolved.models.items():
            if role not in self.config.explicit_models:
                setattr(c, role, name)
        if mode.num_ctx and "num_ctx" not in self.config.explicit_models:
            c.num_ctx = mode.num_ctx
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

    def check_spill(self, on_event: Optional[EventHandler] = None) -> List[str]:
        """Warn (once per model) when a loaded model is partly running on the CPU."""
        getter = getattr(self.llm, "loaded", None)
        if getter is None:
            return []
        try:
            loaded = getter()
        except Exception:
            return []
        notes = []
        for m in loaded:
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            if size and vram < size * 0.9 and m["name"] not in self._warned_spill:
                self._warned_spill.add(m["name"])
                cpu = round(100 * (1 - vram / size))
                notes.append(f"{m['name']} is running {cpu}% on the CPU, which is slow. Try the lite "
                             f"models (shep models pull --lite) or see 'Speed' in the README.")
        for n in notes:
            if on_event:
                on_event("models", n, {})
        return notes

    def describe_modes(self) -> List[Dict[str, Any]]:
        out = []
        for mid in self.modes.ids():
            mode, res = self.resolve_mode(mid)
            out.append({"id": mid, "name": mode.name, "description": mode.description,
                        "effort": mode.effort, "write_files": mode.write_files, "tools": list(mode.tools),
                        "tier": res.tier, "tiers": res.tiers, "main_tier": res.tiers.get("model", res.tier),
                        "models": res.models, "missing": res.missing})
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
        on_token: Optional[Any] = None,
        personality: Optional[Dict[str, Any]] = None,
        use_name: bool = True,
        workspace: Optional[Any] = None,
        cancel: Optional[Any] = None,
    ) -> Result:
        """Run one question, waiting for a free slot first if needed.
        `cancel` (a threading.Event): set it to stop the question; ask() then raises cancel.Stopped.
        `effort` ("low" ... "extra") overrides the default effort for this question only.
        `personality` is the settings screen's {"traits", "user_name", "extra"} (use_name=False ignores the name)."""
        from .cancel import check, guarded
        on_event = guarded(on_event, cancel) if cancel is not None else on_event
        if hasattr(self.llm, "on_note"):
            self.llm.on_note = (lambda text: on_event("models", text, {})) if on_event else None
        on_token = guarded(on_token, cancel) if (cancel is not None and on_token) else on_token
        persona = self.persona.customised(personality, use_name=use_name)
        chat_mode, resolved = self.resolve_mode(mode)
        config = self.config_for(chat_mode, resolved, effort)  # raises ValueError for an unknown effort
        share_note = self._share_note(config)
        self._set_swapping(config)
        if resolved.missing and on_event:
            on_event("models", "not downloaded yet: " + ", ".join(resolved.missing)
                     + " — run `shep models pull`", {})
        elif resolved.tier in ("lite", "mid", "mixed", "older") and on_event:
            label = {"mid": "mid", "lite": "lite", "older": "older"}.get(resolved.tier, "a mix of tiers")
            on_event("models", f"using {label} models for {chat_mode.name}: "
                     + ", ".join(sorted(set(resolved.models.values()))), {})
            if "older" in resolved.tiers.values():
                on_event("models", "some of these are from an older SHEP version: `shep models pull --mid` "
                         "(or --lite / full) gets the newer ones", {})
        if share_note and on_event:
            on_event("models", share_note, {})
        if on_event and hasattr(self.llm, "context_for"):
            main = config.model
            got = self.llm.context_for(main, config.num_ctx)
            if got < config.num_ctx:
                caps: Dict[str, int] = getattr(self.llm, "ctx_caps", dict)()
                why = ("it crashed at a bigger one before" if caps.get(main) == got
                       else "that's what fits on your GPU")
                on_event("models", f"{main} uses a {got // 1024}K context ({why}); "
                         f"the mode asks for {config.num_ctx // 1024}K", {})
        if not self._slots.acquire(blocking=False):
            with self._lock:
                self._waiting += 1
                position = self._waiting
            if on_queue:
                on_queue(position)
            try:
                while not self._slots.acquire(timeout=0.5):
                    check(cancel)          # stopped while waiting its turn
            finally:
                with self._lock:
                    self._waiting -= 1
        try:
            researcher = Researcher(
                config, llm=self.llm, search=self.search, fetcher=self.fetcher,
                persona=persona, on_event=on_event, mode=chat_mode,
                papers=self.papers, openscad=self.openscad, pymesh=self.pymesh, images=self.images, on_token=on_token,
                workspace=workspace, cancel=cancel,
            )
            result = researcher.run(question, history, files, output)
            for note in self.check_spill(None):
                if result.trace is not None:
                    result.trace.log("models", note)   # also reaches on_event
            return result
        finally:
            self._slots.release()
