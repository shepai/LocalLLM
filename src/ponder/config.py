"""Configuration for a research run, including the effort presets."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple


@dataclass
class DrafterSpec:
    """One 'voice' that drafts an answer from the gathered notes.

    role        -- key into prompts.ROLES ("analyst", "sceptic", "synthesiser")
    model       -- Ollama model name; None means use Config.model
    temperature -- sampling temperature for this drafter
    """

    role: str = "analyst"
    model: Optional[str] = None
    temperature: float = 0.6


def _two_drafters() -> List[DrafterSpec]:
    return [DrafterSpec("analyst", temperature=0.5), DrafterSpec("sceptic", temperature=0.8)]


def _three_drafters() -> List[DrafterSpec]:
    return _two_drafters() + [DrafterSpec("synthesiser", temperature=0.4)]


ALL_THINK = ("draft", "judge", "write", "direct")

# --- effort presets ---------------------------------------------------------------
# Each preset sets how much work every stage does. Rough cost per research round:
#   pages_per_round model calls to read pages, + one call per drafter, + one judge call.
# "Thinking" (the model reasoning before it answers) is the slowest part, so lower efforts
# switch it off for the stages where it matters least.
EFFORTS: Tuple[str, ...] = ("low", "medium", "high", "extra")

EFFORT_PRESETS: Dict[str, Dict[str, Any]] = {
    # One quick pass: a few pages, whose best excerpts go straight to the writer (no extra call
    # per page), no drafts or judge. No thinking.
    "low": dict(
        max_rounds=1, queries_per_round=2, results_per_query=3, pages_per_round=3,
        chunks_per_page=3, max_notes_in_prompt=20, files_chars=6_000, design_checks=0, design_candidates=1, reference_images=0,
        drafters=list, use_judge=False, think_stages=(), distil_pages=False,
    ),
    # Two drafters and a judge, up to two rounds. No thinking (it's the slowest part).
    "medium": dict(
        max_rounds=2, queries_per_round=3, results_per_query=4, pages_per_round=4,
        chunks_per_page=3, max_notes_in_prompt=30, files_chars=12_000, design_checks=1, design_candidates=1, reference_images=2,
        drafters=_two_drafters, use_judge=True, think_stages=(), distil_pages=True,
    ),
    # The full pipeline: three drafters, up to three rounds; the judge and the final answer think.
    "high": dict(
        max_rounds=3, queries_per_round=4, results_per_query=5, pages_per_round=6,
        chunks_per_page=4, max_notes_in_prompt=40, files_chars=16_000, design_checks=2, design_candidates=2, reference_images=3,
        drafters=_three_drafters, use_judge=True, think_stages=("judge", "write", "direct"),
        distil_pages=True,
    ),
    # Wider and deeper: more queries and pages each round, up to five rounds.
    "extra": dict(
        max_rounds=5, queries_per_round=6, results_per_query=6, pages_per_round=10,
        chunks_per_page=6, max_notes_in_prompt=60, files_chars=24_000, design_checks=3, design_candidates=3, reference_images=4,
        drafters=_three_drafters, use_judge=True, think_stages=ALL_THINK, distil_pages=True,
    ),
}
DEFAULT_EFFORT = "medium"


def _preset_value(value: Any) -> Any:
    # Factories (list, _two_drafters, ...) give each Config its own fresh list.
    return value() if callable(value) else value


@dataclass
class Config:
    # --- effort -------------------------------------------------------------
    # The fields below marked (effort) are set by the preset. Build configs with
    # Config.from_effort("low", ...) so anything you pass yourself overrides the preset.
    effort: str = DEFAULT_EFFORT

    # --- models -----------------------------------------------------------
    model: str = "qwen3:14b"              # main model, used wherever no override is set
    fast_model: Optional[str] = None      # routing, planning, distilling (lots of small calls)
    judge_model: Optional[str] = None     # cross-referencing the drafts
    writer_model: Optional[str] = None    # final answer
    embed_model: Optional[str] = None     # e.g. "nomic-embed-text"; None = keyword (BM25) ranking
    vision_model: Optional[str] = None    # looks at renders in 3D design mode, e.g. "qwen3-vl:8b"
    drafters: List[DrafterSpec] = field(default_factory=_two_drafters)     # (effort)
    use_judge: bool = True                # (effort) cross-check drafts and loop on gaps
    think: bool = True                    # master switch for the model's built-in thinking
    think_stages: Tuple[str, ...] = ()                                     # (effort)
    share_models: str = "auto"            # "auto": one model for every role if they won't fit in
                                          # VRAM together (no swapping); "always"; "never"
    stream: bool = True                   # stream the final answer as it's written

    # --- ollama -----------------------------------------------------------
    ollama_url: str = "http://localhost:11434"
    num_ctx: int = 16384                  # Ollama's default context is small; raise it
    keep_alive: str = "10m"
    request_timeout: float = 900.0

    # --- research loop ----------------------------------------------------
    max_rounds: int = 2                   # (effort)
    queries_per_round: int = 3            # (effort)
    results_per_query: int = 4            # (effort)
    pages_per_round: int = 4              # (effort)
    chunks_per_page: int = 3              # (effort)
    distil_pages: bool = True             # (effort) a model call per page to pull out facts;
                                          # off = the best excerpts go straight to the writer
    chunk_chars: int = 1200
    max_notes_in_prompt: int = 30         # (effort)
    files_chars: int = 12_000             # (effort) attached-file text per prompt; more = excerpts
    design_checks: int = 1                # (effort) 3D design: look-at-the-renders-and-revise rounds
    design_fix_attempts: int = 3          # 3D design: tries at fixing compile errors per version
    design_candidates: int = 1            # (effort) 3D design: drafts written; the best one is kept
    reference_images: int = 2             # (effort) 3D design: web pictures to look up when none are attached
    force_mode: Optional[str] = None      # "direct" or "research" to skip the router

    # --- persona & conversation ------------------------------------------------
    persona_path: Optional[str] = None    # persona.toml (or its folder); None = built-in SHEP
    history_messages: int = 6             # earlier chat messages passed in for follow-ups
    history_chars: int = 1500             # each earlier message is trimmed to this length

    # --- search & fetch ---------------------------------------------------
    search_backend: str = "duckduckgo"    # or "searxng"
    searxng_url: str = "http://localhost:8080"
    fetch_timeout: float = 15.0
    fetch_workers: int = 6
    max_page_bytes: int = 4_000_000
    user_agent: str = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 ponder/0.2"
    )

    # Preset fields you set yourself; changing effort later leaves these alone.
    pinned: FrozenSet[str] = frozenset()
    # Model roles (and "effort") you set yourself, e.g. --model; chat modes leave these alone.
    explicit_models: FrozenSet[str] = frozenset()

    # --- effort helpers ---------------------------------------------------------
    @classmethod
    def from_effort(cls, effort: Optional[str] = None, **overrides: Any) -> "Config":
        """A config for an effort level. Any keyword you pass beats the preset, e.g.
        Config.from_effort("low", max_rounds=2, model="qwen3:8b"). Naming an effort here also
        means chat modes keep it instead of using their own default effort."""
        cfg = cls(**{k: v for k, v in overrides.items() if k != "pinned"})
        pinned = frozenset(overrides) & frozenset(EFFORT_PRESETS[DEFAULT_EFFORT])
        cfg.pinned = cfg.pinned | pinned
        if effort is not None:
            cfg.explicit_models = cfg.explicit_models | {"effort"}
        return cfg.with_effort(effort or DEFAULT_EFFORT)

    def with_effort(self, effort: str) -> "Config":
        """A copy at another effort level, keeping any pinned settings."""
        effort = effort.lower().strip()
        if effort not in EFFORT_PRESETS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}, not {effort!r}")
        new = dataclasses.replace(self, drafters=list(self.drafters))
        for key, value in EFFORT_PRESETS[effort].items():
            if key not in self.pinned:
                setattr(new, key, _preset_value(value))
        new.effort = effort
        return new

    def thinks(self, stage: str) -> bool:
        """Should this stage ("draft", "judge", "write", "direct") use the model's thinking?"""
        return self.think and stage in self.think_stages

    def describe(self) -> str:
        if self.drafters and self.use_judge:
            stages = f"{len(self.drafters)} drafter{'s' if len(self.drafters) != 1 else ''} + judge"
        else:
            stages = "straight to the answer"
        thinking = ", ".join(s for s in self.think_stages) if self.think and self.think_stages else "off"
        return (f"{self.effort} effort: up to {self.max_rounds} round{'s' if self.max_rounds != 1 else ''}, "
                f"{self.pages_per_round} pages/round, {stages}, thinking: {thinking}")

    # helpers --------------------------------------------------------------
    def model_for(self, stage: str) -> str:
        override = {
            "fast": self.fast_model,
            "judge": self.judge_model,
            "writer": self.writer_model,
        }.get(stage)
        return override or self.model
