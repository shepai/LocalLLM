"""Configuration for a research run."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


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


def _default_drafters() -> List[DrafterSpec]:
    return [
        DrafterSpec("analyst", temperature=0.5),
        DrafterSpec("sceptic", temperature=0.8),
        DrafterSpec("synthesiser", temperature=0.4),
    ]


@dataclass
class Config:
    # --- models -----------------------------------------------------------
    model: str = "qwen3:14b"              # main model, used wherever no override is set
    fast_model: Optional[str] = None      # routing, planning, distilling (lots of small calls)
    judge_model: Optional[str] = None     # cross-referencing the drafts
    writer_model: Optional[str] = None    # final answer
    embed_model: Optional[str] = None     # e.g. "nomic-embed-text"; None = keyword (BM25) ranking
    drafters: List[DrafterSpec] = field(default_factory=_default_drafters)
    think: bool = True                    # use the model's built-in thinking for draft/judge/write

    # --- ollama -----------------------------------------------------------
    ollama_url: str = "http://localhost:11434"
    num_ctx: int = 16384                  # Ollama's default context is small; raise it
    keep_alive: str = "10m"
    request_timeout: float = 900.0

    # --- research loop ----------------------------------------------------
    max_rounds: int = 3
    queries_per_round: int = 4
    results_per_query: int = 5
    pages_per_round: int = 6
    chunks_per_page: int = 4
    chunk_chars: int = 1200
    max_notes_in_prompt: int = 40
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
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 ponder/0.1"
    )

    # helpers --------------------------------------------------------------
    def model_for(self, stage: str) -> str:
        override = {
            "fast": self.fast_model,
            "judge": self.judge_model,
            "writer": self.writer_model,
        }.get(stage)
        return override or self.model
