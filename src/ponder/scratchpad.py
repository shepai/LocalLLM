"""The loop's working memory: notes gathered, queries run, pages seen, and a trace."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set


@dataclass
class Note:
    id: str
    text: str
    url: str
    title: str
    subquestion: str = ""
    round: int = 1
    meta: Dict[str, Any] = field(default_factory=dict)   # paper metadata when from a paper


@dataclass
class Scratchpad:
    notes: List[Note] = field(default_factory=list)
    queries_done: Set[str] = field(default_factory=set)
    urls_seen: Set[str] = field(default_factory=set)

    def add_note(self, text: str, url: str, title: str, subquestion: str, round_: int,
                 meta: Optional[Dict[str, Any]] = None) -> Note:
        note = Note(f"N{len(self.notes) + 1}", text.strip(), url, title, subquestion, round_, meta or {})
        self.notes.append(note)
        return note

    def note_by_id(self) -> Dict[str, Note]:
        return {n.id: n for n in self.notes}


def render_notes(notes: List[Note]) -> str:
    if not notes:
        return "(no notes gathered)"
    lines = []
    for n in notes:
        lines.append(f"[{n.id}] {n.text}\n      (source: {n.title or n.url} — {n.url})")
    return "\n".join(lines)


EventHandler = Callable[[str, str, Dict[str, Any]], None]


class Trace:
    """Records every step (and every LLM call) so a run can be inspected afterwards."""

    def __init__(self, on_event: Optional[EventHandler] = None):
        self.events: List[Dict[str, Any]] = []
        self.on_event = on_event
        self._t0 = time.time()

    def log(self, stage: str, message: str = "", **data: Any) -> None:
        ev = {"t": round(time.time() - self._t0, 2), "stage": stage, "message": message, **data}
        self.events.append(ev)
        if self.on_event and message:
            self.on_event(stage, message, {**data, "t": ev["t"]})

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.events, f, indent=2, default=_default)


def _default(o: Any) -> Any:
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    if isinstance(o, set):
        return sorted(o)
    return str(o)
