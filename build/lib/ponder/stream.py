"""Clean model output, for finished answers and while they stream in.

Thinking models sometimes put their reasoning in the reply itself instead of Ollama's separate
"thinking" field:  "<think>…</think> answer",  or with the opening tag left out
("…reasoning…</think> answer"), or cut off mid-thought ("answer <think>…"). strip_reasoning()
handles all three. LiveAnswer turns a growing stream of tokens into what the user should see:
no reasoning, file blocks collapsed to their names, and citations numbered as they appear (the
same numbers the finished answer gets).
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

_TAGS = "think|thinking|reasoning"
_PAIRED = re.compile(rf"<({_TAGS})>.*?</\1>", re.S | re.I)
_CLOSE = re.compile(rf"</({_TAGS})>", re.I)
_OPEN = re.compile(rf"<({_TAGS})>", re.I)


def strip_reasoning(text: str) -> str:
    """Remove a model's inline reasoning, however it was tagged."""
    t = _PAIRED.sub("", text or "")
    closes = list(_CLOSE.finditer(t))
    if closes:                       # closing tag without an opening one: reasoning came first
        t = t[closes[-1].end():]
    m = _OPEN.search(t)
    if m:                            # opened but never closed: everything after is reasoning
        t = t[:m.start()]
    return t.strip()


# How leaked reasoning usually starts. Text that opens like this is held back until we know
# whether a closing </think> follows (then it was reasoning) or not (then it was the answer).
_REASONING_START = re.compile(
    r"^\s*(okay|ok|alright|all right|hmm+|so,? (the user|i|let)|let me|let's (see|think|figure)|"
    r"the user (is|wants|asked|asks|has)|first,? i|i need to|i should|i will need|wait)\b", re.I)
HOLD_LIMIT = 4000   # give up holding back after this many characters (it's the answer after all)

_PARTIAL_TAG = re.compile(r"<[/a-zA-Z<]{0,12}$")          # "<", "<thi", "</think", "<<<FI" at the end
_FILE_DONE = re.compile(r"<<<FILE\s+(.+?)\s*>>>.*?<<<END FILE>>>", re.S)
_FILE_OPEN = re.compile(r"<<<FILE\s+(.+?)\s*>>>.*$", re.S)
_PARTIAL_CITE = re.compile(r"\[[NF0-9,\s]*$")             # "[N1, N" at the end


def render_partial(raw: str, renumber: Optional[Callable[[str], str]] = None) -> str:
    """What to show for an answer that is still being written."""
    t = _PAIRED.sub("", raw)
    closes = list(_CLOSE.finditer(t))
    if closes:
        t = t[closes[-1].end():]
    m = _OPEN.search(t)
    if m:
        t = t[:m.start()]
    t = _FILE_DONE.sub(lambda mm: f"`{mm.group(1).strip()}`", t)
    t = _FILE_OPEN.sub(lambda mm: f"`{mm.group(1).strip()}` (writing…)", t)
    t = _PARTIAL_TAG.sub("", t)
    t = _PARTIAL_CITE.sub("", t)
    if renumber:
        t = renumber(t)
    return t.lstrip()


class LiveAnswer:
    """Feed it raw token deltas; it calls emit(text, reset) with what to add to the screen.
    reset=True means "clear what you've shown so far, then show text" (e.g. reasoning that
    leaked out turned out to be reasoning once its closing tag arrived)."""

    def __init__(self, emit: Callable[[str, bool], None], renumber: Optional[Callable[[str], str]] = None,
                 min_step: int = 12):
        self.emit = emit
        self.renumber = renumber
        self.raw = ""
        self.shown = ""
        self.min_step = min_step
        self._since = 0

    def feed(self, delta: str) -> None:
        if not delta:
            return
        self.raw += delta
        self._since += len(delta)
        if self._since >= self.min_step or "\n" in delta or "]" in delta:
            self._update()

    def _holding(self) -> bool:
        return (not self.shown and not _CLOSE.search(self.raw) and len(self.raw) < HOLD_LIMIT
                and bool(_REASONING_START.match(self.raw)))

    def _update(self, final: bool = False) -> None:
        self._since = 0
        if not final and self._holding():
            return
        view = render_partial(self.raw, self.renumber)
        if view == self.shown:
            return
        if view.startswith(self.shown):
            self.emit(view[len(self.shown):], False)
        else:
            self.emit(view, True)
        self.shown = view

    def finish(self) -> str:
        self._update(final=True)
        return self.shown


def collect(chunks: List[Tuple[str, bool]]) -> str:
    """Replay emitted (text, reset) pairs into the final screen text (handy for tests)."""
    out = ""
    for text, reset in chunks:
        out = text if reset else out + text
    return out


TokenHandler = Callable[[str, bool], None]
