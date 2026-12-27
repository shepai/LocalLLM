"""The research loop.

    route -> plan -> [search -> fetch & distil -> draft xN -> judge -> solved?] -> write
                       ^------------------- follow-up queries ------------------'

Attached files (files=...) are given to every stage that answers, and cited like web sources.
With output=True the model may write files, which come back in Result.files.
"""
from __future__ import annotations

import base64
import datetime as _dt
import json
import re
import urllib.parse
from pathlib import Path
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import prompts as P
from .config import Config, DrafterSpec
from .fetch import Fetcher, Page
from .files import InputFile, OutputFile, describe_inputs, parse_file_blocks, write_outputs
from .llm import LLM, OllamaClient
from .persona import Persona
from .modes import Mode
from .scratchpad import EventHandler, Note, Scratchpad, Trace, render_notes
from .search import SearchBackend, SearchResult, make_search
from .stream import LiveAnswer, TokenHandler, strip_reasoning
from .text import bm25_scores, chunk_text, cosine, parse_json, top_k


# --- results ---------------------------------------------------------------------
@dataclass
class Source:
    number: int
    title: str
    url: str
    kind: str = "web"     # "web", "paper" or "file" (an attached file; title is its path)
    meta: Dict[str, Any] = field(default_factory=dict)   # paper metadata (authors, year, DOI...)


@dataclass
class Draft:
    role: str
    model: str
    text: str


@dataclass
class Result:
    question: str
    answer: str
    mode: str
    sources: List[Source] = field(default_factory=list)
    rounds: int = 0
    notes: List[Note] = field(default_factory=list)
    drafts: List[Draft] = field(default_factory=list)
    review: Dict[str, Any] = field(default_factory=dict)
    trace: Optional[Trace] = None
    effort: str = ""
    elapsed: float = 0.0          # seconds
    files: List[OutputFile] = field(default_factory=list)      # files the model wrote
    inputs: List[str] = field(default_factory=list)            # paths of attached files
    file_problems: List[str] = field(default_factory=list)     # e.g. refused unsafe paths
    chat_mode: str = ""                                        # the chat mode it ran in

    @property
    def bibtex(self) -> str:
        """BibTeX for every cited paper (research mode)."""
        from .papers import to_bibtex
        return to_bibtex([s.meta for s in self.sources if s.kind == "paper" and s.meta])

    def save_files(self, folder: str, force: bool = False) -> List[str]:
        """Write the output files under `folder` (never outside it). Returns the paths written."""
        return [str(p) for p in write_outputs(self.files, folder, force=force)]

    def timing(self) -> str:
        m, s = divmod(int(round(self.elapsed)), 60)
        took = f"{m}m {s:02d}s" if m else f"{s}s"
        return f"{self.effort} effort · {took}" if self.effort else took

    def format(self) -> str:
        """Answer followed by a numbered source list."""
        if not self.sources:
            return self.answer
        return self.answer + "\n\n" + self.sources_text()

    def sources_text(self) -> str:
        if not self.sources:
            return ""
        lines = ["Sources:"]
        for s in self.sources:
            if s.kind == "file":
                lines.append(f"[{s.number}] {s.title} (attached file)")
            else:
                lines.append(f"[{s.number}] {s.title} — {s.url}" if s.title else f"[{s.number}] {s.url}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format()

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly summary (used by the web server)."""
        return {
            "question": self.question,
            "answer": self.answer,
            "mode": self.mode,
            "rounds": self.rounds,
            "sources": [{"number": s.number, "title": s.title, "url": s.url, "kind": s.kind}
                        for s in self.sources],
            "review": self.review,
            "effort": self.effort,
            "elapsed": round(self.elapsed, 1),
            "inputs": self.inputs,
            "files": [{"path": f.path, "size": f.size, "kind": f.kind,
                       **({"preview": f.content[:20000]} if not f.is_binary else {})} for f in self.files],
            "file_problems": self.file_problems,
            "chat_mode": self.chat_mode,
            "bibtex": self.bibtex,
        }


@dataclass
class _Hit:
    result: SearchResult
    query: str
    subquestion: str


# --- helpers ---------------------------------------------------------------------
_CITE = re.compile(r"\[([NF]\d+(?:\s*,\s*[NF]\d+)*)\]")


def renumber_citations(text: str, notes: List[Note],
                       files: Optional[List[InputFile]] = None) -> Tuple[str, List[Source]]:
    """Turn note and file citations ([N3, F1]) into numbered source citations ([1, 2])."""
    by_id: Dict[str, Tuple[str, Source]] = {}
    for n in notes:
        by_id[n.id] = (n.url, Source(0, n.title, n.url, "paper" if n.meta else "web", n.meta))
    for f in files or []:
        by_id[f.id] = ("file:" + f.path, Source(0, f.path, "", "file"))
    key_num: Dict[str, int] = {}
    sources: List[Source] = []

    def repl(m: "re.Match[str]") -> str:
        nums: List[int] = []
        for cid in re.split(r"\s*,\s*", m.group(1)):
            if cid not in by_id:
                continue
            key, src = by_id[cid]
            if key not in key_num:
                key_num[key] = len(sources) + 1
                sources.append(Source(key_num[key], src.title, src.url, src.kind, src.meta))
            if key_num[key] not in nums:
                nums.append(key_num[key])
        return "[" + ", ".join(map(str, nums)) + "]" if nums else ""

    return _CITE.sub(repl, text), sources


def _strip_think_tags(text: str) -> str:
    # Some models put their reasoning in the reply itself; see stream.strip_reasoning.
    return strip_reasoning(text)


Message = Dict[str, str]


def clean_history(history: Optional[List[Message]], max_messages: int, max_chars: int) -> List[Message]:
    """Keep the last few user/assistant messages, trimmed, in Ollama's chat format."""
    out: List[Message] = []
    recent = list(history or [])[-max_messages:] if max_messages > 0 else []
    for m in recent:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = str(m.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            if len(content) > max_chars:
                content = content[:max_chars] + " …"
            out.append({"role": role, "content": content})
    return out


def render_history(history: List[Message], name: str = "Assistant") -> str:
    who = {"user": "User", "assistant": name}
    return "\n".join(f"{who[m['role']]}: {m['content']}" for m in history)


# --- the agent -------------------------------------------------------------------
class Researcher:
    def __init__(
        self,
        config: Optional[Config] = None,
        *,
        llm: Optional[LLM] = None,
        search: Optional[SearchBackend] = None,
        fetcher: Optional[Fetcher] = None,
        persona: Optional[Persona] = None,
        on_event: Optional[EventHandler] = None,
        mode: Optional[Mode] = None,
        papers: Optional[SearchBackend] = None,
        openscad: Any = None,
        on_token: Optional[TokenHandler] = None,
        pymesh: Any = None,
        images: Any = None,
        workspace: Any = None,
        cancel: Any = None,
    ):
        self.config = config or Config()
        c = self.config
        self.persona = persona or Persona.load(c.persona_path)
        self.mode = mode                  # chat mode (prompt, tools); None = plain assistant
        self._papers = papers             # paper search for research mode (created lazily)
        self._openscad = openscad         # OpenSCAD runner for 3D design mode (created lazily)
        self._pymesh = pymesh             # Python mesh-script runner for 3D design mode (created lazily)
        self._images = images             # image search for 3D design references (created lazily)
        self.workspace = workspace        # folder (Path) where code runs; None = a new one per question
        self.cancel = cancel              # threading.Event: set to stop (see cancel.py)
        self._refs: List[Any] = []        # reference pictures for this design
        self._breakdown: Dict[str, Any] = {}
        self.on_token = on_token          # on_token(text, reset): the final answer as it's written
        self.llm = llm or OllamaClient(
            c.ollama_url, timeout=c.request_timeout, num_ctx=c.num_ctx, keep_alive=c.keep_alive
        )
        self._search = search  # created lazily so direct-mode runs need no search package
        self.fetcher = fetcher or Fetcher(c.fetch_timeout, c.max_page_bytes, c.user_agent)
        self.on_event = on_event
        self.files: List[InputFile] = []
        self.output = False
        self._files_ctx: Optional[str] = None
        self._original = ""

    def _uses(self, tool: str) -> bool:
        return bool(self.mode and self.mode.uses(tool))

    @property
    def search(self) -> SearchBackend:
        if self._uses("papers") and not getattr(self, "_mixed", None):
            from .papers import MixedSearch, PaperSearch
            c = self.config
            web = self._search
            factory = None if web is not None or not self._uses("web") else (
                lambda: make_search(c.search_backend, c.searxng_url, c.fetch_timeout))
            self._mixed = MixedSearch(self._papers or PaperSearch(), web if self._uses("web") else None, factory)
        if getattr(self, "_mixed", None):
            return self._mixed
        if self._search is None:
            c = self.config
            self._search = make_search(c.search_backend, c.searxng_url, c.fetch_timeout)
        return self._search

    @property
    def openscad(self) -> Any:
        if self._openscad is None:
            from .cad import OpenSCAD
            self._openscad = OpenSCAD()
        return self._openscad

    @property
    def pymesh(self) -> Any:
        if self._pymesh is None:
            from .mesh import PythonMesh
            self._pymesh = PythonMesh()
        return self._pymesh

    @property
    def image_search(self) -> Any:
        if self._images is None:
            from .references import DuckDuckGoImages
            try:
                self._images = DuckDuckGoImages()
            except ImportError:
                self._images = False
        return self._images or None

    def _designs(self) -> bool:
        return self._uses("openscad") or self._uses("python")

    # ----- LLM wrappers ----------------------------------------------------------
    def _today(self) -> str:
        return _dt.date.today().isoformat()

    def _llm_options(self) -> Dict[str, Any]:
        return {"num_ctx": self.config.num_ctx} if getattr(self.llm, "supports_options", False) else {}

    def _ask(self, stage: str, model: str, system: str, user: str, *, temperature: float = 0.6,
             think: Optional[bool] = None, history: Optional[List[Message]] = None,
             stream: bool = False, images: Optional[List[bytes]] = None,
             max_tokens: Optional[int] = None) -> str:
        last: Dict[str, Any] = {"role": "user", "content": user}
        if images:
            last["images"] = [base64.b64encode(b).decode() for b in images]
        messages = [{"role": "system", "content": system}, *(history or []), last]
        live = None
        extra = self._llm_options()
        if max_tokens and extra:
            extra["max_tokens"] = max_tokens
        if stream and self.on_token and self.config.stream and getattr(self.llm, "supports_streaming", False):
            emit = self.on_token
            live = LiveAnswer(emit, lambda text: renumber_citations(text, self.pad.notes, self.files)[0])
            said_thinking = [False]

            def on_token(text: str, kind: str) -> None:
                if kind == "thinking":
                    if not said_thinking[0]:
                        said_thinking[0] = True
                        self.trace.log(stage, "thinking before it answers…")
                    return
                live.feed(text)
            extra["on_token"] = on_token
        resp = self.llm.chat(model, messages, temperature=temperature, think=think, **extra)
        if not _strip_think_tags(resp.content).strip() and (resp.thinking or max_tokens):
            # it spent the whole budget thinking (some models ignore think=False): once more with room
            self.trace.log(stage, f"{model} gave an empty reply: asking again with more room")
            if "max_tokens" in extra:
                extra["max_tokens"] = max(2500, 2 * int(extra["max_tokens"]))
            resp = self.llm.chat(model, messages, temperature=temperature, think=think, **extra)
        if live is not None:
            live.finish()
        text = _strip_think_tags(resp.content)
        if not text.strip() and resp.thinking.strip():
            self.trace.log(stage, f"{model} only thought out loud: using the end of its thinking")
            text = resp.thinking.strip()[-1500:]
        self.trace.log(stage, "", kind="llm", model=model, system=system, user=user,
                       thinking=resp.thinking, output=text)
        return text

    def _ask_json(self, stage: str, model: str, system: str, user: str, schema: Dict[str, Any], *,
                  temperature: float = 0.2, think: Optional[bool] = False,
                  images: Optional[List[bytes]] = None, max_tokens: Optional[int] = None) -> Dict[str, Any]:
        first: Dict[str, Any] = {"role": "user", "content": user}
        if images:
            first["images"] = [base64.b64encode(b).decode() for b in images]
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system}, first]
        for attempt in range(2):
            opts = self._llm_options()
            if max_tokens and opts:
                opts["max_tokens"] = max_tokens
            resp = self.llm.chat(model, messages, temperature=temperature, schema=schema, think=think, **opts)
            text = _strip_think_tags(resp.content)
            if not text.strip() and "max_tokens" in opts:
                self.trace.log(stage, f"{model} gave an empty reply: asking again with more room")
                opts["max_tokens"] = max(2500, 2 * int(opts["max_tokens"]))
                max_tokens = opts["max_tokens"]
                resp = self.llm.chat(model, messages, temperature=temperature, schema=schema, think=think, **opts)
                text = _strip_think_tags(resp.content)
            data = parse_json(text)
            self.trace.log(stage, "", kind="llm", model=model, system=system, user=user,
                           thinking=resp.thinking, output=text, attempt=attempt)
            if isinstance(data, dict):
                return data
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "That wasn't valid JSON. Reply with only the JSON object."},
            ]
        self.trace.log(stage, "model did not return valid JSON; using defaults")
        return {}

    # ----- stages ----------------------------------------------------------------
    def route(self, question: str, history: Optional[List[Message]] = None) -> Tuple[str, str]:
        """Return (mode, standalone question)."""
        forced = self.config.force_mode if self.config.force_mode in ("direct", "research") else None
        if forced and not history and not self.files and not self._designs():
            return forced, question  # nothing to resolve, skip the call
        if history:
            user = (f"Conversation so far:\n{render_history(history, self.persona.name)}\n\n"
                    f"Latest message: {question}")
        else:
            user = f"Latest message: {question}"
        if self.files:
            user += f"\n\nThe user attached these files:\n{describe_inputs(self.files)}"
        design = self._designs()
        system = P.ROUTE_SYSTEM.format(today=self._today(), name=self.persona.name,
                                       creator=self.persona.creator or "its creator")
        schema = P.ROUTE_SCHEMA
        if design:
            system += "\n\n" + P.ROUTE_DESIGN_NOTE
            schema = json.loads(json.dumps(P.ROUTE_SCHEMA))
            schema["properties"]["mode"]["enum"] = ["design", "direct", "research"]
        data = self._ask_json("route", self.config.model_for("fast"), system, user, schema)
        allowed = ("design", "direct", "research") if design else ("direct", "research")
        mode = forced or data.get("mode", "design" if design else "research")
        mode = mode if mode in allowed else ("design" if design else "research")
        standalone = str(data.get("standalone_question") or "").strip() or question
        self.trace.log("route", f"{mode} — {data.get('reason', '')}".strip(" —"))
        if standalone != question:
            self.trace.log("route", f"read as: {standalone}")
        return mode, standalone

    def plan(self, question: str, gaps: Optional[List[str]] = None) -> List[Tuple[str, str]]:
        """Return (subquestion, query) pairs, skipping queries already run."""
        c = self.config
        if gaps is None:
            system = P.PLAN_SYSTEM.format(today=self._today(), max_queries=c.queries_per_round)
            user = f"Question: {question}"
        else:
            system = P.FOLLOWUP_SYSTEM.format(today=self._today(), max_queries=c.queries_per_round)
            done = "\n".join(f"- {q}" for q in sorted(self.pad.queries_done)) or "(none)"
            missing = "\n".join(f"- {g}" for g in gaps)
            user = f"Question: {question}\n\nStill missing:\n{missing}\n\nQueries already run:\n{done}"
        if self.files:
            user += ("\n\nThe user attached these files; search the web only for what they're "
                     f"unlikely to cover:\n{describe_inputs(self.files)}")
        data = self._ask_json("plan", c.model_for("fast"), system, user, P.PLAN_SCHEMA)

        pairs: List[Tuple[str, str]] = []
        seen = {q.lower().strip() for q in self.pad.queries_done}
        names = [re.escape(f.path.rsplit("/", 1)[-1]) for f in self.files] + [re.escape(f.id) for f in self.files]
        strip = re.compile(r"\b(" + "|".join(names) + r")\b", re.I) if names else None
        for sq in data.get("subquestions", []) or []:
            sub = str(sq.get("question", "")).strip() or question
            for q in sq.get("queries", []) or []:
                q = str(q).strip()
                if strip:   # a search engine knows nothing about the user's own files
                    q = " ".join(strip.sub(" ", q).split())
                    if len(q) < 4:
                        continue
                if q and q.lower() not in seen:
                    seen.add(q.lower())
                    pairs.append((sub, q))
        if not pairs and gaps is None:
            pairs = [(question, question)]  # fall back to searching the question itself
        pairs = pairs[: c.queries_per_round]
        self.trace.log("plan", f"{len(pairs)} queries: " + "; ".join(q for _, q in pairs))
        return pairs

    def run_searches(self, pairs: List[Tuple[str, str]]) -> List[_Hit]:
        """Search each query, then pick pages round-robin across queries so each gets coverage."""
        per_query: List[List[_Hit]] = []
        for sub, q in pairs:
            self.pad.queries_done.add(q)
            try:
                results = self.search.search(q, self.config.results_per_query)
            except Exception as e:
                self.trace.log("search", f"'{q}' failed: {e}")
                results = []
            self.trace.log("search", f"'{q}' → {len(results)} results",
                           results=[r.url for r in results])
            per_query.append([_Hit(r, q, sub) for r in results])

        picked: List[_Hit] = []
        urls = set(self.pad.urls_seen)
        i = 0
        while len(picked) < self.config.pages_per_round and any(i < len(h) for h in per_query):
            for hits in per_query:
                if i < len(hits) and hits[i].result.url not in urls:
                    urls.add(hits[i].result.url)
                    picked.append(hits[i])
                    if len(picked) >= self.config.pages_per_round:
                        break
            i += 1
        return picked

    def _rank_chunks(self, query: str, chunks: List[str], k: int) -> List[str]:
        if len(chunks) <= k:
            return chunks
        c = self.config
        if c.embed_model:
            try:
                vecs = self.llm.embed(c.embed_model, [query] + chunks)
                scores = [cosine(vecs[0], v) for v in vecs[1:]]
                return [chunks[i] for i in top_k(scores, k)]
            except Exception as e:
                self.trace.log("distil", f"embedding failed, using keyword ranking: {e}")
        return [chunks[i] for i in top_k(bm25_scores(query, chunks), k)]

    def distil(self, question: str, hit: _Hit, page: Page, round_: int) -> List[Note]:
        c = self.config
        chunks = chunk_text(page.text, c.chunk_chars)
        best = self._rank_chunks(f"{hit.subquestion} {question}", chunks, c.chunks_per_page)
        excerpt = "\n\n...\n\n".join(best)
        title = page.title or hit.result.title
        user = (
            f"Question: {question}\nSub-question: {hit.subquestion}\n\n"
            f'<source title="{title}" url="{page.url}">\n{excerpt}\n</source>'
        )
        data = self._ask_json("distil", c.model_for("fast"), P.DISTIL_SYSTEM, user, P.DISTIL_SCHEMA)
        facts = [str(f).strip() for f in data.get("facts", []) or [] if str(f).strip()]
        return [self.pad.add_note(f, page.url, title, hit.subquestion, round_, hit.result.meta) for f in facts]

    def excerpt_notes(self, question: str, hit: _Hit, page: Page, round_: int) -> List[Note]:
        """Low effort: the page's most relevant excerpts become notes directly (no model call)."""
        c = self.config
        best = self._rank_chunks(f"{hit.subquestion} {question}", chunk_text(page.text, c.chunk_chars),
                                 max(1, c.chunks_per_page - 1))
        title = page.title or hit.result.title
        return [self.pad.add_note(" ".join(ch.split())[:700], page.url, title, hit.subquestion, round_,
                                  hit.result.meta) for ch in best if ch.strip()]

    def gather(self, question: str, pairs: List[Tuple[str, str]], round_: int) -> List[Note]:
        hits = self.run_searches(pairs)
        if not hits:
            return []
        to_fetch = [h.result.url for h in hits if not h.result.content]
        fetched = iter(self.fetcher.fetch_many(to_fetch, self.config.fetch_workers) if to_fetch else [])
        pages = [Page(h.result.url, h.result.title, h.result.content) if h.result.content else next(fetched)
                 for h in hits]
        new_notes: List[Note] = []
        for hit, page in zip(hits, pages):
            self.pad.urls_seen.add(hit.result.url)
            if not page.ok:
                self.trace.log("fetch", f"skip {hit.result.url} ({page.error or 'empty'})")
                continue
            notes = self.distil(question, hit, page, round_) if self.config.distil_pages \
                else self.excerpt_notes(question, hit, page, round_)
            self.trace.log("distil", f"{len(notes)} note{'' if len(notes) == 1 else 's'} from {page.url}")
            new_notes += notes
        return new_notes

    def _notes_for_prompt(self, question: str) -> List[Note]:
        notes = self.pad.notes
        k = self.config.max_notes_in_prompt
        if len(notes) <= k:
            return notes
        idx = top_k(bm25_scores(question, [n.text for n in notes]), k)
        return [notes[i] for i in idx]

    # ----- attached files -----------------------------------------------------------
    def files_block(self, question: str) -> str:
        """Attached files for the prompt: whole if they fit the budget, else the most relevant
        excerpts. Built once per run."""
        if not self.files:
            return ""
        if self._files_ctx is not None:
            return self._files_ctx
        c = self.config
        budget = c.files_chars
        total = sum(f.chars for f in self.files)
        if self._original and self._original not in question:
            question = f"{question} {self._original}"  # rank on the user's own words too
        parts: List[str] = []
        if total <= budget:
            for f in self.files:
                parts.append(f'<file id="{f.id}" path="{f.path}">\n{f.text}\n</file>')
            self.trace.log("files", f"{len(self.files)} attached file(s), {total:,} chars, all included")
        else:
            # Rank every chunk of every file against the question, keep the best that fit.
            chunks: List[Tuple[int, int, str]] = []   # (file index, chunk index, text)
            for fi, f in enumerate(self.files):
                for ci, ch in enumerate(chunk_text(f.text, c.chunk_chars)):
                    chunks.append((fi, ci, ch))
            names = [self.files[fi].path + " " for fi, _, _ in chunks]
            scores = bm25_scores(question, [n + ch for n, (_, _, ch) in zip(names, chunks)])
            order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
            if c.embed_model and len(order) > 1:
                shortlist = order[:200]
                try:
                    vecs = self.llm.embed(c.embed_model, [question] + [chunks[i][2] for i in shortlist])
                    sims = [cosine(vecs[0], v) for v in vecs[1:]]
                    order = [shortlist[j] for j in sorted(range(len(shortlist)), key=lambda j: sims[j],
                                                          reverse=True)]
                except Exception as e:
                    self.trace.log("files", f"embedding failed, using keyword ranking: {e}")
            picked, used = [], 0
            for i in order:
                if used + len(chunks[i][2]) > budget:
                    continue
                picked.append(i)
                used += len(chunks[i][2])
            by_file: Dict[int, List[Tuple[int, str]]] = {}
            for i in picked:
                fi, ci, ch = chunks[i]
                by_file.setdefault(fi, []).append((ci, ch))
            for fi, f in enumerate(self.files):
                if fi in by_file:
                    text = "\n[...]\n".join(ch for _, ch in sorted(by_file[fi]))
                    parts.append(f'<file id="{f.id}" path="{f.path}" excerpt="true">\n{text}\n</file>')
            skipped = [f.path for fi, f in enumerate(self.files) if fi not in by_file]
            if skipped:
                parts.append("Also attached but not shown (less relevant): " + ", ".join(skipped[:50])
                             + (" ..." if len(skipped) > 50 else ""))
            self.trace.log("files", f"{len(self.files)} attached file(s), {total:,} chars: using the "
                                    f"{len(picked)} most relevant excerpts ({used:,} chars)")
        self._files_ctx = ("Attached files (cite them like [F1]):\n" + "\n\n".join(parts))
        return self._files_ctx

    def _with_files(self, question: str, body: str) -> str:
        block = self.files_block(question)
        return f"{block}\n\n{body}" if block else body

    def _mode_prompt(self) -> str:
        return f"\n\n{self.mode.prompt}" if self.mode and self.mode.prompt else ""

    def _writer_system(self, template: str, **kw: Any) -> str:
        system = template.format(voice=self.persona.voice() + self._mode_prompt(), today=self._today(), **kw)
        return system + "\n\n" + P.OUTPUT_INSTRUCTIONS if self.output else system

    # ----- drafting and checking ------------------------------------------------------
    def draft(self, question: str, notes_text: str) -> List[Draft]:
        c = self.config
        drafts = []
        for spec in c.drafters:
            model = spec.model or c.model
            role = P.ROLES.get(spec.role, spec.role)  # unknown role = treat as custom instruction
            text = self._ask(
                "draft", model, P.DRAFT_SYSTEM.format(role=role, today=self._today()) + self._mode_prompt(),
                self._with_files(question, f"Question: {question}\n\nResearch notes:\n{notes_text}"),
                temperature=spec.temperature, think=c.thinks("draft"),
            )
            drafts.append(Draft(spec.role, model, text))
            self.trace.log("draft", f"{spec.role} ({model}) drafted {len(text)} chars")
        return drafts

    def judge(self, question: str, notes_text: str, drafts: List[Draft]) -> Dict[str, Any]:
        c = self.config
        drafts_text = "\n\n".join(f"<draft {i + 1} — {d.role}>\n{d.text}\n</draft>" for i, d in enumerate(drafts))
        report = self._ask_json(
            "judge", c.model_for("judge"), P.JUDGE_SYSTEM,
            self._with_files(question, f"Question: {question}\n\nResearch notes:\n{notes_text}"
                                       f"\n\nDrafts:\n{drafts_text}"),
            P.JUDGE_SCHEMA, temperature=0.2, think=c.thinks("judge"),
        )
        report.setdefault("missing", [])
        report.setdefault("solved", False)
        self.trace.log(
            "judge",
            f"solved={report.get('solved')} confidence={report.get('confidence')} "
            f"conflicts={len(report.get('conflicts', []))} missing={len(report['missing'])}",
            report=report,
        )
        return report

    def write(self, question: str, notes_text: str, drafts: List[Draft], review: Dict[str, Any],
              history: Optional[List[Message]] = None) -> str:
        c = self.config
        convo = (f"Earlier conversation (for context and tone):\n"
                 f"{render_history(history, self.persona.name)}\n\n") if history else ""
        user = f"{convo}Question: {question}\n\nResearch notes:\n{notes_text}"
        if drafts:
            drafts_text = "\n\n".join(f"<draft — {d.role}>\n{d.text}\n</draft>" for d in drafts)
            user += f"\n\nDrafts:\n{drafts_text}"
        if review:
            user += f"\n\nReview:\n{json.dumps(review, indent=2)}"
        user += f"\n\nNow write the answer to the user's question: {question}"
        system = self._writer_system(P.WRITE_SYSTEM)
        text = self._ask("write", c.model_for("writer"), system, self._with_files(question, user),
                         temperature=0.3, think=c.thinks("write"), stream=True)
        if _META.search(text[:600]):     # small models sometimes review the drafts instead of answering
            self.trace.log("write", "the answer talked about the drafts instead of the question: rewriting it")
            text = self._ask("write", c.model_for("writer"), system,
                             self._with_files(question, user + "\n\nAnswer the question itself, for the user. Don't "
                                              "mention drafts, reviews, notes or how the answer was made."),
                             temperature=0.2, think=c.thinks("write"), stream=True)
        return text

    def answer_directly(self, message: str, history: Optional[List[Message]] = None,
                        question: Optional[str] = None) -> str:
        c = self.config
        system = self._writer_system(P.DIRECT_SYSTEM, knowledge=self.persona.knowledge_block())
        pictures = self._pictures()
        if pictures and c.vision_model:
            self.trace.log("direct", f"answering with {c.vision_model}, which can see the picture(s)")
            return self._ask("direct", str(c.vision_model), system + "\n\n" + P.PICTURE_NOTE,
                             self._with_files(question or message, message), temperature=0.4, think=False,
                             history=history, stream=True, images=[f.data for f in pictures[:4]])  # type: ignore[misc]
        return self._ask("direct", c.model_for("writer"), system,
                         self._with_files(question or message, message),
                         temperature=0.5, think=c.thinks("direct"), history=history, stream=True)

    def _about_pictures(self, question: str) -> bool:
        """'What's in this photo?', 'read this screenshot', 'describe these'... with pictures attached
        and a vision model to look at them: answer by looking, not by searching the web."""
        if self._designs() or not self.config.vision_model or not self._pictures():
            return False
        if any(not f.data for f in self.files):     # documents attached too: let the router decide
            return False
        q = question.lower()
        return bool(re.search(r"\b(this|these|the|my|attached)\s+(photo|picture|image|pic|screenshot|screen ?shot|"
                              r"photos|pictures|images|pics|screenshots|diagram|drawing|chart|graph)s?\b"
                              r"|\bwhat('?s| is| are)\b.*\b(in|on|this|these|it)\b|\b(describe|read|transcribe|"
                              r"identify|caption|explain)\b", q)) and len(question) < 300

    def _pictures(self) -> List[InputFile]:
        return [f for f in self.files if f.data and f.path.lower().endswith((".png", ".jpg", ".jpeg"))]

    def _see_pictures(self) -> None:
        """Describe attached pictures in words, so every step (routing, research, writing) knows
        what they show, not just their file names."""
        c = self.config
        pictures = self._pictures()
        if not pictures:
            return
        if not c.vision_model:
            self.trace.log("look", "no vision model in this mode, so the picture(s) can't be looked at")
            for f in pictures:
                f.text += " (no vision model was available to look at it)"
            return
        for f in pictures[:6]:
            self.trace.log("look", f"looking at {f.path} with {c.vision_model}")
            desc = self._ask("look", str(c.vision_model), P.PICTURE_DESCRIBE_SYSTEM,
                             f"Describe this picture ({f.path}).", temperature=0.2, think=False,
                             images=[f.data], max_tokens=1200).strip()  # type: ignore[list-item]
            if desc:
                f.text = f"{f.text}\nWhat the picture shows (described by {c.vision_model}):\n{desc}"
                self.trace.log("look", f"{f.path}: {desc[:160]}")
            else:
                self.trace.log("look", f"{c.vision_model} couldn't describe {f.path}")

    # ----- main entry ------------------------------------------------------------
    def run(self, question: str, history: Optional[List[Message]] = None,
            files: Optional[List[InputFile]] = None, output: bool = False) -> Result:
        """Answer `question`.

        history -- earlier chat as [{"role": "user"|"assistant", "content": ...}]
        files   -- attached files, e.g. ponder.load_inputs(["notes/", "paper.pdf"])
        output  -- let the model write files; they come back in Result.files
        """
        self.trace = Trace(self.on_event)
        self.pad = Scratchpad()
        self.files = list(files or [])
        self.output = output
        self._refs, self._breakdown = [], {}
        self._files_ctx = None
        self._original = question
        c = self.config
        start = time.monotonic()
        history = clean_history(history, c.history_messages, c.history_chars)
        original = question
        self.trace.log("effort", c.describe() + (", writing files" if output else ""))

        if self._uses("run") and self._wants_run(original):
            return self.run_code(original, start, history)
        if self._wants_existing(original) and (self._designs() and self._uses("models")
                                               or not self._designs() and self._about_3d(original, history)):
            return self.find_models(original, question, start, history)
        if not self._designs():          # 3D design mode uses pictures as references instead
            self._see_pictures()
        if self._about_pictures(question):
            self.trace.log("route", "direct: a question about the attached picture(s)")
            mode = "direct"
        else:
            mode, question = self.route(question, history)
        if mode == "design":
            return self.design(original, question, history, start)
        if mode == "direct":
            raw = self.answer_directly(original, history, question)
            return self._finish(original, raw, "direct", start)

        pairs = self.plan(question)
        drafts: List[Draft] = []
        review: Dict[str, Any] = {}
        rounds = 0
        for rounds in range(1, c.max_rounds + 1):
            self.trace.log("round", f"round {rounds}/{c.max_rounds}")
            new = self.gather(question, pairs, rounds)
            self.trace.log("gather", f"{len(new)} new notes ({len(self.pad.notes)} total)")

            if not (c.use_judge and c.drafters):
                break  # nothing to check the notes against: go straight to the answer

            notes_text = render_notes(self._notes_for_prompt(question))
            drafts = self.draft(question, notes_text)
            review = self.judge(question, notes_text, drafts)

            if review.get("solved") or rounds == c.max_rounds:
                break
            gaps = [str(g) for g in review.get("missing", []) if str(g).strip()]
            if not gaps:
                break
            pairs = self.plan(question, gaps)
            if not pairs:
                self.trace.log("plan", "no new queries to try; stopping")
                break

        notes_text = render_notes(self._notes_for_prompt(question))
        raw = self.write(question, notes_text, drafts, review, history)
        return self._finish(original, raw, "research", start, rounds, drafts, review)

    def _finish(self, question: str, raw: str, mode: str, start: float, rounds: int = 0,
                drafts: Optional[List[Draft]] = None, review: Optional[Dict[str, Any]] = None) -> Result:
        out_files: List[OutputFile] = []
        problems: List[str] = []
        if self.output:
            raw, out_files, problems = parse_file_blocks(raw)
            for p in problems:
                self.trace.log("files", p)
            if out_files:
                self.trace.log("files", f"wrote {len(out_files)} file(s): "
                                        + ", ".join(f.path for f in out_files[:10]))
        answer, sources = renumber_citations(raw, self.pad.notes, self.files)
        if self.output and any(s.kind == "paper" for s in sources):
            from .papers import to_bibtex
            bib = to_bibtex([s.meta for s in sources if s.kind == "paper"])
            if bib and not any(f.path.endswith(".bib") for f in out_files):
                out_files.append(OutputFile("references.bib", bib))
        elapsed = time.monotonic() - start
        if mode == "direct":
            self.trace.log("done", f"answered directly in {elapsed:.0f}s")
        else:
            self.trace.log("done", f"finished after {rounds} round(s) in {elapsed:.0f}s, "
                                   f"{len(sources)} sources cited")
        return Result(question, answer, mode, sources, rounds, list(self.pad.notes),
                      drafts or [], review or {}, self.trace, self.config.effort, elapsed,
                      out_files, [f.path for f in self.files], problems,
                      self.mode.id if self.mode else "")

    # ----- 3D design mode ----------------------------------------------------------------
    def _scad_from(self, model: str, system: str, user: str, stage: str, temperature: float = 0.3) -> Optional[str]:
        from .cad import extract_scad
        reply = self._ask(stage, model, system, user, temperature=temperature, think=self.config.thinks("write"))
        return extract_scad(reply)

    def _compile(self, scad: Any, code: str, extra_files: Dict[str, str], fix_system: str, question: str,
                 attempts: int, label: str = "") -> Tuple[str, Any]:
        """Compile and render, asking the coder to fix compile errors. Returns (code, render)."""
        coder = self.config.model_for("writer")
        render = None
        for attempt in range(attempts + 1):
            self.trace.log("design", f"compiling and rendering{label}" + (f" (fix {attempt})" if attempt else ""))
            render = scad.render(code, extra_files=extra_files)
            if render.ok or attempt == attempts:
                break
            errs = "\n".join(render.errors[:15])
            self.trace.log("design", f"compile error: {render.errors[0][:120] if render.errors else '?'}")
            fixed = self._scad_from(coder, fix_system,
                                    f"Request: {question}\n\nCode:\n```openscad\n{code}```\n\nErrors:\n{errs}",
                                    "design", temperature=0.2)
            code = fixed or code
        return code, render

    def _plan_draft(self, system: str, user: str, temperature: float) -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
        """Ask for a parts plan. Returns (plan, code, buildable)."""
        from .cad_plan import PLAN_SCHEMA, PlanError, compile_plan
        coder = self.config.model_for("writer")
        plan = self._ask_json("design", coder, system, user, PLAN_SCHEMA, temperature=temperature, max_tokens=1500)
        if not plan.get("buildable", False) or not plan.get("parts"):
            return None, None, False
        for attempt in range(2):
            try:
                code, warnings = compile_plan(plan)
                for w in warnings:
                    self.trace.log("design", w)
                return plan, code, True
            except PlanError as e:
                self.trace.log("design", f"plan problem: {e}")
                if attempt:
                    break
                plan = self._ask_json("design", coder, system,
                                      f"{user}\n\nYour plan:\n{json.dumps(plan)}\n\nIt can't be built: {e}\n"
                                      "Reply with a corrected plan.", PLAN_SCHEMA, temperature=0.2, max_tokens=1500)
        return None, None, True

    def design(self, original: str, question: str, history: List[Message], start: float) -> Result:
        """Build the part from a parts plan (the model lists library shapes; SHEP writes the
        OpenSCAD) or, for shapes the library can't make, from model-written OpenSCAD. Compile
        (fixing errors), render views, have a vision model describe them without seeing the
        request, judge that against the request, revise, and hand back the files."""
        from .cad import design_name, extract_scad, library_summary, same_design, standalone, strip_library_shadows
        from .cad_plan import BUILTIN_DOCS
        c = self.config
        coder = c.model_for("writer")
        problems: List[str] = []
        attached_scad = [f for f in self.files if f.path.lower().endswith(".scad")]
        attached_stl = [f for f in self.files if f.data and f.path.lower().endswith(".stl")]
        from .colour import colour_only
        paint = colour_only(original) if attached_stl and not attached_scad else None
        if paint:
            return self.recolour(original, attached_stl, paint, start)
        editing = bool(attached_scad)
        extra_files = {f.path: f.text for f in attached_scad}
        name = design_name(original, (attached_scad or attached_stl)[0].path if (attached_scad or attached_stl) else None)
        tool = self._design_tool(original + " " + question, bool(attached_scad), bool(attached_stl))
        self.trace.log("design", "building it with " + ("Python (shep_mesh)" if tool == "python" else "OpenSCAD"))

        # 1. look up real dimensions/specs and docs, if the request needs them
        notes_text = "(no notes)"
        if c.max_rounds > 0 and c.pages_per_round > 0:
            system = P.CAD_PLAN_SYSTEM.format(today=self._today(), max_queries=c.queries_per_round)
            data = self._ask_json("plan", c.model_for("fast"), system, f"Request: {question}", P.PLAN_SCHEMA)
            pairs = [(str(sq.get("question", question)), str(q).strip())
                     for sq in data.get("subquestions", []) or [] for q in sq.get("queries", []) or []
                     if str(q).strip()][: c.queries_per_round]
            if pairs:
                self.trace.log("plan", f"looking up {len(pairs)} spec(s): " + "; ".join(q for _, q in pairs))
                new = self.gather(question, pairs, 1)
                self.trace.log("gather", f"{len(new)} notes on specs")
            else:
                self.trace.log("plan", "no specs to look up")
            notes_text = render_notes(self._notes_for_prompt(question))

        # 2. reference pictures: attached, renders of attached STLs, or a web image search
        ref_text = self._references(original, question)

        convo = (f"Earlier conversation:\n{render_history(history, self.persona.name)}\n\n") if history else ""
        voice = self.persona.voice() + self._mode_prompt()
        lib = library_summary()
        shapes = BUILTIN_DOCS + "\n" + lib
        write_system = P.CAD_WRITE_SYSTEM.format(voice=voice, today=self._today(), library=lib)
        fix_system = P.CAD_FIX_SYSTEM.format(voice=voice, library=lib)
        revise_system = P.CAD_REVISE_SYSTEM.format(voice=voice, library=lib)
        parts_system = P.CAD_PARTS_SYSTEM.format(voice=voice, shapes=shapes, today=self._today())
        parts_revise = P.CAD_PARTS_REVISE_SYSTEM.format(voice=voice, shapes=shapes)
        brief = self._with_files(question, f"{convo}Request: {question}\n\nResearch notes:\n{notes_text}{ref_text}")
        if tool == "python":
            return self.design_python(original, question, brief, notes_text, name, start, problems)

        def clean(code: str) -> str:
            if editing:
                return code
            code, removed = strip_library_shadows(code)
            if removed:
                self.trace.log("design", "using the library's " + ", ".join(removed) + " instead of the model's own")
            return code

        # 2. draft: parts plans first (not when editing an attached .scad), else OpenSCAD code
        scad = self.openscad
        n = max(1, c.design_candidates) if scad.available else 1
        temps = ([0.2, 0.6, 0.9, 1.0] + [1.0] * n)[:n]
        drafts: List[str] = []
        plans: List[Optional[Dict[str, Any]]] = []
        if not editing:
            for i, temp in enumerate(temps):
                self.trace.log("design", "planning the parts" + (f" (draft {i + 1} of {n})" if n > 1 else ""))
                plan, code, buildable = self._plan_draft(parts_system, brief, temp)
                if code:
                    drafts.append(code)
                    plans.append(plan)
                    self.trace.log("design", "plan: " + ", ".join(f"{p.get('op')} {p.get('shape')}"
                                                                  for p in (plan or {}).get("parts", []))[:200])
                elif not buildable:
                    self.trace.log("design", "not something the parts library can build: writing OpenSCAD")
                    break
        if not drafts:
            for i, temp in enumerate(temps):
                self.trace.log("design", "writing OpenSCAD" + (f" (draft {i + 1} of {n})" if n > 1 else ""))
                code = self._scad_from(coder, write_system, brief, "design", temperature=temp + 0.1)
                if code:
                    drafts.append(clean(code))
                    plans.append(None)
        if not drafts:
            raw = self._ask("design", coder, write_system, brief + "\n\n(Reply with the code in one ```openscad block.)",
                            temperature=0.2)
            code = extract_scad(raw)
            if code:
                drafts.append(clean(code))
                plans.append(None)
        if not drafts:
            return self._finish_design(original, "I couldn't produce a design for that. Could you "
                                       "describe the part in more detail?", None, None, start, problems)
        if not scad.available:
            problems.append("OpenSCAD isn't installed, so the design wasn't compiled, rendered or checked. "
                            "Install it from https://openscad.org (or set OPENSCAD to its path).")
            self.trace.log("design", "OpenSCAD not found: skipping compile and checks")
            return self._finish_design(original, None, standalone(drafts[0]), None, start, problems, notes_text,
                                       {}, name, question)

        # 3. compile each draft, fixing errors
        compiled: List[Tuple[str, Any, Optional[Dict[str, Any]]]] = []
        last: Tuple[str, Any] = (drafts[-1], None)
        for i, (d, plan) in enumerate(zip(drafts, plans)):
            label = f" draft {i + 1}" if len(drafts) > 1 else ""
            attempts = c.design_fix_attempts if len(drafts) == 1 else min(1, c.design_fix_attempts)
            code_i, render_i = self._compile(scad, d, extra_files, fix_system, question, attempts, label)
            last = (code_i, render_i)
            if render_i is not None and render_i.ok:
                compiled.append((code_i, render_i, plan if code_i == d else None))
                self.trace.log("design", f"compiled{label}: {render_i.measurements()}")
        if not compiled and self._uses("python") and self.pymesh.available:
            self.trace.log("design", "OpenSCAD couldn't build it: trying Python instead")
            return self.design_python(original, question, brief, notes_text, name, start, problems)
        if not compiled:
            code, render = last
            problems.append("The design still doesn't compile: "
                            + ("; ".join((render.errors if render else [])[:3]) or "unknown error"))
            return self._finish_design(original, None, standalone(code), render, start, problems, notes_text,
                                       {}, name, question)
        code, render, plan = compiled[0]
        if len(compiled) > 1:
            code, render, plan = self._pick_best(question, compiled)

        # 4. look at it without knowing the request, judge, revise
        review: Dict[str, Any] = {}
        checks_left = c.design_checks
        if checks_left > 0 and not render.images:
            self.trace.log("design", "no renders came back, skipping the visual check")
        while checks_left > 0 and render.images:
            checks_left -= 1
            review = self._check_design(question, notes_text, code, render)
            review["final_checked"] = True
            if review.get("matches") or not review.get("problems"):
                break
            issues = "\n".join(f"- {p}" for p in review.get("problems", []))
            seen = review.get("seen") or {}
            looks = f"\n\nWhat it currently looks like: {seen.get('shape', '')}. {seen.get('description', '')}" if seen else ""
            self.trace.log("design", f"revising ({len(review.get('problems', []))} issue(s))")
            revised, new_plan = None, None
            if plan is not None:
                from .cad_plan import PLAN_SCHEMA, PlanError, compile_plan
                data = self._ask_json("design", coder, parts_revise,
                                      f"{brief}\n\nCurrent plan:\n{json.dumps(plan)}\n\n"
                                      f"Measurements: {render.measurements()}{looks}\n\nProblems found:\n{issues}",
                                      PLAN_SCHEMA, temperature=0.3, max_tokens=1500)
                try:
                    if data.get("parts"):
                        revised, _w = compile_plan(data)
                        new_plan = data
                except PlanError as e:
                    self.trace.log("design", f"revised plan can't be built: {e}")
                if not revised or same_design(revised, code):
                    revised = None
                    self.trace.log("design", "the plan didn't change: rewriting it as OpenSCAD instead")
            if not revised:
                for temp in (0.3, 0.8):   # a second, hotter try if the first gives nothing new
                    out = self._scad_from(coder, revise_system,
                                          f"{brief}\n\nCurrent code:\n```openscad\n{code}```\n\n"
                                          f"Measurements: {render.measurements()}{looks}\n\nProblems found:\n{issues}",
                                          "design", temperature=temp)
                    if out and not same_design(clean(out), code):
                        revised, new_plan = clean(out), None
                        break
            if not revised:
                self.trace.log("design", "couldn't produce a different version")
                break
            new_code, new_render = self._compile(scad, revised, extra_files, fix_system, question,
                                                 c.design_fix_attempts)
            if new_render is None or not new_render.ok:
                problems.append("A revision didn't compile, so the files are from the last version that did.")
                break
            code, render = new_code, new_render
            plan = new_plan if new_code == revised else None
            review["final_checked"] = False
            self.trace.log("design", f"compiled: {render.measurements()}")
        if review and not review.get("final_checked") and render.images:
            self.trace.log("design", "checking the final version")
            review = self._check_design(question, notes_text, code, render)
            review["final_checked"] = True

        return self._finish_design(original, None, standalone(code), render, start, problems, notes_text, review,
                                   name, question)

    def _design_tool(self, text: str, has_scad: bool, has_stl: bool) -> str:
        """OpenSCAD or Python? STL edits and "use python" go to Python; .scad edits and "openscad"
        to OpenSCAD; otherwise the mode's design_tool, falling back to whichever is installed."""
        import re as _re
        py_on = self._uses("python")
        scad_on = self._uses("openscad")
        low = text.lower()
        if py_on and has_stl and not has_scad:
            return "python"
        if py_on and _re.search(r"\b(python|trimesh|manifold3d|manifold|numpy|stl script)\b", low):
            return "python"
        if not py_on or has_scad or _re.search(r"\b(openscad|\.scad)\b", low):
            return "openscad"
        pref = getattr(self.mode, "design_tool", "auto")
        full = self.pymesh.available and getattr(self.pymesh, "has_manifold", True)   # new solids need manifold3d
        if pref == "python" and full:
            return "python"
        if (not scad_on or not self.openscad.available) and full:
            return "python"
        return "openscad" if scad_on else "python"

    def _py_from(self, system: str, user: str, temperature: float) -> Optional[str]:
        from .mesh import extract_python
        reply = self._ask("design", self.config.model_for("writer"), system, user, temperature=temperature,
                          think=self.config.thinks("write"))
        return extract_python(reply)

    def _run_py(self, code: str, inputs: Dict[str, bytes], fix_system: str, brief: str, attempts: int,
                label: str = "") -> Tuple[str, Any]:
        """Run the script and render its STL, asking the coder to fix errors. Returns (code, render)."""
        render = None
        for attempt in range(attempts + 1):
            self.trace.log("design", f"running the script{label}" + (f" (fix {attempt})" if attempt else ""))
            render = self.pymesh.render(code, inputs)
            if render.ok or attempt == attempts:
                break
            errs = "\n".join(render.errors[-14:])
            self.trace.log("design", f"script error: {(render.errors or ['?'])[-1][:160]}")
            fixed = self._py_from(fix_system, f"{brief}\n\nScript:\n```python\n{code}```\n\nError:\n{errs}", 0.2)
            code = fixed or code
        return code, render

    def design_python(self, original: str, question: str, brief: str, notes_text: str, name: str,
                      start: float, problems: List[str]) -> Result:
        """3D design with a Python script (shep_mesh on manifold3d): write, run, fix, render, check
        with the blind reviewer, revise. Also edits attached STL files."""
        from .mesh import describe_stl, helper_docs
        c = self.config
        pm = self.pymesh
        stls = {f.path: f.data for f in self.files if f.data and f.path.lower().endswith(".stl")}
        if not pm.available:
            problems.append("The Python mesh tools aren't installed. In SHEP's environment run:  "
                            "pip install manifold3d numpy   then start SHEP again.")
            self.trace.log("design", "numpy isn't installed: can't run Python designs")
            return self._finish_design(original, "I need the Python mesh tools for this, and they aren't installed. "
                                       "In the terminal where you run SHEP, run `pip install manifold3d numpy`, "
                                       "restart SHEP and ask again.", None, None, start, problems,
                                       name=name, question=question, lang="python")
        if pm.available and not getattr(pm, "has_manifold", True):
            brief += ("\n\nNOTE: manifold3d isn't installed, so only numpy works: edit attached STLs with "
                      "load_triangles() / save_triangles(), or build raw meshes with save_mesh(). Don't call box(), "
                      "cylinder(), load_stl() or other solid functions.")
        voice = self.persona.voice() + self._mode_prompt()
        helpers = helper_docs()
        write_system = P.CAD_PY_WRITE_SYSTEM.format(voice=voice, today=self._today(), helpers=helpers)
        fix_system = P.CAD_PY_FIX_SYSTEM.format(voice=voice, helpers=helpers)
        revise_system = P.CAD_PY_REVISE_SYSTEM.format(voice=voice, helpers=helpers)
        if stls:
            from pathlib import PurePosixPath
            listing = "\n".join("- " + describe_stl(PurePosixPath(p).name, d) for p, d in stls.items())
            brief += ("\n\nAttached STL files, in the script's folder (open them by these names):\n" + listing)
            stls = {PurePosixPath(p).name: d for p, d in stls.items()}

        n = max(1, c.design_candidates)
        temps = ([0.2, 0.6, 0.9, 1.0] + [1.0] * n)[:n]
        drafts: List[str] = []
        for i, temp in enumerate(temps):
            self.trace.log("design", "writing the Python script" + (f" (draft {i + 1} of {n})" if n > 1 else ""))
            code = self._py_from(write_system, brief, temp + 0.1)
            if code:
                drafts.append(code)
        if not drafts:
            return self._finish_design(original, "I couldn't write a design script for that. Could you describe "
                                       "the part in more detail?", None, None, start, problems, name=name,
                                       question=question, lang="python")
        compiled: List[Tuple[str, Any, Any]] = []
        last: Tuple[str, Any] = (drafts[-1], None)
        for i, d in enumerate(drafts):
            label = f" draft {i + 1}" if len(drafts) > 1 else ""
            attempts = c.design_fix_attempts if len(drafts) == 1 else min(2, c.design_fix_attempts)
            code_i, render_i = self._run_py(d, stls, fix_system, brief, attempts, label)
            last = (code_i, render_i)
            if render_i is not None and render_i.ok:
                compiled.append((code_i, render_i, None))
                self.trace.log("design", f"built{label}: {render_i.measurements()}")
        if not compiled:
            code, render = last
            problems.append("The script still fails: " + ("; ".join((render.errors if render else [])[-2:]) or "?"))
            return self._finish_design(original, None, code, render, start, problems, notes_text, {}, name,
                                       question, lang="python")
        code, render, _ = compiled[0]
        if len(compiled) > 1:
            code, render, _ = self._pick_best(question, compiled, lang="python")

        review: Dict[str, Any] = {}
        checks_left = c.design_checks
        while checks_left > 0 and render.images:
            checks_left -= 1
            review = self._check_design(question, notes_text, code, render, lang="python")
            review["final_checked"] = True
            if review.get("matches") or not review.get("problems"):
                break
            issues = "\n".join(f"- {p}" for p in review.get("problems", []))
            seen = review.get("seen") or {}
            looks = f"\n\nWhat it currently looks like: {seen.get('shape', '')}. {seen.get('description', '')}" if seen else ""
            self.trace.log("design", f"revising ({len(review.get('problems', []))} issue(s))")
            revised = None
            for temp in (0.3, 0.8):
                out = self._py_from(revise_system, f"{brief}\n\nCurrent script:\n```python\n{code}```\n\n"
                                    f"Measurements: {render.measurements()}{looks}\n\nProblems found:\n{issues}", temp)
                if out and not _same_python(out, code):
                    revised = out
                    break
            if not revised:
                self.trace.log("design", "couldn't produce a different version")
                break
            new_code, new_render = self._run_py(revised, stls, fix_system, brief, c.design_fix_attempts)
            if new_render is None or not new_render.ok:
                problems.append("A revision didn't run, so the files are from the last version that did.")
                break
            code, render = new_code, new_render
            review["final_checked"] = False
            self.trace.log("design", f"built: {render.measurements()}")
        if review and not review.get("final_checked") and render.images:
            self.trace.log("design", "checking the final version")
            review = self._check_design(question, notes_text, code, render, lang="python")
            review["final_checked"] = True
        return self._finish_design(original, None, code, render, start, problems, notes_text, review, name,
                                   question, lang="python")

    def recolour(self, original: str, stls: List[InputFile], paint: Tuple[str, Tuple[int, int, int]],
                 start: float) -> Result:
        """"make it green": no script needed, just the colour on each model (STL header + 3MF copy)."""
        from .colour import to_3mf, with_colour
        from .mesh import render_views, stl_triangles
        out: List[OutputFile] = []
        problems: List[str] = []
        for i, f in enumerate(stls[:6]):
            base = f.path.rsplit("/", 1)[-1][:-4]
            try:
                coloured = with_colour(f.data or b"", paint[1])
                out.append(OutputFile(f"{base}_{paint[0].replace(' ', '_').lstrip('#')}.stl", data=coloured))
                out.append(OutputFile(f"{base}_{paint[0].replace(' ', '_').lstrip('#')}.3mf",
                                      data=to_3mf(coloured, paint[1], base)))
                if i == 0:
                    for v, png in render_views(stl_triangles(coloured), 512, ("iso", "front"), colour=paint[1]).items():
                        out.append(OutputFile(f"{base}_{v}.png", data=png))
            except Exception as e:
                problems.append(f"Couldn't colour {f.path} ({type(e).__name__}: {e}).")
        self.trace.log("done", f"coloured {len(stls[:6])} model(s) {paint[0]}")
        what = "them" if len(stls) > 1 else "it"
        answer = (f"Done: I've coloured {what} {paint[0]}. The viewer and renders show the colour, and each model has "
                  f"a `.3mf` copy that slicers read with the colour set. The STL itself is only a shape, so the "
                  "printed colour comes from the filament you load. The shape hasn't changed.")
        return Result(original, answer, "design", [], 0, [], [], {}, self.trace, self.config.effort,
                      time.monotonic() - start, out, [f.path for f in self.files], problems,
                      self.mode.id if self.mode else "")

    # ----- existing models from the web ------------------------------------------------------
    def _wants_existing(self, text: str) -> bool:
        low = text.lower()
        if re.search(r"https?://\S+", text) and re.search(r"\.(stl|zip)\b|thingiverse|printables|github|grabcad|"
                                                          r"myminifactory|cults3d", low):
            return True
        return bool(re.search(r"\b(find|download|search for|search|look up|look for|get me|fetch|grab)\b.{0,60}"
                              r"\b(existing|online|on the internet|on thingiverse|on printables|ready[- ]made|"
                              r"model|models|stl|stls|file|files)\b", low)
                    and re.search(r"\b(existing|online|internet|thingiverse|printables|download|ready[- ]made|"
                                  r"someone|already)\b", low))

    _RUN = re.compile(r"\b(re-?run|re-?runs|run|runs|running|execute|exec|again|retry|redo|plot|plots|graph|graphs|chart|charts|visuali[sz]e\w*|"
                      r"venv|virtual ?env\w*|pip|install|pytest|test (it|this|them|that)|try it|benchmark|profile|"
                      r"simulate|simulation|output|generate (an? |some )?(stl|csv|png|image|plot|data|file))\b", re.I)
    _CODEY = re.compile(r"\b(python|code|script|scripts|program|\.py|venv|pip|plot|graph|chart|matplotlib|"
                        r"numpy|pandas|csv|notebook|function|stl)\b|\.py\b", re.I)

    _BUILD = re.compile(r"\b(write|make|create|build|implement|code|program|develop|generate|add|fix|debug|"
                        r"refactor|port|convert|optimi[sz]e|train|simulate|solve|evolve)\b", re.I)
    _QUESTION = re.compile(r"^\s*(what|why|how does|how do|when|which|who|explain|describe|tell me about|"
                           r"what's|whats|is it|are there|can you explain|compare)\b", re.I)

    def _wants_run(self, text: str) -> bool:
        """Should this message run code? Coding mode: when it asks to run, plot, install, test...
        Other modes: only when it's clearly about code as well."""
        from .runner import enabled
        if not enabled():
            return False
        coding = self.mode is not None and self.mode.id == "code"
        if coding and self._has_project():
            return True          # a follow-up in a chat that already has code: keep working in its folder
        if coding and self._BUILD.search(text) and not self._QUESTION.match(text):
            return True          # writing code: write it where it can be run and tested
        if not self._RUN.search(text):
            return False
        return coding or bool(self._CODEY.search(text))

    def _has_project(self) -> bool:
        from .runner import SKIP_DIRS
        ws = self.workspace
        if not ws:
            return False
        try:
            return any(p.name not in SKIP_DIRS for p in Path(ws).iterdir())
        except OSError:
            return False

    def run_code(self, original: str, start: float, history: Optional[List[Message]] = None) -> Result:
        from .coder import commands_md, last_output_md, run_task
        from .runner import Workspace, workspaces_root
        root = self.workspace or workspaces_root() / ("run-" + _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
        ws = Workspace(root)
        ws.cancel = self.cancel
        self.trace.log("code", f"working in {ws.root}")
        answer, out, problems, runs = run_task(self, original, ws, start, history)
        from .coder import tests_md
        answer = (answer + tests_md(runs) + last_output_md(runs) + commands_md(runs)
                  + f"\n\nThe project folder on your PC: `{ws.root}`")
        elapsed = time.monotonic() - start
        self.trace.log("done", f"{len(runs)} command(s), {len(out)} file(s) back, in {elapsed:.0f}s")
        return Result(original, answer, "code", [], 0, [], [], {}, self.trace, self.config.effort, elapsed, out,
                      [f.path for f in self.files], problems, self.mode.id if self.mode else "")

    def _models_to_fetch(self, original: str, printables: Any, problems: List[str], start: float,
                         want: int) -> Result:
        """Printables found models but won't let SHEP download them: list them with pictures and links,
        so the user can download one and attach it."""
        from .models_online import _fetch
        from .references import image_kind
        out: List[OutputFile] = []
        lines = []
        for i, hit in enumerate(printables.manual[:want], 1):
            by = f" by {hit.author}" if hit.author else ""
            files = ", ".join(hit.file_names[:4]) + (f" and {len(hit.file_names) - 4} more" if len(hit.file_names) > 4 else "")
            lines.append(f"**{i}. [{hit.title}]({hit.page})**{by}  \nLicence: {hit.license or 'see the page'}  \n"
                         f"Files: {files}")
            if hit.thumb:
                try:
                    data = _fetch(hit.thumb, None, 5_000_000, 15.0)
                    kind = image_kind(data)
                    if kind:
                        slug = re.sub(r"[^a-z0-9]+", "_", hit.title.lower()).strip("_")[:40] or "model"
                        out.append(OutputFile(f"{i}_{slug}.{'png' if kind == 'png' else 'jpg'}", data=data))
                except Exception:
                    pass
        how = ("set SHEP_PRINTABLES_TOKEN to your own signed-in Printables token" if not printables.token else
               "your SHEP_PRINTABLES_TOKEN was refused: it has probably expired, so copy a fresh one")
        answer = (f"I found {len(lines)} model{'s' if len(lines) > 1 else ''} on Printables, but Printables now "
                  "only lets signed-in people download files, so I can't fetch them myself.\n\n" + "\n\n".join(lines) +
                  "\n\nTap one, press **Download** on Printables, then attach the STL (or 3MF) here with **+ Files**. "
                  "I'll show it in the viewer and edit it however you like, e.g. \"make it green\" or \"make it 20% "
                  f"bigger\". (For SHEP to download them itself, {how}: see the README.)")
        if problems:
            answer += "\n\nAlso:\n" + "\n".join(f"- {p}" for p in problems[:3])
        self.trace.log("done", f"listed {len(lines)} Printables model(s) to download by hand")
        return Result(original, answer, "design", [], 0, [], [], {}, self.trace, self.config.effort,
                      time.monotonic() - start, out, [f.path for f in self.files], problems,
                      self.mode.id if self.mode else "")

    def _about_3d(self, text: str, history: Optional[List[Message]] = None) -> bool:
        """In other modes: is this about a 3D model (now or in the last few messages)?"""
        recent = " ".join(str(m.get("content", ""))[:600] for m in (history or [])[-4:])
        return bool(re.search(r"\b(stl|stls|3d|3-d|printable|3d[- ]print\w*|thingiverse|printables|mesh|cad|"
                              r"openscad)\b", (text + " " + recent).lower()))

    def find_models(self, original: str, question: str, start: float,
                    history: Optional[List[Message]] = None) -> Result:
        """Find existing models (a link in the request, Thingiverse, or pages linking STLs), download
        them, render previews, and hand them back with their credits and licences."""
        from .mesh import mesh_stats, render_views, stl_triangles
        from .models_online import Printables, Thingiverse, WebModels, download, thingiverse_token
        c = self.config
        problems: List[str] = []
        want = {"low": 1, "medium": 3, "high": 4, "extra": 5}.get(c.effort, 3)
        hits: List[Any] = []
        web = WebModels(self.search)
        printables = Printables()
        for url in re.findall(r"https?://[^\s)>\]]+", original)[:3]:
            url = url.rstrip(".,;")
            self.trace.log("models", f"reading {url}")
            name = urllib.parse.unquote(url.split("?")[0].rsplit("/", 1)[-1]) or "model.stl"
            from .models_online import ModelHit, github_raw
            pid = Printables.model_id(url)
            if pid:
                try:
                    hit = printables.model(pid)
                except Exception:
                    hit = None
                if hit:
                    hits.append(hit)
                else:
                    problems.append(f"Couldn't get the files for {url} from Printables.")
            elif re.search(r"\.(stl|3mf|zip)$", url.split("?")[0], re.I):
                hits.append(ModelHit(name, url, "link", files=[(name, github_raw(url))]))
            else:
                hit = web.from_page(url)
                if hit:
                    hits.append(hit)
                else:
                    problems.append(f"No STL or zip links on {url}.")
        recent = "\n".join(f"{m.get('role')}: {str(m.get('content', ''))[:300]}" for m in (history or [])[-4:])
        if not hits:
            data = self._ask_json("models", c.model_for("fast"),
                                  "Turn the request into a short search phrase for 3D model sites: the object "
                                  "itself, no filler words. If the request says \"it\" or \"that\", the object is "
                                  "the one the earlier messages were about.",
                                  (f"Earlier messages:\n{recent}\n\n" if recent else "") + f"Request: {original}",
                                  {"type": "object", "properties": {"query": {"type": "string"}},
                                   "required": ["query"]}, max_tokens=80)
            query = str(data.get("query") or "").strip() or re.sub(
                r"\b(go online|online|find|download|search for|search|look up|get me|existing|a|an|the|me|"
                r"model|models|stl|file|files|and|show|it|for|of|please|can you)\b", " ", original.lower()).strip()
            query = " ".join(query.split())[:80] or original[:80]
            from .models_online import clean_query
            query = clean_query(query)
            self.trace.log("models", f"searching Printables for: {query}")
            try:
                found_here = printables.search(query, want)
                hits += found_here
                self.trace.log("models", f"Printables: {len(found_here)} model(s) with downloadable files"
                               + (f" (searched: {', '.join(printables.tried)})" if len(printables.tried) > 1 else ""))
            except Exception as e:
                problems.append(f"Printables search failed ({type(e).__name__}: {e}).")
                self.trace.log("models", f"Printables search failed: {e}")
            problems += printables.problems[:3]
            if printables.blocked:
                self.trace.log("models", "Printables won't give download links to SHEP"
                               + (" (signed-in token refused)" if printables.token else " without signing in")
                               + f": {printables.blocked[:80]}")
            token = thingiverse_token()
            if token and len(hits) < want:
                self.trace.log("models", f"searching Thingiverse for: {query}")
                try:
                    hits += Thingiverse(token).search(query, want)
                except Exception as e:
                    problems.append(f"Thingiverse search failed ({type(e).__name__}: {e}).")
            if len(hits) < want:
                self.trace.log("models", f"searching the web for pages with STL files: {query}")
                hits += web.search(query, want - len(hits))
        found = []
        for hit in hits[:want]:
            self.trace.log("models", f"downloading from {hit.page}")
            got = download(hit)
            if got.stls:
                found.append(got)
                self.trace.log("models", f"got {', '.join(n for n, _ in got.stls)}")
            else:
                problems.append(f"Couldn't download an STL from {hit.page}.")
        from .colour import colour_in, to_3mf, with_colour
        paint = colour_in(original)
        out: List[OutputFile] = []
        lines: List[str] = []
        credits = ["# Where these models came from", ""]
        used_names: set = set()
        for i, got in enumerate(found, 1):
            hit = got.hit
            slug = re.sub(r"[^a-z0-9]+", "_", hit.title.lower()).strip("_")[:40] or f"model_{i}"
            while slug in used_names:
                slug += "_2"
            used_names.add(slug)
            first = True
            sizes = []
            for name, stl_bytes in got.stls:
                path = f"models/{i}_{slug}/{name}"
                try:
                    if paint:
                        stl_bytes = with_colour(stl_bytes, paint[1])
                        out.append(OutputFile(path[:-4] + ".3mf", data=to_3mf(stl_bytes, paint[1], name[:-4])))
                except Exception as e:
                    problems.append(f"Couldn't colour {name} ({type(e).__name__}).")
                out.append(OutputFile(path, data=stl_bytes))
                try:
                    tris = stl_triangles(stl_bytes)
                    size, _vol, n_tri, _ = mesh_stats(tris)
                    sizes.append(f"{name}: {size[0]:.0f} × {size[1]:.0f} × {size[2]:.0f} mm, {n_tri:,} triangles")
                    if first:
                        views = render_views(tris, 512, ("iso", "front"), colour=paint[1] if paint else None)
                        for v, png in views.items():
                            out.append(OutputFile(f"models/{i}_{slug}/preview_{v}.png", data=png))
                        first = False
                except Exception:
                    sizes.append(name)
            lic = hit.license or "not stated: check the page before sharing or selling prints"
            by = f" by {hit.author}" if hit.author else ""
            lines.append(f"**{i}. [{hit.title}]({hit.page})**{by}  \nLicence: {lic}  \n" + "; ".join(sizes))
            credits += [f"## {i}. {hit.title}", f"- Page: {hit.page}", f"- Author: {hit.author or 'see page'}",
                        f"- Licence: {lic}", f"- Files: {', '.join(n for n, _ in got.stls)}", ""]
        if out:
            out.append(OutputFile("models/SOURCES.md", "\n".join(credits)))
        elapsed = time.monotonic() - start
        if not found and printables.manual:
            return self._models_to_fetch(original, printables, problems, start, want)
        if not found:
            answer = ("I couldn't find a downloadable STL for that on Printables or the web. Try other words (\"hilux "
                      "body 1:24\"), or paste a link to a model page or an .stl/.3mf/.zip file and I'll fetch it.")
            if problems:
                answer += "\n\n" + "\n".join(f"- {p}" for p in problems[:4])
            return Result(original, answer, "design", [], 0, [], [], {}, self.trace, c.effort, elapsed, [],
                          [f.path for f in self.files], problems, self.mode.id if self.mode else "")
        example = "make model 2 20% bigger" if len(found) > 1 else "make it 20% bigger"
        painted = (f"\n\nI've coloured {'them' if len(found) > 1 else 'it'} {paint[0]}: the viewer and renders show it, "
                   "and each STL has a `.3mf` copy with the colour that slicers can read. An STL itself is only a "
                   "shape, and the print's colour comes from the filament you load.") if paint else ""
        answer = (f"I found {len(found)} model{'s' if len(found) > 1 else ''}. The viewer shows the first; each one's "
                  "files and preview pictures are in the download box.\n\n" + "\n\n".join(lines) +
                  "\n\nCheck each licence before sharing or selling prints: the details are in `models/SOURCES.md`. "
                  f"To change one, just say what to do, e.g. \"{example}\" or \"cut a 5 mm hole "
                  "through the middle\", and I'll write a script to edit it." + painted)
        if problems:
            answer += "\n\nNot everything worked:\n" + "\n".join(f"- {p}" for p in problems[:4])
        self.trace.log("done", f"found {len(found)} model(s) in {elapsed:.0f}s")
        return Result(original, answer, "design", [], 0, [], [], {}, self.trace, c.effort, elapsed, out,
                      [f.path for f in self.files], problems, self.mode.id if self.mode else "")

    # ----- reference pictures ---------------------------------------------------------------
    def _references(self, original: str, question: str) -> str:
        """Gather reference pictures and have the vision model break the object into parts.
        Returns text for the design brief ("" when there are no references)."""
        from .references import Reference, model_references, search_references
        c = self.config
        refs: List[Any] = []
        for f in self.files:
            if not f.data:
                continue
            low = f.path.lower()
            if low.endswith(".stl"):
                refs += model_references(f.path, f.data)
            elif low.endswith((".png", ".jpg", ".jpeg")):
                refs.append(Reference(f.path, f.data, "", "attached"))
        size_hint = ""
        if not refs and self._uses("images") and c.reference_images > 0:
            data = self._ask_json("refs", c.model_for("fast"), P.CAD_REF_QUERY_SYSTEM, f"Request: {question}",
                                  P.CAD_REF_QUERY_SCHEMA, max_tokens=200)
            size_hint = str(data.get("size") or "").strip()
            query = str(data.get("query") or "").strip()
            if data.get("search") and query:
                backend = self.image_search
                if backend is None:
                    self.trace.log("refs", "image search isn't available (pip install ddgs)")
                else:
                    self.trace.log("refs", f"looking for reference pictures: {query}")
                    refs = search_references(backend, query, c.reference_images)
                    self.trace.log("refs", f"found {len(refs)} picture(s)" if refs else "no usable pictures found")
            else:
                self.trace.log("refs", "no reference pictures needed")
        if not refs:
            return ""
        self._refs = refs[:6]
        if not c.vision_model:
            self.trace.log("refs", "no vision model, so the pictures can't be used")
            return ""
        shown = self._refs[:4]
        self.trace.log("refs", f"breaking the object down from {len(shown)} picture(s) with {c.vision_model}")
        listing = "\n".join(f"{i + 1}. {r.label}" for i, r in enumerate(shown))
        bd = self._ask_json("refs", c.vision_model, P.CAD_BREAKDOWN_SYSTEM,
                            f"Request: {question}\n\nPictures, in order:\n{listing}",
                            P.CAD_BREAKDOWN_SCHEMA, temperature=0.1, think=False,
                            images=[r.data for r in shown], max_tokens=900)
        if not bd.get("parts"):
            self.trace.log("refs", "couldn't break the pictures down into parts")
            return ""
        if size_hint and not bd.get("size"):
            bd["size"] = size_hint
        self._breakdown = bd
        names = ", ".join(str(p.get("name", "?")) for p in bd["parts"][:8])
        self.trace.log("refs", f"{bd.get('overall', '')}; parts: {names}"[:300])
        return ("\n\nReference breakdown (from pictures of the object; build it from these parts, keeping "
                "their proportions and positions, then add the details. If the request gives no real size, "
                "pick a sensible one and say so):\n" + self._breakdown_text())

    def _breakdown_text(self) -> str:
        bd = self._breakdown
        lines = [f"Object: {bd.get('object') or '?'}. Overall: {bd.get('overall', '')}"]
        if bd.get("proportions"):
            lines.append(f"Proportions (width : depth : height): {bd['proportions']}")
        if bd.get("symmetry"):
            lines.append(f"Symmetry: {bd['symmetry']}")
        if bd.get("size"):
            lines.append(f"Real size: {bd['size']}")
        for p in bd.get("parts", [])[:12]:
            if isinstance(p, dict):
                lines.append(f"- {p.get('name', '?')}: {p.get('shape', '?')}, {p.get('size', '?')}, at "
                             f"{p.get('position', '?')}" + (f", attached to {p['attaches_to']}" if p.get("attaches_to") else ""))
        for key, label in (("side_outline", "Side outline [x along length 0-1, z up 0-1]"),
                           ("top_outline", "Top outline [x along length 0-1, y across -0.5-0.5]")):
            pts = [p for p in bd.get(key) or [] if isinstance(p, list) and len(p) == 2
                   and all(isinstance(c, (int, float)) for c in p)]
            if len(pts) >= 4:
                lines.append(f"{label}, from the pictures; scale to the real size and use for silhouette(): "
                             + json.dumps([[round(a, 2), round(b, 2)] for a, b in pts[:24]]))
        if bd.get("details"):
            lines.append("Details: " + "; ".join(map(str, bd["details"][:8])))
        if bd.get("unclear"):
            lines.append("Not visible (use judgement): " + "; ".join(map(str, bd["unclear"][:5])))
        return "\n".join(lines)

    def _compare_with_references(self, render: Any) -> Dict[str, Any]:
        """The vision model sees the references next to the renders and lists differences in form."""
        c = self.config
        refs = [r for r in self._refs if r.kind != "model"][:2] or self._refs[:2]
        views = [v for v in ("iso", "front") if v in render.images] or list(render.images)[:2]
        self.trace.log("look", f"comparing the renders with {len(refs)} reference picture(s)")
        data = self._ask_json("look", str(c.vision_model),
                              P.CAD_COMPARE_SYSTEM.format(refs=len(refs), renders=len(views), views=", ".join(views)),
                              "References: " + "; ".join(r.label for r in refs) + f"\nRenders: {', '.join(views)} views."
                              + (f"\nWhat the object should have:\n{self._breakdown_text()}" if self._breakdown else ""),
                              P.CAD_COMPARE_SCHEMA, temperature=0.1, think=False,
                              images=[r.data for r in refs] + [render.images[v] for v in views], max_tokens=500)
        if data:
            major = data.get("major_differences") or []
            self.trace.log("look", ("looks like the reference" if data.get("same_object") and not major else
                                    "differs from the reference: " + "; ".join(map(str, major[:3])))[:300])
        return data

    def _describe(self, render: Any) -> Optional[Dict[str, Any]]:
        """The vision model says what it sees, without being told what it's meant to be."""
        c = self.config
        if not c.vision_model or not render.images:
            return None
        views = [v for v in ("iso", "front", "top") if v in render.images] or list(render.images)[:3]
        self.trace.log("look", f"describing {len(views)} renders with {c.vision_model} (without the request)")
        seen = self._ask_json("look", c.vision_model, P.CAD_DESCRIBE_SYSTEM,
                              f"Images, in order: {', '.join(views)} views.\nMeasured size: {render.measurements()}.",
                              P.CAD_DESCRIBE_SCHEMA, temperature=0.1, think=False,
                              images=[render.images[v] for v in views], max_tokens=400)
        if not seen.get("description") and not seen.get("shape"):
            # no usable JSON: a plain description is still worth having
            text = self._ask("look", str(c.vision_model), P.CAD_DESCRIBE_SYSTEM + "\nAnswer in a short paragraph.",
                             f"Images, in order: {', '.join(views)} views.\nMeasured size: {render.measurements()}.",
                             temperature=0.1, think=False, images=[render.images[v] for v in views],
                             max_tokens=500).strip()
            seen = {"shape": "", "description": text} if text else {}
        self.trace.log("look", f"sees: {seen.get('shape', '?')}. {seen.get('description', '')}"[:300])
        return seen

    def _check_design(self, question: str, notes_text: str, code: str, render: Any,
                      lang: str = "openscad") -> Dict[str, Any]:
        c = self.config
        seen = self._describe(render)
        if seen:
            looked = ("What a reviewer saw in the renders, WITHOUT knowing what was asked for:\n"
                      + json.dumps(seen, indent=1))
        else:
            self.trace.log("check", ("the vision model couldn't describe the renders" if c.vision_model else
                                     "no vision model") + ": checking the code and measurements only")
            looked = "(No description of the renders: judge from the code and measurements.)"
        expected = ("\n\nWhat the reference pictures show it should be:\n" + self._breakdown_text()
                    if self._breakdown else "")
        user = (f"Request: {question}{expected}\n\n{looked}\n\nMeasurements: {render.measurements()}\n\n"
                f"Relevant specs:\n{notes_text}\n\n{_LANG[lang]}:\n```{lang}\n{code}```")
        review = self._ask_json("check", c.model_for("judge"), P.CAD_CHECK_SYSTEM, user, P.CAD_CHECK_SCHEMA,
                                temperature=0.2, think=c.thinks("judge"), max_tokens=600)
        review.setdefault("problems", [])
        if seen:
            review["seen"] = seen
        if self._refs and c.vision_model and render.images:
            compared = self._compare_with_references(render)
            if compared:
                review["references"] = compared
                major = [str(d) for d in compared.get("major_differences") or [] if str(d).strip()]
                if major and (not compared.get("same_object", True) or len(major) >= 2):
                    review["matches"] = False
                    have = {p.lower() for p in map(str, review["problems"])}
                    review["problems"] += [f"Compared with the reference: {d}" for d in major[:4] if d.lower() not in have]
        self.trace.log("check", ("looks right" if review.get("matches") else
                                 f"{len(review['problems'])} problem(s): " + "; ".join(map(str, review["problems"][:3])))[:300],
                       review=review)
        return review

    def _pick_best(self, question: str, compiled: List[Tuple[str, Any, Any]],
                   lang: str = "openscad") -> Tuple[str, Any, Any]:
        seen = [self._describe(r) for _, r, _ in compiled]
        listing = "\n\n".join(
            f"Candidate {i + 1}: measured {r.measurements()}.\n"
            + (f"A reviewer who didn't know the request saw: {json.dumps(s)}" if s else
               f"Code:\n```{lang}\n{code[:3000]}```")
            for i, ((code, r, _p), s) in enumerate(zip(compiled, seen)))
        data = self._ask_json("check", self.config.model_for("judge"), P.CAD_PICK_SYSTEM,
                              f"Request: {question}\n\n{listing}", P.CAD_PICK_SCHEMA, temperature=0.1)
        try:
            best = min(max(int(data.get("best", 1)) - 1, 0), len(compiled) - 1)
        except (TypeError, ValueError):
            best = 0
        self.trace.log("check", f"picked draft {best + 1} of {len(compiled)}: {data.get('reason', '')}"[:300])
        return compiled[best]

    def _finish_design(self, original: str, answer: Optional[str], code: Optional[str], render: Any,
                       start: float, problems: List[str], notes_text: str = "",
                       review: Optional[Dict[str, Any]] = None, name: str = "design",
                       question: str = "", lang: str = "openscad") -> Result:
        c = self.config
        out: List[OutputFile] = []
        if code:
            out.append(OutputFile(f"{name}.{'py' if lang == 'python' else 'scad'}", code))
            if lang == "python":
                from .mesh import HELPER
                out.append(OutputFile("shep_mesh.py", HELPER.read_text(encoding="utf-8")))
        if render is not None and render.ok:
            if render.stl:
                out.append(OutputFile(f"{name}.stl", data=render.stl))
            for part, data in (getattr(render, "parts", None) or {}).items():
                out.append(OutputFile(f"{part}.stl", data=data))
            for view, png in render.images.items():
                out.append(OutputFile(f"renders/{name}_{view}.png", data=png))
        wrong = bool(review and review.get("final_checked") and not review.get("matches") and review.get("problems"))
        if answer is None:
            facts = render.measurements() if render is not None else "not compiled"
            left = review.get("problems") if review and not review.get("matches") else []
            status = ("The final version was checked and is NOT right yet." if wrong else
                      "The final version was revised to fix the check's findings but not re-checked."
                      if review and not review.get("matches") else "")
            seen = (review or {}).get("seen") or {}
            looked = (f"\n\nWhat the finished part actually looks like (a reviewer who didn't see the request): "
                      f"{seen.get('shape', '')}. {seen.get('description', '')}" if seen else "")
            user = (f"Request: {question}\n\nMeasurements: {facts}{looked}\n\nResearch notes:\n{notes_text}\n\n"
                    f"Files: {', '.join(f.path for f in out) or 'none'}\n\n"
                    f"Final {_LANG[lang]}:\n```{lang}\n{code}```\n\n{status}\n"
                    + (f"(To re-run or tweak it: pip install manifold3d numpy, then python {name}.py next to "
                       "shep_mesh.py; it saves into out/.)\n" if lang == "python" else "")
                    + f"Issues from the last check: {json.dumps(left)}\n"
                    f"Other problems: {json.dumps(problems)}")
            answer = self._ask("write", c.model_for("writer"),
                               P.CAD_ANSWER_SYSTEM.format(voice=self.persona.voice() + self._mode_prompt(),
                                                          today=self._today()),
                               user, temperature=0.3, think=c.thinks("write"), stream=True)
            from .cad import extract_scad
            if (extract_scad(answer) or lang == "python") and "```" in answer:  # code lives in the file
                import re as _re
                answer = _re.sub(r"```(?:openscad|scad|python|py)\b.*?```",
                                 f"(see `{name}.{'py' if lang == 'python' else 'scad'}`)", answer, flags=_re.S)
        text, sources = renumber_citations(answer, self.pad.notes, self.files)
        if wrong:  # never let the write-up claim success when the check said otherwise
            issues = "; ".join(str(p).rstrip(".") for p in review.get("problems", [])[:3])  # type: ignore[union-attr]
            text = (f"**Not right yet.** The last check found: {issues}. Try again at high effort, "
                    f"or describe the part another way.\n\n{text}")
        web = [r for r in self._refs if getattr(r, "kind", "") == "web" and r.source]
        if web:
            text += "\n\nReference pictures I worked from: " + ", ".join(
                f"[{r.label.removeprefix('web: ')[:60]}]({r.source})" for r in web)
        elapsed = time.monotonic() - start
        self.trace.log("done", f"design finished in {elapsed:.0f}s: {len(out)} file(s)")
        return Result(original, text, "design", sources, 1, list(self.pad.notes), [], review or {},
                      self.trace, c.effort, elapsed, out, [f.path for f in self.files], problems,
                      self.mode.id if self.mode else "")


_LANG = {"openscad": "OpenSCAD code", "python": "Python script"}
_META = re.compile(r"\b(the (provided |above )?(review|drafts?)\b|all (three|the) drafts|analyst, sceptic|"
                   r"sceptic|synthesi[sz]er|as an expert in AI|research notes \(N\d+\s*[-–]\s*N\d+\))", re.I)


def _same_python(a: str, b: str) -> bool:
    import re as _re

    def norm(s: str) -> str:
        return _re.sub(r"\s+", "", _re.sub(r"#[^\n]*", "", s))
    return norm(a) == norm(b)


def ask(question: str, history: Optional[List[Message]] = None, effort: str = "medium",
        files: Optional[List[str]] = None, output: bool = False, **config_kwargs: Any) -> Result:
    """One-liner: ponder.ask("summarise these", files=["notes/"], effort="low").
    `files` here are paths; they're read with load_inputs()."""
    from .files import load_inputs

    loaded = load_inputs(files) if files else None
    return Researcher(Config.from_effort(effort, **config_kwargs)).run(question, history, loaded, output)
