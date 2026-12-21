"""The research loop.

    route -> plan -> [search -> fetch & distil -> draft xN -> judge -> solved?] -> write
                       ^------------------- follow-up queries ------------------'
"""
from __future__ import annotations

import datetime as _dt
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import prompts as P
from .config import Config, DrafterSpec
from .fetch import Fetcher, Page
from .llm import LLM, OllamaClient
from .persona import Persona
from .scratchpad import EventHandler, Note, Scratchpad, Trace, render_notes
from .search import SearchBackend, SearchResult, make_search
from .text import bm25_scores, chunk_text, cosine, parse_json, top_k


# --- results ---------------------------------------------------------------------
@dataclass
class Source:
    number: int
    title: str
    url: str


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

    def timing(self) -> str:
        m, s = divmod(int(round(self.elapsed)), 60)
        took = f"{m}m {s:02d}s" if m else f"{s}s"
        return f"{self.effort} effort · {took}" if self.effort else took

    def format(self) -> str:
        """Answer followed by a numbered source list."""
        if not self.sources:
            return self.answer
        lines = [self.answer, "", "Sources:"]
        lines += [f"[{s.number}] {s.title} — {s.url}" if s.title else f"[{s.number}] {s.url}" for s in self.sources]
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
            "sources": [{"number": s.number, "title": s.title, "url": s.url} for s in self.sources],
            "review": self.review,
            "effort": self.effort,
            "elapsed": round(self.elapsed, 1),
        }


@dataclass
class _Hit:
    result: SearchResult
    query: str
    subquestion: str


# --- helpers ---------------------------------------------------------------------
_CITE = re.compile(r"\[(N\d+(?:\s*,\s*N\d+)*)\]")


def renumber_citations(text: str, notes: List[Note]) -> Tuple[str, List[Source]]:
    """Turn note citations ([N3, N7]) into numbered source citations ([1, 2])."""
    by_id = {n.id: n for n in notes}
    url_num: Dict[str, int] = {}
    sources: List[Source] = []

    def repl(m: "re.Match[str]") -> str:
        nums: List[int] = []
        for nid in re.split(r"\s*,\s*", m.group(1)):
            note = by_id.get(nid)
            if not note:
                continue
            if note.url not in url_num:
                url_num[note.url] = len(sources) + 1
                sources.append(Source(url_num[note.url], note.title, note.url))
            if url_num[note.url] not in nums:
                nums.append(url_num[note.url])
        return "[" + ", ".join(map(str, nums)) + "]" if nums else ""

    return _CITE.sub(repl, text), sources


def _strip_think_tags(text: str) -> str:
    # Some models inline their reasoning in <think> tags instead of a separate field.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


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
    ):
        self.config = config or Config()
        c = self.config
        self.persona = persona or Persona.load(c.persona_path)
        self.llm = llm or OllamaClient(
            c.ollama_url, timeout=c.request_timeout, num_ctx=c.num_ctx, keep_alive=c.keep_alive
        )
        self._search = search  # created lazily so direct-mode runs need no search package
        self.fetcher = fetcher or Fetcher(c.fetch_timeout, c.max_page_bytes, c.user_agent)
        self.on_event = on_event

    @property
    def search(self) -> SearchBackend:
        if self._search is None:
            c = self.config
            self._search = make_search(c.search_backend, c.searxng_url, c.fetch_timeout)
        return self._search

    # ----- LLM wrappers ----------------------------------------------------------
    def _today(self) -> str:
        return _dt.date.today().isoformat()

    def _ask(self, stage: str, model: str, system: str, user: str, *, temperature: float = 0.6,
             think: Optional[bool] = None, history: Optional[List[Message]] = None) -> str:
        resp = self.llm.chat(
            model,
            [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": user}],
            temperature=temperature,
            think=think,
        )
        text = _strip_think_tags(resp.content)
        self.trace.log(stage, "", kind="llm", model=model, system=system, user=user,
                       thinking=resp.thinking, output=text)
        return text

    def _ask_json(self, stage: str, model: str, system: str, user: str, schema: Dict[str, Any], *,
                  temperature: float = 0.2, think: Optional[bool] = False) -> Dict[str, Any]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for attempt in range(2):
            resp = self.llm.chat(model, messages, temperature=temperature, schema=schema, think=think)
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
        if forced and not history:
            return forced, question  # nothing to resolve, skip the call
        if history:
            user = (f"Conversation so far:\n{render_history(history, self.persona.name)}\n\n"
                    f"Latest message: {question}")
        else:
            user = f"Latest message: {question}"
        data = self._ask_json(
            "route", self.config.model_for("fast"),
            P.ROUTE_SYSTEM.format(today=self._today(), name=self.persona.name,
                                  creator=self.persona.creator or "its creator"),
            user, P.ROUTE_SCHEMA,
        )
        mode = forced or data.get("mode", "research")
        mode = mode if mode in ("direct", "research") else "research"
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
        data = self._ask_json("plan", c.model_for("fast"), system, user, P.PLAN_SCHEMA)

        pairs: List[Tuple[str, str]] = []
        seen = {q.lower().strip() for q in self.pad.queries_done}
        for sq in data.get("subquestions", []) or []:
            sub = str(sq.get("question", "")).strip() or question
            for q in sq.get("queries", []) or []:
                q = str(q).strip()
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
        return [self.pad.add_note(f, page.url, title, hit.subquestion, round_) for f in facts]

    def gather(self, question: str, pairs: List[Tuple[str, str]], round_: int) -> List[Note]:
        hits = self.run_searches(pairs)
        if not hits:
            return []
        pages = self.fetcher.fetch_many([h.result.url for h in hits], self.config.fetch_workers)
        new_notes: List[Note] = []
        for hit, page in zip(hits, pages):
            self.pad.urls_seen.add(hit.result.url)
            if not page.ok:
                self.trace.log("fetch", f"skip {hit.result.url} ({page.error or 'empty'})")
                continue
            notes = self.distil(question, hit, page, round_)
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

    def draft(self, question: str, notes_text: str) -> List[Draft]:
        c = self.config
        drafts = []
        for spec in c.drafters:
            model = spec.model or c.model
            role = P.ROLES.get(spec.role, spec.role)  # unknown role = treat as custom instruction
            text = self._ask(
                "draft", model, P.DRAFT_SYSTEM.format(role=role, today=self._today()),
                f"Question: {question}\n\nResearch notes:\n{notes_text}",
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
            f"Question: {question}\n\nResearch notes:\n{notes_text}\n\nDrafts:\n{drafts_text}",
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
        return self._ask(
            "write", c.model_for("writer"),
            P.WRITE_SYSTEM.format(voice=self.persona.voice(), today=self._today()),
            user, temperature=0.3, think=c.thinks("write"),
        )

    def answer_directly(self, message: str, history: Optional[List[Message]] = None) -> str:
        c = self.config
        system = P.DIRECT_SYSTEM.format(voice=self.persona.voice(), today=self._today(),
                                        knowledge=self.persona.knowledge_block())
        return self._ask("direct", c.model_for("writer"), system, message,
                         temperature=0.5, think=c.thinks("direct"), history=history)

    # ----- main entry ------------------------------------------------------------
    def run(self, question: str, history: Optional[List[Message]] = None) -> Result:
        """Answer `question`. `history` is earlier chat as [{"role": "user"|"assistant", "content": ...}]."""
        self.trace = Trace(self.on_event)
        self.pad = Scratchpad()
        c = self.config
        start = time.monotonic()
        history = clean_history(history, c.history_messages, c.history_chars)
        original = question
        self.trace.log("effort", c.describe())

        mode, question = self.route(question, history)
        if mode == "direct":
            answer = self.answer_directly(original, history)
            elapsed = time.monotonic() - start
            self.trace.log("done", f"answered directly in {elapsed:.0f}s")
            return Result(original, answer, "direct", trace=self.trace, effort=c.effort, elapsed=elapsed)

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
        answer, sources = renumber_citations(raw, self.pad.notes)
        elapsed = time.monotonic() - start
        self.trace.log("done", f"finished after {rounds} round(s) in {elapsed:.0f}s, "
                               f"{len(sources)} sources cited")
        return Result(original, answer, "research", sources, rounds, list(self.pad.notes),
                      drafts, review, self.trace, c.effort, elapsed)


def ask(question: str, history: Optional[List[Message]] = None, effort: str = "medium",
        **config_kwargs: Any) -> Result:
    """One-liner: ponder.ask("...", effort="low", model="qwen3:14b")."""
    return Researcher(Config.from_effort(effort, **config_kwargs)).run(question, history)
