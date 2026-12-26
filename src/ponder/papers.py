"""Search real academic papers (Semantic Scholar, then arXiv) and make BibTeX for them.

Used by research mode. Results carry the abstract as their text, so no paywalled page has to be
fetched, and the paper's metadata (authors, year, venue, DOI/arXiv id) travels with every note
taken from it, so citations and BibTeX are exact rather than remembered.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence

from .search import SearchBackend, SearchResult

S2_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = "title,authors,year,venue,abstract,externalIds,url,citationCount,publicationTypes,journal"
ARXIV_URL = "http://export.arxiv.org/api/query"
_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _get(url: str, timeout: float, headers: Optional[Dict[str, str]] = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ponder-shep/0.6 (research assistant)",
                                               **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def paper_title(meta: Dict[str, Any]) -> str:
    """'Shepherd et al. (2025). Title. Venue' — used as the source's display title."""
    authors = meta.get("authors") or []
    if not authors:
        who = "Unknown"
    else:
        surname = authors[0].split()[-1]
        who = surname if len(authors) == 1 else (f"{surname} & {authors[1].split()[-1]}"
                                                  if len(authors) == 2 else f"{surname} et al.")
    year = meta.get("year") or "n.d."
    venue = f" {meta['venue']}." if meta.get("venue") else ""
    return f"{who} ({year}). {meta.get('title', '').rstrip('.')}.{venue}"


def paper_url(meta: Dict[str, Any]) -> str:
    if meta.get("doi"):
        return f"https://doi.org/{meta['doi']}"
    if meta.get("arxiv"):
        return f"https://arxiv.org/abs/{meta['arxiv']}"
    return meta.get("url", "")


def parse_s2(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for p in data.get("data") or []:
        ids = p.get("externalIds") or {}
        journal = p.get("journal") or {}
        out.append({
            "title": (p.get("title") or "").strip(),
            "authors": [a.get("name", "") for a in p.get("authors") or [] if a.get("name")],
            "year": p.get("year"),
            "venue": p.get("venue") or journal.get("name") or "",
            "abstract": (p.get("abstract") or "").strip(),
            "doi": ids.get("DOI") or "",
            "arxiv": ids.get("ArXiv") or "",
            "url": p.get("url") or "",
            "citations": p.get("citationCount"),
            "type": "article" if "JournalArticle" in (p.get("publicationTypes") or []) else
                    ("inproceedings" if "Conference" in (p.get("publicationTypes") or []) else "misc"),
            "volume": journal.get("volume", ""), "pages": (journal.get("pages") or "").strip(),
        })
    return out


def parse_arxiv(xml: bytes) -> List[Dict[str, Any]]:
    root = ET.fromstring(xml)
    out = []
    for e in root.findall("a:entry", _ATOM):
        def text(tag: str) -> str:
            node = e.find(tag, _ATOM)
            return " ".join((node.text or "").split()) if node is not None and node.text else ""
        raw_id = text("a:id")
        arxiv_id = re.sub(r"v\d+$", "", raw_id.rsplit("/abs/", 1)[-1]) if raw_id else ""
        published = text("a:published")
        journal = text("arxiv:journal_ref")
        out.append({
            "title": text("a:title"),
            "authors": [" ".join((a.findtext("a:name", "", _ATOM)).split()) for a in e.findall("a:author", _ATOM)],
            "year": int(published[:4]) if published[:4].isdigit() else None,
            "venue": journal or "arXiv",
            "abstract": text("a:summary"),
            "doi": text("arxiv:doi"),
            "arxiv": arxiv_id,
            "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id,
            "citations": None,
            "type": "article" if journal else "misc",
            "volume": "", "pages": "",
        })
    return out


def _to_result(meta: Dict[str, Any]) -> Optional[SearchResult]:
    if not meta.get("title") or not meta.get("abstract"):
        return None  # nothing to take notes from
    head = paper_title(meta)
    cites = f"\nCited by: {meta['citations']}" if meta.get("citations") is not None else ""
    body = f"{head}\n\nAbstract: {meta['abstract']}{cites}"
    return SearchResult(head, paper_url(meta), meta["abstract"][:300], content=body, meta=meta)


class PaperSearch:
    """Semantic Scholar first (no key needed, rate-limited), arXiv when that fails or is thin."""

    def __init__(self, timeout: float = 20.0, s2_api_key: Optional[str] = None):
        self.timeout = timeout
        self.s2_api_key = s2_api_key
        self._last_s2 = 0.0

    def _s2(self, query: str, n: int) -> List[Dict[str, Any]]:
        wait = 1.1 - (time.time() - self._last_s2)  # keep under ~1 request/second
        if wait > 0:
            time.sleep(wait)
        self._last_s2 = time.time()
        url = S2_URL + "?" + urllib.parse.urlencode({"query": query, "limit": n, "fields": S2_FIELDS})
        headers = {"x-api-key": self.s2_api_key} if self.s2_api_key else None
        return parse_s2(json.loads(_get(url, self.timeout, headers)))

    def _arxiv(self, query: str, n: int) -> List[Dict[str, Any]]:
        terms = " AND ".join(f"all:{w}" for w in re.findall(r"[\w-]+", query)[:8]) or "all:" + query
        url = ARXIV_URL + "?" + urllib.parse.urlencode({"search_query": terms, "max_results": n,
                                                         "sortBy": "relevance"})
        return parse_arxiv(_get(url, self.timeout))

    def search(self, query: str, n: int = 5) -> List[SearchResult]:
        metas: List[Dict[str, Any]] = []
        try:
            metas = self._s2(query, n)
        except Exception:
            metas = []
        if sum(1 for m in metas if m.get("abstract")) < max(1, n // 2):
            try:
                metas += self._arxiv(query, n)
            except Exception:
                pass
        seen, results = set(), []
        for m in metas:
            key = (m.get("doi") or m.get("arxiv") or m.get("title", "")).lower()
            r = _to_result(m)
            if r and key not in seen:
                seen.add(key)
                results.append(r)
        return results[:n]


class MixedSearch:
    """Papers first, then the web, for each query (research mode)."""

    def __init__(self, papers: SearchBackend, web: Optional[SearchBackend] = None,
                 web_factory: Any = None):
        self.papers = papers
        self._web = web
        self._web_factory = web_factory

    @property
    def web(self) -> Optional[SearchBackend]:
        if self._web is None and self._web_factory is not None:
            try:
                self._web = self._web_factory()
            except Exception:
                self._web_factory = None
        return self._web

    def search(self, query: str, n: int = 5) -> List[SearchResult]:
        papers = self.papers.search(query, max(2, n - n // 3))
        web: List[SearchResult] = []
        if self.web is not None:
            try:
                web = self.web.search(query, max(1, n // 3))
            except Exception:
                web = []
        return papers + web


# --- BibTeX ------------------------------------------------------------------------
def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def bib_key(meta: Dict[str, Any], taken: Optional[set] = None) -> str:
    authors = meta.get("authors") or ["anon"]
    surname = re.sub(r"[^a-z]", "", _ascii(authors[0].split()[-1]).lower()) or "anon"
    word = next((w for w in re.findall(r"[a-z]+", _ascii(meta.get("title", "")).lower())
                 if len(w) > 2 and w not in {"the", "for", "and", "with", "from", "into", "via"}), "paper")
    key = f"{surname}{meta.get('year') or ''}{word}"
    if taken is not None:
        base, n = key, 1
        while key in taken:
            n += 1
            key = f"{base}{chr(ord('a') + n - 2)}" if n <= 27 else f"{base}{n}"
        taken.add(key)
    return key


def _bib_escape(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")


def to_bibtex(metas: Sequence[Dict[str, Any]]) -> str:
    """BibTeX entries for the given paper metadata, in order."""
    taken: set = set()
    entries = []
    for m in metas:
        kind = m.get("type") or "misc"
        fields = [("title", "{" + _bib_escape(m.get("title", "")) + "}"),
                  ("author", " and ".join(_bib_escape(a) for a in m.get("authors") or []))]
        if m.get("year"):
            fields.append(("year", str(m["year"])))
        venue = m.get("venue") or ""
        if kind == "article" and venue:
            fields.append(("journal", _bib_escape(venue)))
        elif kind == "inproceedings" and venue:
            fields.append(("booktitle", _bib_escape(venue)))
        elif venue and venue != "arXiv":
            fields.append(("howpublished", _bib_escape(venue)))
        for f in ("volume", "pages"):
            if m.get(f):
                fields.append((f, str(m[f])))
        if m.get("doi"):
            fields.append(("doi", m["doi"]))
        if m.get("arxiv"):
            fields += [("eprint", m["arxiv"]), ("archivePrefix", "arXiv")]
        if paper_url(m):
            fields.append(("url", paper_url(m)))
        body = ",\n".join(f"  {k} = {{{v}}}" if not v.startswith("{") else f"  {k} = {v}" for k, v in fields if v)
        entries.append(f"@{kind}{{{bib_key(m, taken)},\n{body}\n}}")
    return "\n\n".join(entries) + ("\n" if entries else "")
