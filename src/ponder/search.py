"""Web search backends."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    content: str = ""                          # full text, if known (papers: the abstract)
    meta: Dict[str, Any] = field(default_factory=dict)   # e.g. paper authors/year/DOI


class SearchBackend(Protocol):
    def search(self, query: str, n: int = 5) -> List[SearchResult]: ...


class DuckDuckGoSearch:
    """Uses the `ddgs` package (or its older name `duckduckgo_search`). No API key needed."""

    def __init__(self):
        try:
            from ddgs import DDGS  # type: ignore
        except ImportError:
            try:
                from duckduckgo_search import DDGS  # type: ignore
            except ImportError as e:
                raise ImportError(
                    "DuckDuckGo search needs the `ddgs` package: pip install ddgs"
                ) from e
        self._DDGS = DDGS

    def search(self, query: str, n: int = 5) -> List[SearchResult]:
        with self._DDGS() as ddg:
            rows = ddg.text(query, max_results=n) or []
        return [
            SearchResult(r.get("title", ""), r.get("href") or r.get("url", ""), r.get("body", ""))
            for r in rows
            if r.get("href") or r.get("url")
        ]


class SearxngSearch:
    """Self-hosted SearXNG. Enable the JSON format in its settings.yml:
        search:
          formats: [html, json]
    """

    def __init__(self, base_url: str = "http://localhost:8080", timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def search(self, query: str, n: int = 5) -> List[SearchResult]:
        url = f"{self.base_url}/search?" + urllib.parse.urlencode({"q": query, "format": "json"})
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [
            SearchResult(r.get("title", ""), r["url"], r.get("content", ""))
            for r in data.get("results", [])[:n]
            if r.get("url")
        ]


def make_search(backend: str, searxng_url: str = "", timeout: float = 15.0) -> SearchBackend:
    backend = backend.lower()
    if backend in ("duckduckgo", "ddg"):
        return DuckDuckGoSearch()
    if backend == "searxng":
        return SearxngSearch(searxng_url, timeout)
    raise ValueError(f"Unknown search backend: {backend!r}")
