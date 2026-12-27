"""Download pages and turn them into plain text.

Everything downloaded is treated as untrusted data: it is only ever read as text,
never executed, and it reaches the model wrapped in <source> tags.
"""
from __future__ import annotations

import io
import ipaddress
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import List, Optional, Tuple


@dataclass
class Page:
    url: str
    title: str = ""
    text: str = ""
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text.strip())


def is_safe_url(url: str) -> bool:
    """Only http(s), and not obviously local/private addresses."""
    try:
        parts = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    host = parts.hostname.lower()
    if host == "localhost" or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass  # a hostname, not an IP literal
    return True


# --- HTML -> text ------------------------------------------------------------
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def _fallback_extract(html: str) -> Tuple[str, str]:
    p = _TextExtractor()
    p.feed(html)
    text = "".join(p.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return p.title.strip(), text.strip()


def extract_html(html: str, url: str = "") -> Tuple[str, str]:
    """Return (title, main text). Uses trafilatura when installed, else a simple parser."""
    try:
        import trafilatura  # type: ignore

        text = trafilatura.extract(html, url=url or None, include_comments=False, favor_recall=True)
        if text and len(text) > 200:
            meta = trafilatura.extract_metadata(html)
            title = (meta.title if meta and meta.title else "") or _fallback_extract(html)[0]
            return title, text
    except ImportError:
        pass
    except Exception:
        pass
    return _fallback_extract(html)


def extract_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        raise RuntimeError("PDF found but pypdf isn't installed (pip install pypdf)")
    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages[:60])


# --- fetching ----------------------------------------------------------------
class Fetcher:
    def __init__(self, timeout: float = 15.0, max_bytes: int = 4_000_000, user_agent: str = "ponder"):
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.user_agent = user_agent

    def fetch(self, url: str) -> Page:
        if not is_safe_url(url):
            return Page(url, error="blocked url")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept": "text/html,application/pdf,text/plain;q=0.9,*/*;q=0.5"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                data = resp.read(self.max_bytes + 1)
                charset = resp.headers.get_content_charset() or "utf-8"
        except Exception as e:  # network errors are normal; just skip the page
            return Page(url, error=f"{type(e).__name__}: {e}")
        if len(data) > self.max_bytes:
            data = data[: self.max_bytes]
        try:
            if "pdf" in ctype or url.lower().endswith(".pdf"):
                return Page(url, title=url.rsplit("/", 1)[-1], text=extract_pdf(data))
            body = data.decode(charset, "replace")
            if "html" in ctype or "<html" in body[:2000].lower():
                title, text = extract_html(body, url)
                return Page(url, title=title, text=text)
            if ctype.startswith("text/") or "json" in ctype:
                return Page(url, title=url, text=body)
            return Page(url, error=f"unsupported content type {ctype!r}")
        except Exception as e:
            return Page(url, error=f"extract failed: {e}")

    def fetch_many(self, urls: List[str], workers: int = 6) -> List[Page]:
        if not urls:
            return []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            return list(pool.map(self.fetch, urls))
