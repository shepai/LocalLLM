"""Finding existing 3D models online and downloading their STL files.

Sources, in order:
- a link in the request: a .stl or .zip file, a GitHub file or folder page, or any page that links STLs;
- Thingiverse, if you give SHEP an app token (SHEP_THINGIVERSE_TOKEN, from thingiverse.com/apps/create);
- a web search for pages that link STL files directly (GitHub repositories, project pages, ...).

Every model keeps its title, author, licence and page, so the reply can credit it and say how it
may be used. Downloads are size-capped, zips are unpacked (STLs only), and only public http(s)
addresses are fetched.
"""
from __future__ import annotations

import html
import io
import json
import os
import re
import struct
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .fetch import is_safe_url

MAX_FILE = 100_000_000          # one STL
MAX_ZIP_TOTAL = 300_000_000     # everything unpacked from one zip
MAX_PAGE = 3_000_000
UA = "Mozilla/5.0 (SHEP 3D model finder)"
STL_LINK = re.compile(r"""href\s*=\s*["']([^"'#]+?\.(?:stl|zip)(?:\?[^"']*)?)["']""", re.I)


@dataclass
class ModelHit:
    title: str
    page: str
    source: str                        # "thingiverse", "web", "link"
    author: str = ""
    license: str = ""
    files: List[Tuple[str, str]] = field(default_factory=list)     # (name, url)
    headers: Dict[str, str] = field(default_factory=dict)          # sent with file downloads


@dataclass
class Downloaded:
    hit: ModelHit
    stls: List[Tuple[str, bytes]]      # (file name, STL bytes)


def _fetch(*args: Any, **kw: Any) -> bytes:
    return _get(*args, **kw)      # looked up when called, so tests can swap _get


def _get(url: str, headers: Optional[Dict[str, str]] = None, limit: int = MAX_FILE, timeout: float = 30.0) -> bytes:
    if not is_safe_url(url):
        raise ValueError(f"not a public web address: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if not is_safe_url(resp.geturl()):
            raise ValueError("redirected to a private address")
        data = resp.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"over {limit // 1_000_000} MB")
    return data


def is_stl(data: bytes) -> bool:
    if len(data) < 84:
        return False
    head = data[:512].lstrip()
    if head[:5].lower() == b"solid" and b"facet" in data[:4096]:
        return True
    (n,) = struct.unpack_from("<I", data, 80)
    return n > 0 and 84 + 50 * n == len(data)


def unpack(name: str, data: bytes) -> List[Tuple[str, bytes]]:
    """STL bytes as they are, or the STLs inside a zip (nested folders flattened to their names)."""
    if is_stl(data):
        return [(os.path.basename(name) or "model.stl", data)]
    if data[:2] != b"PK":
        return []
    out: List[Tuple[str, bytes]] = []
    total = 0
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                if not info.filename.lower().endswith(".stl") or info.file_size > MAX_FILE:
                    continue
                total += info.file_size
                if total > MAX_ZIP_TOTAL or len(out) >= 20:
                    break
                body = z.read(info)
                if is_stl(body):
                    out.append((os.path.basename(info.filename), body))
    except zipfile.BadZipFile:
        return []
    return out


def github_raw(url: str) -> str:
    """github.com/<o>/<r>/blob/<ref>/<path> -> raw.githubusercontent.com/<o>/<r>/<ref>/<path>"""
    m = re.match(r"https?://github\.com/([^/]+)/([^/]+)/blob/(.+)$", url)
    return f"https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}/{m.group(3)}" if m else url


def links_on_page(page_url: str, body: bytes) -> List[str]:
    """STL and zip links on a web page, as absolute addresses (GitHub ones as raw files)."""
    text = body.decode("utf-8", errors="replace")
    seen, out = set(), []
    for href in STL_LINK.findall(text):
        url = github_raw(urllib.parse.urljoin(page_url, html.unescape(href)))
        if url not in seen and url.startswith("http"):
            seen.add(url)
            out.append(url)
    return out


class Thingiverse:
    """Thingiverse's API. Needs an app token (free: thingiverse.com/apps/create)."""

    API = "https://api.thingiverse.com"

    def __init__(self, token: str, getter: Callable[..., bytes] = _fetch):
        self.token = token
        self.get = getter

    def _json(self, path: str) -> Any:
        return json.loads(self.get(self.API + path, {"Authorization": f"Bearer {self.token}"}, MAX_PAGE))

    def search(self, query: str, n: int = 3) -> List[ModelHit]:
        data = self._json(f"/search/{urllib.parse.quote(query)}/?type=things&sort=relevant&per_page={max(n * 2, 6)}")
        things = data.get("hits", []) if isinstance(data, dict) else data
        hits: List[ModelHit] = []
        for t in things[: n * 2]:
            try:
                tid = t["id"]
                info = self._json(f"/things/{tid}")
                files = self._json(f"/things/{tid}/files")
            except Exception:
                continue
            stls = [(f.get("name", "model.stl"), f.get("download_url") or f.get("direct_url") or "")
                    for f in files if str(f.get("name", "")).lower().endswith(".stl")]
            stls = [(name, url) for name, url in stls if url]
            if not stls:
                continue
            creator = (info.get("creator") or t.get("creator") or {}).get("name", "")
            hits.append(ModelHit(info.get("name") or t.get("name", "model"), info.get("public_url") or
                                 f"https://www.thingiverse.com/thing:{tid}", "thingiverse", creator,
                                 info.get("license", ""), stls[:3], {"Authorization": f"Bearer {self.token}"}))
            if len(hits) >= n:
                break
        return hits


class WebModels:
    """Pages found by web search that link STL files directly."""

    def __init__(self, search: Any, getter: Callable[..., bytes] = _fetch):
        self.search_backend = search
        self.get = getter

    def search(self, query: str, n: int = 3) -> List[ModelHit]:
        pages: List[Tuple[str, str]] = []
        for q in (f"{query} stl file download", f"{query} stl github"):
            try:
                for r in self.search_backend.search(q, 8):
                    if r.url not in [p for p, _ in pages]:
                        pages.append((r.url, r.title))
            except Exception:
                continue
        hits: List[ModelHit] = []
        for url, title in pages[:12]:
            hit = self.from_page(url, title)
            if hit:
                hits.append(hit)
                if len(hits) >= n:
                    break
        return hits

    def from_page(self, url: str, title: str = "") -> Optional[ModelHit]:
        try:
            body = self.get(url, None, MAX_PAGE, 15.0)
        except Exception:
            return None
        links = links_on_page(url, body)
        stl_first = sorted(links, key=lambda u: not u.lower().split("?")[0].endswith(".stl"))  # page order otherwise
        if not stl_first:
            return None
        m = re.search(rb"<title[^>]*>(.*?)</title>", body, re.I | re.S)
        found = html.unescape(m.group(1).decode("utf-8", "replace")).strip() if m else ""
        page_title = " ".join((found or title or url).split())
        lic = ""
        lm = re.search(rb"(CC[- ]BY[- A-Z0-9.]*|Creative Commons [A-Za-z -]+|MIT License|GPL-?\d|Public Domain|CC0)", body)
        if lm:
            lic = lm.group(1).decode("utf-8", "replace").strip()
        files = [(urllib.parse.unquote(u.split("?")[0].rsplit("/", 1)[-1]), u) for u in stl_first[:6]]
        return ModelHit(page_title[:120], url, "web", "", lic, files)


def download(hit: ModelHit, getter: Callable[..., bytes] = _fetch, per_model: int = 3) -> Downloaded:
    stls: List[Tuple[str, bytes]] = []
    for name, url in hit.files[:6]:
        try:
            data = getter(url, hit.headers or None, MAX_FILE, 60.0)
        except Exception:
            continue
        stls += unpack(name, data)
        if len(stls) >= per_model:
            break
    stls.sort(key=lambda s: -len(s[1]))          # the biggest file is usually the main part
    return Downloaded(hit, stls[:per_model])


def thingiverse_token() -> str:
    return os.environ.get("SHEP_THINGIVERSE_TOKEN", "").strip()


__all__ = ["ModelHit", "Downloaded", "Thingiverse", "WebModels", "download", "unpack", "is_stl",
           "links_on_page", "github_raw", "thingiverse_token"]
