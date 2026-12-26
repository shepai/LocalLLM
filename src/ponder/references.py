"""Reference pictures for 3D design mode.

Before designing, SHEP gathers pictures of what it's meant to make: images you attach, renders of
STL files you attach, and (when you attach none and name a specific object) a few pictures from a
web image search. The vision model breaks them down into parts, and the check compares SHEP's
renders against them.

Downloaded pictures are only shown to the vision model. They aren't saved into your files.
"""
from __future__ import annotations

import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Tuple

from .fetch import is_safe_url

IMAGE_EXT = {".png", ".jpg", ".jpeg"}


@dataclass
class Reference:
    label: str                 # "photo.jpg", "render of arm.stl (iso)", "web: <title>"
    data: bytes                # PNG or JPEG
    source: str = ""           # page URL for web pictures
    kind: str = "attached"     # attached | model | web


@dataclass
class ImageHit:
    title: str
    image: str                 # full-size image URL
    thumbnail: str = ""
    page: str = ""


class ImageSearchBackend(Protocol):
    def images(self, query: str, n: int = 4) -> List[ImageHit]: ...


def image_kind(data: bytes) -> Optional[str]:
    """'png' / 'jpeg' from the file's first bytes, else None (vision models want one of these)."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    return None


def image_size(data: bytes) -> Optional[Tuple[int, int]]:
    """(width, height) of a PNG or JPEG, without decoding it."""
    kind = image_kind(data)
    try:
        if kind == "png":
            w, h = struct.unpack(">II", data[16:24])
            return w, h
        if kind == "jpeg":
            i = 2
            while i + 9 < len(data):
                if data[i] != 0xFF:
                    i += 1
                    continue
                marker = data[i + 1]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    h, w = struct.unpack(">HH", data[i + 5:i + 9])
                    return w, h
                (length,) = struct.unpack(">H", data[i + 2:i + 4])
                i += 2 + length
    except struct.error:
        return None
    return None


def describe_image(name: str, data: bytes) -> str:
    size = image_size(data)
    return f"{name}: picture" + (f", {size[0]} x {size[1]} px" if size else "")


class DuckDuckGoImages:
    """Image search with the `ddgs` package (already used for web search)."""

    def __init__(self):
        try:
            from ddgs import DDGS  # type: ignore
        except ImportError:
            from duckduckgo_search import DDGS  # type: ignore
        self._DDGS = DDGS

    def images(self, query: str, n: int = 4) -> List[ImageHit]:
        with self._DDGS() as ddg:
            rows = list(ddg.images(query, max_results=max(n * 2, 6)) or [])
        out = []
        for r in rows:
            img = r.get("image") or ""
            if img:
                out.append(ImageHit(r.get("title") or "", img, r.get("thumbnail") or "", r.get("url") or ""))
        return out[: n * 2]


def download_image(url: str, timeout: float = 10.0, max_bytes: int = 4_000_000,
                   user_agent: str = "Mozilla/5.0 (SHEP 3D design references)") -> Optional[bytes]:
    """A PNG/JPEG from the web, or None. Only public http(s) addresses; nothing else is accepted."""
    if not url or not is_safe_url(url):
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "image/png,image/jpeg,*/*;q=0.5"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not is_safe_url(resp.geturl()):
                return None
            data = resp.read(max_bytes + 1)
    except Exception:
        return None
    if len(data) > max_bytes or len(data) < 500 or not image_kind(data):
        return None
    size = image_size(data)
    if size and min(size) < 96:          # icons and tracking pixels
        return None
    return data


def search_references(backend: ImageSearchBackend, query: str, n: int,
                      downloader: Any = None) -> List[Reference]:
    """Up to n downloaded pictures for the query. Thumbnails first: they're small and quick."""
    downloader = downloader or download_image
    try:
        hits = backend.images(query, n)
    except Exception:
        return []

    def get(hit: ImageHit) -> Optional[Reference]:
        for url in (hit.thumbnail, hit.image):
            data = downloader(url)
            if data:
                return Reference(f"web: {hit.title or query}"[:90], data, hit.page or hit.image, "web")
        return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        found = [r for r in pool.map(get, hits) if r]
    return found[:n]


def model_references(name: str, data: bytes, views=("iso", "front", "right")) -> List[Reference]:
    """Renders of an attached STL, so the vision model can see its shape."""
    try:
        from .mesh import render_views, stl_triangles
        imgs = render_views(stl_triangles(data), 384, views)
    except Exception:
        return []
    return [Reference(f"render of {name} ({v} view)", png, "", "model") for v, png in imgs.items()]


__all__ = ["Reference", "ImageHit", "ImageSearchBackend", "DuckDuckGoImages", "download_image",
           "search_references", "model_references", "image_kind", "image_size", "describe_image", "IMAGE_EXT"]
