"""Finding existing 3D models online and downloading their STL files.

Sources, in order:
- a link in the request: a Printables model, a .stl or .zip file, a GitHub file or folder page, or any
  page that links STLs;
- Printables, through the GraphQL API its own website uses (no key needed; not an official, documented
  API, so it may change);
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
STL_LINK = re.compile(r"""href\s*=\s*["']([^"'#]+?\.(?:stl|3mf|zip)(?:\?[^"']*)?)["']""", re.I)


@dataclass
class ModelHit:
    title: str
    page: str
    source: str                        # "thingiverse", "web", "link"
    author: str = ""
    license: str = ""
    files: List[Tuple[str, str]] = field(default_factory=list)     # (name, url)
    headers: Dict[str, str] = field(default_factory=dict)          # sent with file downloads
    thumb: str = ""                    # a picture of the model (for ones you download yourself)
    file_names: List[str] = field(default_factory=list)            # every printable file it has


@dataclass
class Downloaded:
    hit: ModelHit
    stls: List[Tuple[str, bytes]]      # (file name, STL bytes)


def _fetch(*args: Any, **kw: Any) -> bytes:
    return _get(*args, **kw)      # looked up when called, so tests can swap _get


def _post_fetch(*args: Any, **kw: Any) -> bytes:
    return _post(*args, **kw)


def _post(url: str, payload: Dict[str, Any], timeout: float = 30.0, headers: Optional[Dict[str, str]] = None) -> bytes:
    """POST JSON (for GraphQL). A GraphQL error comes back as its JSON body, not an exception."""
    import urllib.error
    try:
        return _get(url, {"Content-Type": "application/json", "Accept": "application/json", **(headers or {})},
                    MAX_PAGE, timeout, body=json.dumps(payload).encode())
    except urllib.error.HTTPError as e:
        body = e.read(200_000) if e.fp else b""
        if body.lstrip()[:1] == b"{":
            return body
        raise


FILLER = re.compile(r"\b(3d|3-d|three d|models?|stls?|files?|designs?|printables?|print(?:able|ed|ing)?|"
                    r"online|download(?:able)?|free|for|of|a|an|the|existing|ready[- ]made)\b", re.I)


def clean_query(query: str) -> str:
    """"toyota hilux 3d model" -> "toyota hilux": model sites search their own titles, and the extra
    words make them return nothing."""
    out = " ".join(FILLER.sub(" ", query).split())
    return out or " ".join(query.split())


def shorter_queries(query: str) -> List[str]:
    """The query, then shorter versions to try when it finds nothing."""
    words = clean_query(query).split()
    out = [" ".join(words)]
    if len(words) > 2:
        out.append(" ".join(words[:2]))
    if len(words) > 1:
        out.append(max(words, key=len))
    return list(dict.fromkeys(q for q in out if q))


def _get(url: str, headers: Optional[Dict[str, str]] = None, limit: int = MAX_FILE, timeout: float = 30.0,
         body: Optional[bytes] = None) -> bytes:
    if not is_safe_url(url):
        raise ValueError(f"not a public web address: {url}")
    req = urllib.request.Request(url, data=body, headers={"User-Agent": UA, **(headers or {})})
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


def _matrix(text: Optional[str]) -> List[float]:
    """3MF's 3x4 transform "m00 m01 m02 m10 ... m32" as a 12-list (identity when missing)."""
    try:
        vals = [float(x) for x in (text or "").split()]
    except ValueError:
        vals = []
    return vals if len(vals) == 12 else [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]


def _combine(a: List[float], b: List[float]) -> List[float]:
    """Apply a, then b (3MF row-vector convention: p' = p·M)."""
    out = []
    for r in range(4):
        row = a[r * 3:r * 3 + 3] if r < 3 else a[9:12]
        for c in range(3):
            v = sum(row[k] * b[k * 3 + c] for k in range(3))
            out.append(v + (b[9 + c] if r == 3 else 0.0))
    return out


def threemf_to_stl(data: bytes) -> Optional[bytes]:
    """Convert a 3MF (a zip of XML meshes, as Printables, PrusaSlicer and Bambu Studio use) to binary STL.
    Follows components and build transforms; colours and print settings are dropped."""
    import xml.etree.ElementTree as ET
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return None
    objects: Dict[Tuple[str, str], Any] = {}      # (model file, id) -> element
    first = ""
    total = 0
    for info in z.infolist():
        if not info.filename.lower().endswith(".model"):
            continue
        total += info.file_size
        if total > MAX_ZIP_TOTAL:
            return None
        root = ET.fromstring(z.read(info))
        path = "/" + info.filename.lstrip("/")
        if info.filename.lower() == "3d/3dmodel.model":
            first = path
        for el in root.iter():
            if el.tag.endswith("}object") or el.tag == "object":
                objects[(path, el.get("id", ""))] = el
                objects.setdefault(("*", el.get("id", "")), el)
    if not first:
        return None
    main_root = ET.fromstring(z.read(first.lstrip("/")))
    tris: List[Tuple[float, ...]] = []

    def local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    def emit(obj: Any, path: str, m: List[float], depth: int = 0) -> None:
        if depth > 8 or len(tris) > 5_000_000:
            return
        for child in obj:
            if local(child.tag) == "mesh":
                verts = []
                for v in child.iter():
                    if local(v.tag) == "vertex":
                        x, y, zz = float(v.get("x", 0)), float(v.get("y", 0)), float(v.get("z", 0))
                        verts.append((x * m[0] + y * m[3] + zz * m[6] + m[9],
                                      x * m[1] + y * m[4] + zz * m[7] + m[10],
                                      x * m[2] + y * m[5] + zz * m[8] + m[11]))
                for t in child.iter():
                    if local(t.tag) == "triangle":
                        try:
                            a, b, c = (verts[int(t.get(k, -1))] for k in ("v1", "v2", "v3"))
                        except (IndexError, ValueError):
                            continue
                        tris.append((*a, *b, *c))
            elif local(child.tag) == "components":
                for comp in child:
                    ref = comp.get("objectid", "")
                    sub_path = next((v for k, v in comp.attrib.items() if k.endswith("}path") or k == "path"), path)
                    sub = next((objects[k] for k in ((sub_path, ref), (path, ref), ("*", ref)) if k in objects), None)
                    if sub is not None:
                        emit(sub, sub_path, _combine(_matrix(comp.get("transform")), m), depth + 1)

    for item in main_root.iter():
        if local(item.tag) == "item":
            obj = objects.get((first, item.get("objectid", "")))
            if obj is not None:
                emit(obj, first, _matrix(item.get("transform")))
    if not tris:
        return None
    out = bytearray(b"SHEP: converted from 3MF".ljust(80, b" ") + struct.pack("<I", len(tris)))
    for t in tris:
        out += struct.pack("<12fH", 0, 0, 0, *t, 0)
    return bytes(out)


def unpack(name: str, data: bytes) -> List[Tuple[str, bytes]]:
    """STL bytes as they are, a 3MF converted to STL, or the STLs (and 3MFs) inside a zip."""
    if is_stl(data):
        return [(os.path.basename(name) or "model.stl", data)]
    if data[:2] != b"PK":
        return []
    if name.lower().endswith(".3mf"):
        stl = threemf_to_stl(data)
        return [(os.path.splitext(os.path.basename(name))[0] + ".stl", stl)] if stl else []
    out: List[Tuple[str, bytes]] = []
    total = 0
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = [i for i in z.infolist() if i.filename.lower().endswith(".stl")] or \
                [i for i in z.infolist() if i.filename.lower().endswith(".3mf")]
            for info in names:
                if info.file_size > MAX_FILE:
                    continue
                total += info.file_size
                if total > MAX_ZIP_TOTAL or len(out) >= 20:
                    break
                body = z.read(info)
                if is_stl(body):
                    out.append((os.path.basename(info.filename), body))
                elif info.filename.lower().endswith(".3mf"):
                    out += unpack(info.filename, body)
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
                    for f in files if str(f.get("name", "")).lower().endswith((".stl", ".3mf"))]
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


def printables_token() -> str:
    return os.environ.get("SHEP_PRINTABLES_TOKEN", "").strip().removeprefix("Bearer ").strip()


class Printables:
    """Printables.com through the GraphQL API the site itself uses (not an official, documented API).

    Searching and model details work without an account. Since late 2026 Printables only hands out
    download links to signed-in users (anonymous requests need a Cloudflare Turnstile check that only a
    real browser passes), so without SHEP_PRINTABLES_TOKEN the models found are listed for you to
    download yourself, with their pictures and links."""

    API = "https://api.printables.com/graphql/"
    # field names checked against the live API (Dec 2026); search items don't take a user {...}
    SEARCH = ("query SearchModels($query: String!, $limit: Int) { result: searchPrints2(query: $query, "
              "printType: print, limit: $limit) { items { id name slug } } }")
    FILES = ("query ModelFiles($id: ID!) { model: print(id: $id) { id name slug user { publicUsername } "
             "image { filePath } license { name abbreviation } stls { id name fileSize } } }")
    MEDIA = "https://media.printables.com/"
    LINK = ("mutation GetDownloadLink($id: ID!, $modelId: ID!, $fileType: DownloadFileTypeEnum!, "
            "$source: DownloadSourceEnum!) { getDownloadLink(id: $id, printId: $modelId, fileType: $fileType, "
            "source: $source) { ok errors { field messages } output { link } } }")

    def __init__(self, poster: Callable[..., bytes] = _post_fetch, per_model: int = 3, token: Optional[str] = None):
        self.post = poster
        self.per_model = per_model
        self.token = printables_token() if token is None else token
        self.problems: List[str] = []        # why models were skipped, for the reply
        self.tried: List[str] = []
        self.manual: List[ModelHit] = []     # found, but Printables wouldn't let SHEP download them
        self.blocked = ""                    # why downloads are refused (e.g. "turnstile_verification_failed")

    def _gql(self, query: str, variables: Dict[str, Any], auth: bool = False) -> Dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.token}"} if auth and self.token else None
        payload = {"query": query, "variables": variables}
        out = json.loads(self.post(self.API, payload, headers=headers) if headers else self.post(self.API, payload))
        if isinstance(out, dict) and out.get("errors") and isinstance(out.get("data"), dict) \
                and not any(out["data"].values()):
            out["data"] = None
        if not isinstance(out, dict) or not isinstance(out.get("data"), dict):
            msgs = "; ".join(str(e.get("message", e)) for e in (out.get("errors") or [])[:2]) \
                if isinstance(out, dict) else ""
            raise ValueError(f"Printables answered with an error{': ' + msgs if msgs else ''}")
        return out["data"]

    @staticmethod
    def model_id(url: str) -> Optional[str]:
        m = re.search(r"printables\.com/(?:[a-z]{2}/)?model/(\d+)", url)
        return m.group(1) if m else None

    def search(self, query: str, n: int = 3) -> List[ModelHit]:
        items: List[Dict[str, Any]] = []
        for q in shorter_queries(query):
            self.tried.append(q)
            items = (self._gql(self.SEARCH, {"query": q, "limit": max(n * 3, 8)}).get("result") or {}).get("items") or []
            if items:
                break
        hits: List[ModelHit] = []
        for item in items:
            hit = self.model(str(item.get("id", "")))
            if hit:
                hits.append(hit)
            if len(hits) >= n or len(self.manual) >= n:
                break
        return hits

    def model(self, mid: str) -> Optional[ModelHit]:
        if not mid.isdigit():
            return None
        try:
            m = self._gql(self.FILES, {"id": mid}).get("model") or {}
        except Exception as e:
            self.problems.append(f"Printables model {mid}: {e}")
            return None
        stls = [f for f in m.get("stls") or [] if str(f.get("name", "")).lower().endswith((".stl", ".3mf"))
                and int(f.get("fileSize") or 0) <= MAX_FILE]
        if not stls:
            return None
        stls.sort(key=lambda f: (not str(f.get("name", "")).lower().endswith(".stl"), -int(f.get("fileSize") or 0)))
        files: List[Tuple[str, str]] = []
        why = ""
        for f in stls[: self.per_model] if not self.blocked else []:
            try:
                got = self._gql(self.LINK, {"id": str(f["id"]), "modelId": mid, "fileType": "stl",
                                            "source": "model_detail"}, auth=True).get("getDownloadLink") or {}
            except Exception as e:
                why = str(e)
                continue
            link = (got.get("output") or {}).get("link") if got.get("ok") else None
            if link:
                files.append((str(f["name"]), str(link)))
            else:
                errs = got.get("errors") or []
                why = "; ".join(m2 for e in errs for m2 in (e.get("messages") or [])) or json.dumps(got)[:200]
                if not self.token or "turnstile" in why.lower() or "login" in why.lower() or not errs:
                    self.blocked = why or "no download link"
                    break
        slug = m.get("slug") or ""
        page = f"https://www.printables.com/model/{mid}" + (f"-{slug}" if slug else "")
        thumb = ((m.get("image") or {}).get("filePath") or "")
        hit = ModelHit(m.get("name") or f"Printables model {mid}", page, "printables",
                       (m.get("user") or {}).get("publicUsername", ""), "", files,
                       thumb=self.MEDIA + thumb.lstrip("/") if thumb else "",
                       file_names=[str(f.get("name")) for f in stls])
        got_lic = m.get("license") or {}
        lic = got_lic.get("name") or ""
        if got_lic.get("abbreviation") and got_lic["abbreviation"] not in lic:
            lic += f" ({got_lic['abbreviation']})"
        hit.license = lic
        if not files:
            if self.blocked:
                self.manual.append(hit)
            else:
                self.problems.append(f"Printables \"{hit.title}\": {why or 'no download link'}")
            return None
        return hit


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


__all__ = ["printables_token", "clean_query", "shorter_queries", "ModelHit", "Downloaded", "Printables", "Thingiverse", "WebModels", "threemf_to_stl", "download", "unpack", "is_stl",
           "links_on_page", "github_raw", "thingiverse_token"]
