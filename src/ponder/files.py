"""Files in (context for a question) and files out (what the model writes).

Input:  load_inputs(["notes/", "paper.pdf"]) -> [InputFile(id="F1", path="notes/a.md", text=...), ...]
Output: the model writes blocks like

    <<<FILE src/main.py>>>
    ...complete file...
    <<<END FILE>>>

and parse_file_blocks() turns them into OutputFile objects. write_outputs() only ever writes
inside the folder you give it: absolute paths and ".." are refused, nothing is overwritten
unless you ask, and nothing written is ever run.
"""
from __future__ import annotations

import io
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .fetch import extract_html, extract_pdf

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
             ".pytest_cache", ".idea", ".vscode", "dist", "build", ".ipynb_checkpoints"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".mp3", ".wav", ".mp4", ".mov",
              ".avi", ".zip", ".gz", ".tar", ".7z", ".rar", ".exe", ".dll", ".so", ".bin", ".pyc",
              ".o", ".a", ".stl", ".3mf", ".step", ".stp", ".obj", ".glb", ".npy", ".npz", ".pt",
              ".pth", ".onnx", ".h5", ".pkl", ".db", ".sqlite", ".woff", ".woff2", ".ttf", ".otf"}


@dataclass
class InputFile:
    id: str          # "F1", "F2", ... used for citations
    path: str        # display path, relative to what you attached
    text: str
    data: Optional[bytes] = None     # raw bytes for 3D models (.stl), which the design tools can edit

    @property
    def chars(self) -> int:
        return len(self.text)


@dataclass
class OutputFile:
    path: str        # safe relative path, forward slashes
    content: str = ""                 # text files
    data: Optional[bytes] = None      # binary files (renders, STL); takes precedence over content

    @property
    def size(self) -> int:
        return len(self.data) if self.data is not None else len(self.content.encode("utf-8"))

    @property
    def is_binary(self) -> bool:
        return self.data is not None

    @property
    def kind(self) -> str:
        ext = PurePosixPath(self.path.lower()).suffix
        if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
            return "image"
        if ext in (".stl", ".3mf", ".obj"):
            return "model"
        return "binary" if self.is_binary else "text"

    def as_bytes(self) -> bytes:
        return self.data if self.data is not None else self.content.encode("utf-8")


class FileError(ValueError):
    pass


# --- reading ----------------------------------------------------------------------
def extract_docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:tab/>", "\t", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    for a, b in (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&apos;", "'")):
        text = text.replace(a, b)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def bytes_to_text(name: str, data: bytes) -> Optional[str]:
    """Best-effort text from a file's bytes. None if it isn't something we can read."""
    ext = PurePosixPath(name.lower()).suffix
    if ext in BINARY_EXT:
        return None
    try:
        if ext == ".pdf":
            return extract_pdf(data)
        if ext == ".docx":
            return extract_docx(data)
    except Exception:
        return None
    if b"\x00" in data[:4096]:
        return None  # binary
    text = data.decode("utf-8", "replace")
    if text.count("\ufffd") > max(20, len(text) // 50):
        text = data.decode("latin-1")
    if ext in (".html", ".htm"):
        title, body = extract_html(text, name)
        return f"{title}\n\n{body}".strip() if title else body
    return text


MODEL_EXT = {".stl", ".png", ".jpg", ".jpeg"}


def model_input(fid: str, name: str, data: bytes) -> Optional[InputFile]:
    """An attached 3D model or picture: kept as bytes, with a one-line description as its text.
    3D design mode uses them as references (and STLs as models to edit)."""
    ext = PurePosixPath(name.lower()).suffix
    if ext not in MODEL_EXT or len(data) < 84:
        return None
    if ext != ".stl":
        from .references import describe_image, image_size
        size = image_size(data)
        if not size or min(size) < 16:     # not a real picture
            return None
        return InputFile(fid, name, describe_image(name, data), data)
    try:
        from .mesh import describe_stl
        text = describe_stl(name, data)
    except ImportError:   # no numpy: still usable by the tools
        text = f"{name}: an STL file ({len(data):,} bytes)"
    return InputFile(fid, name, text, data)


def _walk(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(filenames):
            if not f.startswith("."):
                yield Path(dirpath) / f


def load_inputs(paths: Sequence[Union[str, Path]], *, max_files: int = 200,
                max_file_bytes: int = 5_000_000) -> List[InputFile]:
    """Read files and folders (recursively) into InputFiles. Unreadable/binary files are skipped."""
    out: List[InputFile] = []
    for p in paths:
        p = Path(p).expanduser()
        if not p.exists():
            raise FileError(f"not found: {p}")
        items = [(f, f.relative_to(p.parent)) for f in _walk(p)] if p.is_dir() else [(p, Path(p.name))]
        for file, rel in items:
            if len(out) >= max_files:
                return out
            try:
                if file.stat().st_size > max_file_bytes * (10 if file.suffix.lower() in MODEL_EXT else 1):
                    continue
                raw = file.read_bytes()
                model = model_input(f"F{len(out) + 1}", rel.as_posix(), raw)
                if model:
                    out.append(model)
                    continue
                text = bytes_to_text(file.name, raw)
            except OSError:
                continue
            if text and text.strip():
                out.append(InputFile(f"F{len(out) + 1}", rel.as_posix(), text))
    return out


def load_bytes(items: Sequence[Tuple[str, bytes]], *, max_files: int = 200) -> List[InputFile]:
    """Uploaded files (name, bytes) -> InputFiles. Names may include folders ("notes/a.md")."""
    out: List[InputFile] = []
    for name, data in items[:max_files]:
        clean = safe_relpath(name, strict=False) or "upload.txt"
        model = model_input(f"F{len(out) + 1}", clean, data)
        if model:
            out.append(model)
            continue
        text = bytes_to_text(clean, data)
        if text and text.strip():
            out.append(InputFile(f"F{len(out) + 1}", clean, text))
    return out


def describe_inputs(files: Sequence[InputFile]) -> str:
    return "\n".join(f"[{f.id}] {f.path} ({f.chars:,} chars)" for f in files)


# --- writing ----------------------------------------------------------------------
_BLOCK = re.compile(r"<<<FILE\s+(.+?)\s*>>>[ \t]*\r?\n(.*?)\r?\n?<<<END FILE>>>", re.S)
_WINDOWS_BAD = set('<>:"|?*')


def safe_relpath(path: str, strict: bool = True) -> Optional[str]:
    """Normalise a model-supplied path to a safe relative POSIX path, or None if it isn't safe.
    strict=False tidies up instead of refusing (used for uploaded file names)."""
    p = path.strip().strip("`'\"").replace("\\", "/")
    if not p or "\x00" in p:
        return None
    if re.match(r"^[a-zA-Z]:", p) or p.startswith("/") or p.startswith("~"):
        if strict:
            return None
        p = re.sub(r"^([a-zA-Z]:)?/*~?", "", p)
    parts = []
    for part in p.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if strict:
                return None
            continue
        if any(c in _WINDOWS_BAD for c in part) or part.endswith(" ") or part.endswith("."):
            if strict:
                return None
            part = "".join("_" if c in _WINDOWS_BAD else c for c in part).rstrip(" .") or "_"
        parts.append(part)
    return "/".join(parts) or None


def parse_file_blocks(text: str) -> Tuple[str, List[OutputFile], List[str]]:
    """Split a reply into (text without the blocks, files, problems)."""
    files: List[OutputFile] = []
    problems: List[str] = []
    seen: Dict[str, int] = {}

    def repl(m: "re.Match[str]") -> str:
        raw, content = m.group(1), m.group(2)
        path = safe_relpath(raw)
        if not path:
            problems.append(f"refused unsafe path {raw!r}")
            return ""
        if path in seen:  # later version of the same file wins
            files[seen[path]] = OutputFile(path, content)
        else:
            seen[path] = len(files)
            files.append(OutputFile(path, content))
        return f"`{path}`"

    cleaned = _BLOCK.sub(repl, text)
    if "<<<FILE" in cleaned:
        problems.append("a file block was not closed with <<<END FILE>>> and was skipped")
        cleaned = re.sub(r"<<<FILE.*", "", cleaned, flags=re.S)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, files, problems


def write_outputs(files: Sequence[OutputFile], out_dir: Union[str, Path], *, force: bool = False) -> List[Path]:
    """Write files under out_dir. Checks everything first, so it writes all or nothing."""
    root = Path(out_dir).expanduser().resolve()
    targets = []
    for f in files:
        rel = safe_relpath(f.path)
        if not rel:
            raise FileError(f"unsafe path: {f.path!r}")
        target = (root / rel).resolve()
        if root != target and root not in target.parents:
            raise FileError(f"path escapes the output folder: {f.path!r}")
        targets.append((target, f))
    existing = [str(t) for t, _ in targets if t.exists()]
    if existing and not force:
        raise FileError("these files already exist (use --force to overwrite):\n  " + "\n  ".join(existing))
    written = []
    for target, f in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f.as_bytes())
        written.append(target)
    return written


def zip_outputs(files: Sequence[OutputFile]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            rel = safe_relpath(f.path)
            if rel:
                z.writestr(rel, f.as_bytes())
    return buf.getvalue()
