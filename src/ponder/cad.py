"""OpenSCAD tooling for 3D design mode: compile, render views, measure the STL.

Needs OpenSCAD installed (https://openscad.org). SHEP looks for it on PATH, in the usual install
locations, or wherever OPENSCAD points (e.g. OPENSCAD="C:/Program Files/OpenSCAD/openscad.exe").
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SHAPES_FILE = Path(__file__).parent / "cad_shapes" / "shep_shapes.scad"
SHAPES_NAME = "shep_shapes.scad"

# name -> OpenSCAD --camera rotation (rx, ry, rz); --viewall/--autocenter frame the part
VIEWS: Dict[str, Tuple[int, int, int]] = {
    "iso": (55, 0, 25),
    "front": (90, 0, 0),
    "right": (90, 0, 90),
    "top": (0, 0, 0),
}


def find_openscad() -> Optional[str]:
    env = os.environ.get("OPENSCAD")
    if env and Path(env).exists():
        return env
    for name in ("openscad", "openscad-nightly"):
        found = shutil.which(name)
        if found:
            return found
    candidates: List[Path] = []
    if sys.platform.startswith("win"):
        for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                     os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
            candidates += [Path(base) / "OpenSCAD" / "openscad.exe",
                           Path(base) / "OpenSCAD (Nightly)" / "openscad.exe"]
    elif sys.platform == "darwin":
        candidates += [Path("/Applications/OpenSCAD.app/Contents/MacOS/OpenSCAD"),
                       Path.home() / "Applications/OpenSCAD.app/Contents/MacOS/OpenSCAD"]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


# --- STL measurements ---------------------------------------------------------------
@dataclass
class Mesh:
    triangles: List[Tuple[Tuple[float, float, float], ...]]

    @property
    def count(self) -> int:
        return len(self.triangles)

    def bbox(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        xs = [v[0] for t in self.triangles for v in t]
        ys = [v[1] for t in self.triangles for v in t]
        zs = [v[2] for t in self.triangles for v in t]
        if not xs:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def size(self) -> Tuple[float, float, float]:
        lo, hi = self.bbox()
        return hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]

    def volume(self) -> float:
        """Signed-tetrahedron volume (mm³); correct for a closed mesh."""
        v = 0.0
        for a, b, c in self.triangles:
            v += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                  + a[2] * (b[0] * c[1] - b[1] * c[0]))
        return abs(v) / 6.0


def read_stl(data: bytes) -> Mesh:
    """Parse ASCII or binary STL."""
    head = data[:512].lstrip()
    if head.startswith(b"solid") and b"facet" in data[:4096]:
        nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
        verts = [(float(x), float(y), float(z)) for x, y, z in nums]
        return Mesh([tuple(verts[i:i + 3]) for i in range(0, len(verts) - 2, 3)])  # type: ignore[misc]
    if len(data) < 84:
        return Mesh([])
    (n,) = struct.unpack_from("<I", data, 80)
    tris = []
    for i in range(min(n, (len(data) - 84) // 50)):
        vals = struct.unpack_from("<12f", data, 84 + i * 50)
        tris.append((tuple(vals[3:6]), tuple(vals[6:9]), tuple(vals[9:12])))
    return Mesh(tris)  # type: ignore[arg-type]


# --- compiling and rendering ---------------------------------------------------------
@dataclass
class RenderResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stl: Optional[bytes] = None
    images: Dict[str, bytes] = field(default_factory=dict)   # view name -> PNG
    size: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    volume: float = 0.0
    triangles: int = 0
    log: str = ""

    def measurements(self) -> str:
        if not self.ok:
            return "did not compile"
        x, y, z = self.size
        return (f"bounding box {x:.1f} × {y:.1f} × {z:.1f} mm (X × Y × Z), "
                f"volume {self.volume / 1000:.2f} cm³, {self.triangles:,} triangles. {self.shape_hint()}")

    def fill(self) -> float:
        """How much of its bounding box the part fills (0-1)."""
        x, y, z = self.size
        box = x * y * z
        return self.volume / box if box > 0 else 0.0

    def shape_hint(self) -> str:
        """What the volume says about the shape. A solid box fills ~100% of its bounding box, a solid
        cylinder ~79%, a sphere ~52%; hollow or spiky parts fill less."""
        f = self.fill()
        if f <= 0:
            return ""
        x, y, z = self.size
        hint = f"It fills {f:.0%} of its bounding box (solid box ~100%, cylinder ~79%, sphere ~52%)"
        lo, hi = min(x, y, z), max(x, y, z)
        if f >= 0.9:
            hint += ", so it is essentially a solid block: it is NOT round"
        elif 0.74 <= f <= 0.83 and (abs(x - y) <= 0.05 * hi or abs(x - z) <= 0.05 * hi or abs(y - z) <= 0.05 * hi):
            hint += ", like a solid cylinder"
        elif 0.47 <= f <= 0.57 and hi - lo <= 0.05 * hi:
            hint += ", like a solid sphere"
        return hint + "."


def _messages(log: str) -> Tuple[List[str], List[str]]:
    errors, warnings = [], []
    for line in log.splitlines():
        s = line.strip()
        if s.startswith("ERROR") or "Parser error" in s or s.startswith("Execution aborted"):
            errors.append(s)
        elif s.startswith("WARNING"):
            warnings.append(s)
    return errors, warnings


class OpenSCAD:
    def __init__(self, exe: Optional[str] = None, timeout: float = 180.0, image_size: int = 512):
        self.exe = exe or find_openscad()
        self.timeout = timeout
        self.image_size = image_size

    @property
    def available(self) -> bool:
        return bool(self.exe)

    def _run(self, args: List[str], cwd: Path) -> Tuple[int, str]:
        assert self.exe
        try:
            proc = subprocess.run([self.exe, *args], cwd=str(cwd), capture_output=True, text=True,
                                  timeout=self.timeout)
            return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
        except subprocess.TimeoutExpired:
            return 1, f"ERROR: OpenSCAD took longer than {self.timeout:.0f}s and was stopped"

    def render(self, code: str, views: Optional[Dict[str, Tuple[int, int, int]]] = None,
               extra_files: Optional[Dict[str, str]] = None) -> RenderResult:
        """Compile to STL, measure it, and render PNG views. extra_files are written next to the
        model (e.g. attached .scad files it `use`s or `include`s)."""
        if not self.exe:
            return RenderResult(False, ["OpenSCAD isn't installed (get it from https://openscad.org)"])
        views = VIEWS if views is None else views
        with tempfile.TemporaryDirectory(prefix="shep_cad_") as tmp:
            d = Path(tmp)
            (d / SHAPES_NAME).write_text(SHAPES_FILE.read_text(encoding="utf-8"), encoding="utf-8")
            for name, text in (extra_files or {}).items():
                target = d / Path(name).name
                target.write_text(text, encoding="utf-8")
            (d / "model.scad").write_text(prepare_code(code), encoding="utf-8")
            rc, log = self._run(["-o", "model.stl", "model.scad"], d)
            errors, warnings = _messages(log)
            stl_path = d / "model.stl"
            if rc != 0 or not stl_path.exists() or errors:
                return RenderResult(False, errors or [log.strip()[-800:] or "OpenSCAD failed"], warnings, log=log)
            stl = stl_path.read_bytes()
            mesh = read_stl(stl)
            if mesh.count == 0:
                return RenderResult(False, ["The model compiled but is empty (no geometry). "
                                            "Check that the top level actually creates a shape."],
                                    warnings, log=log)
            images: Dict[str, bytes] = {}
            for name, (rx, ry, rz) in views.items():
                out = d / f"{name}.png"
                rc2, log2 = self._run(["-o", out.name, "model.scad", f"--imgsize={self.image_size},{self.image_size}",
                                       "--viewall", "--autocenter", "--projection=p",
                                       "--colorscheme=Tomorrow", f"--camera=0,0,0,{rx},{ry},{rz},0"], d)
                log += log2
                if rc2 == 0 and out.exists():
                    images[name] = out.read_bytes()
            return RenderResult(True, [], warnings, stl, images, mesh.size(), mesh.volume(), mesh.count, log)


# --- SHEP's shape library ---------------------------------------------------------------------
@dataclass
class LibModule:
    name: str
    signature: str      # "torus(R = 20, r = 5, fn = 96)"
    doc: str            # the comment above it
    code: str           # doc comment + module definition


def library() -> Dict[str, LibModule]:
    """Parse shep_shapes.scad into its modules (cached on first use)."""
    global _LIB
    if _LIB is None:
        _LIB = {}
        lines = SHAPES_FILE.read_text(encoding="utf-8").splitlines()
        i = 0
        doc: List[str] = []
        while i < len(lines):
            line = lines[i]
            m = re.match(r"\s*module\s+(\w+)\s*\((.*?)\)\s*\{", line)
            if m:
                depth, block = 0, []
                while i < len(lines):
                    block.append(lines[i])
                    depth += lines[i].count("{") - lines[i].count("}")
                    i += 1
                    if depth <= 0:
                        break
                text = "\n".join(doc + block)
                _LIB[m.group(1)] = LibModule(m.group(1), f"{m.group(1)}({m.group(2)})",
                                             " ".join(d.lstrip("/ ").strip() for d in doc), text)
                doc = []
                continue
            doc = doc + [line] if line.strip().startswith("//") else []
            i += 1
    return _LIB


_LIB: Optional[Dict[str, LibModule]] = None
_USE_LINE = re.compile(r"^\s*(use|include)\s*<\s*shep_shapes\.scad\s*>\s*;?\s*$", re.M)


def library_summary() -> str:
    return "\n".join(f"- {m.signature}: {m.doc}" for m in library().values())


def _calls(code: str) -> List[str]:
    own = set(re.findall(r"\bmodule\s+(\w+)", code))   # the design's own modules win
    return [n for n in library() if n not in own and re.search(rf"(?<![\w.]){n}\s*\(", code)]


def strip_library_shadows(code: str) -> Tuple[str, List[str]]:
    """Remove the model's own definitions of library shapes (e.g. a 'torus' that's really a
    cylinder with a hole), so the tested library version is used. Returns (code, names removed)."""
    lib = library()
    removed: List[str] = []
    out, i = code, 0
    while True:
        m = re.search(r"(?m)^[ \t]*module\s+(\w+)\s*\([^)]*\)\s*\{", out[i:])
        if not m:
            break
        start = i + m.start()
        if m.group(1) not in lib:
            i = i + m.end()
            continue
        depth, j = 0, i + m.end() - 1
        while j < len(out):
            depth += {"{": 1, "}": -1}.get(out[j], 0)
            j += 1
            if depth == 0:
                break
        removed.append(m.group(1))
        out = out[:start] + out[j:]
        i = start
    return out, removed


def same_design(a: str, b: str) -> bool:
    """True if two .scad sources differ only in comments and spacing."""
    def norm(s: str) -> str:
        s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
        s = re.sub(r"//[^\n]*", "", s)
        return re.sub(r"\s+", "", s)
    return norm(a) == norm(b)


def prepare_code(code: str) -> str:
    """Make sure a design that calls library shapes can find them."""
    if _calls(code) and not _USE_LINE.search(code):
        return f"use <{SHAPES_NAME}>\n" + code
    return code


def standalone(code: str) -> str:
    """The final .scad: the library `use` line replaced by the modules it actually needs."""
    lib = library()
    needed: List[str] = []
    todo = _calls(code)
    while todo:
        name = todo.pop(0)
        if name in needed:
            continue
        needed.append(name)
        todo += [n for n in _calls(lib[name].code.split("{", 1)[1]) if n not in needed]
    body = _USE_LINE.sub("", code).strip() + "\n"
    if not needed:
        return body
    return (body + "\n// ---- shapes from SHEP's library (shep_shapes.scad) ----\n\n"
            + "\n\n".join(lib[n].code for n in needed if n in lib) + "\n")


# --- pulling code out of a reply -----------------------------------------------------------
_FENCE = re.compile(r"```(?:openscad|scad)?[ \t]*\r?\n(.*?)```", re.S | re.I)
_BLOCK = re.compile(r"<<<FILE\s+[^>]*?\.scad\s*>>>[ \t]*\r?\n(.*?)\r?\n?<<<END FILE>>>", re.S)


def extract_scad(text: str) -> Optional[str]:
    """The OpenSCAD code in a model's reply: a FILE block, else the longest code fence."""
    m = _BLOCK.search(text)
    if m:
        return m.group(1).strip() + "\n"
    fences = [f for f in _FENCE.findall(text) if f.strip()]
    if fences:
        return max(fences, key=len).strip() + "\n"
    if re.search(r"\b(cube|cylinder|sphere|difference|union|module|linear_extrude)\s*\(", text):
        return text.strip() + "\n"  # a bare reply that is itself code
    return None


def design_name(question: str, attached: Optional[str] = None) -> str:
    if attached:
        return Path(attached).stem
    words = [w for w in re.findall(r"[a-z0-9]+", question.lower())
             if w not in {"a", "an", "the", "me", "make", "design", "create", "for", "with", "and",
                          "of", "to", "please", "can", "you", "i", "my", "model", "3d", "print"}]
    return "_".join(words[:4]) or "design"
