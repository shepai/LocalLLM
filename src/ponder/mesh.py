"""Python mesh tool for 3D design mode: SHEP writes a Python script that builds (or edits) an
STL with the shep_mesh helpers, runs it in a separate process, and renders the result itself.

    pm = PythonMesh()
    if pm.available:
        r = pm.render(script, inputs={"bracket.stl": data})   # -> cad.RenderResult
        r.stl, r.images["iso"], r.measurements()

Scripts are checked before they run: only math, numpy, manifold3d, shep_mesh and a few standard
modules may be imported, and no file, network or process access. That keeps a model's mistakes
contained. It is not a full sandbox, so the tool is only on in modes that list "python".
"""
from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HELPER = Path(__file__).parent / "cad_shapes" / "shep_mesh.py"
SCRIPT = "design.py"

ALLOWED_IMPORTS = {"math", "cmath", "random", "itertools", "functools", "statistics", "collections",
                   "dataclasses", "typing", "fractions", "decimal", "numpy", "manifold3d", "shep_mesh"}
BLOCKED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                 "setattr", "delattr", "input", "breakpoint", "memoryview", "help", "exit", "quit", "__builtins__"}
BLOCKED_ATTRS = {"fromfile", "tofile", "savetxt", "loadtxt", "genfromtxt", "memmap", "savez", "savez_compressed",
                 "DataSource", "ctypeslib", "f2py", "distutils", "load_library", "system", "popen"}
NUMPY_IO = {"load", "save", "lib"}
SECRET_ENV = re.compile(r"TOKEN|KEY|SECRET|PASSWORD|PASSWD|AUTH|COOKIE|CREDENTIAL", re.I)

LAUNCH = r"""
import os, runpy, sys
work = sys.argv[1]
sys.path.insert(0, work)
os.chdir(work)
try:
    import resource
    limit = int(sys.argv[2]) << 20
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
except Exception:
    pass
sys.argv = ["design.py"]
runpy.run_path("design.py", run_name="__main__")
"""


# --- checking scripts --------------------------------------------------------------------
def check_script(code: str) -> List[str]:
    """Problems that stop a script from running (empty list = fine)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError on line {e.lineno}: {e.msg}"]
    problems: List[str] = []
    numpy_names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    problems.append(f"line {node.lineno}: relative imports aren't allowed")
                    continue
                mods = [node.module or ""]
                if (node.module or "").split(".")[0] == "numpy":
                    bad = [a.name for a in node.names if a.name in NUMPY_IO | BLOCKED_ATTRS]
                    if bad:
                        problems.append(f"line {node.lineno}: numpy's file functions aren't allowed ({', '.join(bad)})")
            else:
                mods = [a.name for a in node.names]
                for a in node.names:
                    if a.name.split(".")[0] == "numpy":
                        numpy_names.add(a.asname or a.name.split(".")[0])
            for m in mods:
                if m.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"line {node.lineno}: import {m!r} isn't allowed. Use only: "
                                    + ", ".join(sorted(ALLOWED_IMPORTS)))
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            problems.append(f"line {node.lineno}: {node.id}() isn't allowed (use load_stl / load_triangles and save)")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                problems.append(f"line {node.lineno}: names starting with _ aren't allowed ({node.attr})")
            elif node.attr in BLOCKED_ATTRS:
                problems.append(f"line {node.lineno}: .{node.attr} isn't allowed")
    for node in ast.walk(tree):     # np.load / np.save (after we know numpy's aliases)
        if (isinstance(node, ast.Attribute) and node.attr in NUMPY_IO and isinstance(node.value, ast.Name)
                and node.value.id in (numpy_names | {"np", "numpy"})):
            problems.append(f"line {node.lineno}: numpy.{node.attr} isn't allowed (use load_stl / save)")
    seen = set()
    return [p for p in problems if not (p in seen or seen.add(p))]   # type: ignore[func-returns-value]


def extract_python(text: str) -> Optional[str]:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text or "", re.S)
    blocks = [b for b in blocks if "shep_mesh" in b or "save" in b] or blocks
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    t = (text or "").strip()
    return t + "\n" if t.startswith(("from shep_mesh", "import")) and "save" in t else None


# --- STL maths (numpy) -----------------------------------------------------------------------
def stl_triangles(data: bytes):
    """(N, 3, 3) float array from ASCII or binary STL bytes."""
    import numpy as np
    head = data[:512].lstrip()
    if head.startswith(b"solid") and b"facet" in data[:4096]:
        nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
        v = np.array(nums, dtype=np.float64)
        return v[: len(v) // 3 * 3].reshape(-1, 3, 3)
    if len(data) < 84:
        return np.zeros((0, 3, 3))
    (n,) = struct.unpack_from("<I", data, 80)
    n = min(n, (len(data) - 84) // 50)
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                        count=n, offset=84)
    return rec["v"].astype(np.float64)


def mesh_stats(tris) -> Tuple[Tuple[float, float, float], float, int, Tuple[float, float, float]]:
    """(size, volume, triangles, min corner) of a triangle array."""
    import numpy as np
    if not len(tris):
        return (0.0, 0.0, 0.0), 0.0, 0, (0.0, 0.0, 0.0)
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    vol = abs(float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()) / 6.0)
    return tuple(map(float, hi - lo)), vol, len(tris), tuple(map(float, lo))  # type: ignore[return-value]


def describe_stl(name: str, data: bytes) -> str:
    """One line about an attached STL, for the prompt."""
    try:
        size, vol, n, lo = mesh_stats(stl_triangles(data))
    except Exception:
        return f"{name}: an STL file ({len(data):,} bytes)"
    return (f"{name}: STL mesh, {n:,} triangles, {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm "
            f"(min corner {lo[0]:.1f}, {lo[1]:.1f}, {lo[2]:.1f}), volume about {vol / 1000:.2f} cm3")


# --- rendering (numpy point splatting, no OpenSCAD or GPU needed) -----------------------------
VIEWS = {   # camera looks along `forward`; `up` is up in the picture
    "iso": ((-1.0, 1.0, -0.8), (0.0, 0.0, 1.0)),
    "front": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
}


def _png(rgb) -> bytes:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def render_views(tris, size: int = 512, views: Sequence[str] = ("iso", "front", "right", "top"),
                 chunk_pixels: int = 3_000_000, colour: Optional[Tuple[int, int, int]] = None) -> Dict[str, bytes]:
    """PNG renders of a mesh from several directions: rasterised with a depth buffer, shaded, with
    dark outlines where the depth jumps (silhouettes and steps). numpy only."""
    import numpy as np
    out: Dict[str, bytes] = {}
    if not len(tris):
        return out
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    nn = normal / np.maximum(length, 1e-12)[:, None]
    pts_all = tris.reshape(-1, 3)
    centre = (pts_all.min(0) + pts_all.max(0)) / 2
    for view in views:
        fwd, up = (np.array(v, dtype=np.float64) for v in VIEWS[view])
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        upv = np.cross(right, fwd)
        rel = tris - centre
        sx = rel @ right
        sy = rel @ upv
        span = max(float(sx.max() - sx.min()), float(sy.max() - sy.min()), 1e-6)
        scale = size * 0.86 / span
        X = sx * scale + size / 2                 # (N, 3) screen x per corner
        Y = size / 2 - sy * scale                 # (N, 3) screen y per corner
        Z = rel @ fwd                             # (N, 3) depth (smaller = nearer)
        x0 = np.clip(np.floor(X.min(1)).astype(np.int64), 0, size - 1)
        x1 = np.clip(np.ceil(X.max(1)).astype(np.int64), 0, size - 1)
        y0 = np.clip(np.floor(Y.min(1)).astype(np.int64), 0, size - 1)
        y1 = np.clip(np.ceil(Y.max(1)).astype(np.int64), 0, size - 1)
        w, h = x1 - x0 + 1, y1 - y0 + 1
        area2 = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
        use = np.nonzero(np.abs(area2) > 1e-12)[0]
        zbuf = np.full(size * size, np.inf)
        owner = np.full(size * size, -1, dtype=np.int64)
        counts = (w * h)[use]
        bounds_ = np.searchsorted(np.cumsum(counts), np.arange(chunk_pixels, int(counts.sum()) + chunk_pixels,
                                                                chunk_pixels))
        start = 0
        for stop in list(bounds_) + [len(use)]:
            stop = min(int(stop) + 1, len(use))
            if stop <= start:
                continue
            ti = use[start:stop]
            start = stop
            cnt = w[ti] * h[ti]
            tri = np.repeat(ti, cnt)
            first = np.repeat(np.cumsum(cnt) - cnt, cnt)
            k = np.arange(len(tri)) - first
            px = x0[tri] + k % w[tri]
            py = y0[tri] + k // w[tri]
            cx, cy = px + 0.5, py + 0.5
            Xa, Xb, Xc = X[tri, 0], X[tri, 1], X[tri, 2]
            Ya, Yb, Yc = Y[tri, 0], Y[tri, 1], Y[tri, 2]
            d = area2[tri]
            l1 = ((cx - Xa) * (Yc - Ya) - (Xc - Xa) * (cy - Ya)) / d
            l2 = ((Xb - Xa) * (cy - Ya) - (cx - Xa) * (Yb - Ya)) / d
            l0 = 1 - l1 - l2
            eps = -1e-6
            inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
            if not inside.any():
                continue
            tri, px, py = tri[inside], px[inside], py[inside]
            depth = l0[inside] * Z[tri, 0] + l1[inside] * Z[tri, 1] + l2[inside] * Z[tri, 2]
            pix = py * size + px
            order = np.lexsort((depth, pix))
            ps = pix[order]
            keep = np.ones(len(ps), dtype=bool)
            keep[1:] = ps[1:] != ps[:-1]
            win = order[keep]
            better = depth[win] < zbuf[pix[win]]
            win = win[better]
            zbuf[pix[win]] = depth[win]
            owner[pix[win]] = tri[win]
        filled = owner >= 0
        light = -fwd * 0.75 + upv * 0.45 + right * 0.3
        light /= np.linalg.norm(light)
        shade = np.zeros(size * size)
        shade[filled] = 0.28 + 0.72 * np.abs(nn[owner[filled]] @ light)
        img_f = filled.reshape(size, size)
        img_s = shade.reshape(size, size)
        img_z = np.where(img_f, zbuf.reshape(size, size), float(Z.max()) + span)
        jump = np.zeros_like(img_f)
        for axis in (0, 1):
            jump |= np.abs(img_z - np.roll(img_z, 1, axis)) > span * 0.02
        jump &= img_f | np.roll(img_f, 1, 0) | np.roll(img_f, 1, 1)
        base = np.array(colour, dtype=float) / 255 if colour else np.array([0.36, 0.56, 0.80])
        rgb = np.full((size, size, 3), 246.0)
        rgb[img_f] = img_s[img_f, None] * base * 255
        rgb[jump] = (40, 44, 52)
        out[view] = _png(np.clip(rgb, 0, 255).astype(np.uint8))
    return out


# --- running scripts --------------------------------------------------------------------------
@dataclass
class RunResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    stdout: str = ""
    stls: Dict[str, bytes] = field(default_factory=dict)
    elapsed: float = 0.0


def _clean_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _tail(text: str, work: str, lines: int = 14) -> List[str]:
    text = text.replace(work + os.sep, "").replace(work, ".")
    rows = [r for r in text.strip().splitlines() if r.strip()]
    return rows[-lines:]


class PythonMesh:
    """Runs SHEP's mesh scripts with the interpreter SHEP itself runs on."""

    def __init__(self, python: Optional[str] = None, timeout: float = 120.0, image_size: int = 512,
                 memory_mb: int = 6144):
        self.python = python or sys.executable
        self.timeout, self.image_size, self.memory_mb = timeout, image_size, memory_mb
        self._available: Optional[bool] = None

    @property
    def available(self) -> bool:
        """True when scripts can run: numpy at least. manifold3d adds solids and booleans."""
        if self._available is None:
            self._available = importlib.util.find_spec("numpy") is not None
        return self._available

    @property
    def has_manifold(self) -> bool:
        return importlib.util.find_spec("manifold3d") is not None

    @property
    def can_render(self) -> bool:
        return importlib.util.find_spec("numpy") is not None

    def run(self, code: str, inputs: Optional[Dict[str, bytes]] = None) -> RunResult:
        problems = check_script(code)
        if problems:
            return RunResult(False, ["The script wasn't run:"] + problems)
        start = time.monotonic()
        work = tempfile.mkdtemp(prefix="shep_mesh_")
        try:
            shutil.copyfile(HELPER, os.path.join(work, "shep_mesh.py"))
            for name, data in (inputs or {}).items():
                base = os.path.basename(name.replace("\\", "/")) or "input.stl"
                with open(os.path.join(work, base), "wb") as f:
                    f.write(data)
            with open(os.path.join(work, SCRIPT), "w", encoding="utf-8") as f:
                f.write(code)
            try:
                proc = subprocess.run([self.python, "-I", "-c", LAUNCH, work, str(self.memory_mb)], cwd=work,
                                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                                      timeout=self.timeout, env=_clean_env())
            except subprocess.TimeoutExpired:
                return RunResult(False, [f"The script took longer than {self.timeout:.0f} s and was stopped. "
                                         "Use fewer segments (fn) or fewer boolean operations."],
                                 elapsed=time.monotonic() - start)
            stls = {}
            out_dir = Path(work) / "out"
            if out_dir.is_dir():
                for p in sorted(out_dir.glob("*.stl")):
                    stls[p.stem] = p.read_bytes()
            stdout = proc.stdout[-4000:]
            if proc.returncode != 0:
                return RunResult(False, _tail(proc.stderr, work) or [f"exit code {proc.returncode}"], stdout,
                                 stls, time.monotonic() - start)
            if not stls:
                return RunResult(False, ["The script ran but saved nothing. End it with save(part)."], stdout,
                                 elapsed=time.monotonic() - start)
            return RunResult(True, [], stdout, stls, time.monotonic() - start)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def render(self, code: str, inputs: Optional[Dict[str, bytes]] = None) -> Any:
        """Run the script and render what it saved. Returns a cad.RenderResult."""
        from .cad import RenderResult
        run = self.run(code, inputs)
        if not run.ok:
            return RenderResult(False, run.errors, log=run.stdout)
        name = "design" if "design" in run.stls else next(iter(run.stls))
        stl = run.stls[name]
        tris = stl_triangles(stl)
        size, vol, n, _lo = mesh_stats(tris)
        if n == 0:
            return RenderResult(False, ["The saved STL has no triangles."], log=run.stdout)
        images = render_views(tris, self.image_size) if self.can_render else {}
        warnings = [f"also saved {k}.stl" for k in run.stls if k != name]
        res = RenderResult(True, [], warnings, stl, images, size, vol, n, run.stdout)
        res.parts = {k: v for k, v in run.stls.items() if k != name}  # type: ignore[attr-defined]
        return res


def helper_docs() -> str:
    """The shep_mesh functions with their one-line descriptions, for the prompt."""
    tree = ast.parse(HELPER.read_text(encoding="utf-8"))
    lines = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            a = node.args
            plain = [x.arg for x in a.args]
            defaults = [None] * (len(plain) - len(a.defaults)) + [ast.unparse(d) for d in a.defaults]
            parts = [n if d is None else f"{n}={d}" for n, d in zip(plain, defaults)]
            if a.vararg:
                parts.append("*" + a.vararg.arg)
            args = ", ".join(parts).replace("=FN", "=96")
            doc = (ast.get_docstring(node) or "").splitlines()
            lines.append(f"{node.name}({args})" + (f"  # {doc[0]}" if doc else ""))
    return "\n".join(lines)


__all__ = ["PythonMesh", "RunResult", "check_script", "extract_python", "stl_triangles", "mesh_stats",
           "describe_stl", "render_views", "helper_docs"]
