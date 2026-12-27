"""shep_mesh: shapes for SHEP's Python design scripts.

Millimetres, Z up, parts sit on the build plate (z >= 0). Solids are manifold3d `Manifold`
objects, so booleans are exact and fast:

    a + b   union          a - b   subtract          a ^ b   intersect
    s.translate((x, y, z))   s.rotate((rx, ry, rz))  (degrees)   s.scale((sx, sy, sz))   s.mirror((nx, ny, nz))

Run a script yourself with:  pip install manifold3d numpy  then  python design.py
Files it saves go in ./out/.
"""
from __future__ import annotations

import math
import os
import struct
from functools import reduce
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from manifold3d import CrossSection, Manifold
    from manifold3d import Mesh as _Mesh
except ImportError:  # pragma: no cover - only the numpy helpers work without it
    Manifold = CrossSection = _Mesh = None  # type: ignore

FN = 96          # segments in a full circle
OUT = "out"      # where save() writes


def _need() -> None:
    if Manifold is None:
        raise ImportError("this needs manifold3d:  pip install manifold3d")


def _r(r: Optional[float], d: Optional[float], what: str = "r") -> float:
    if r is None and d is None:
        raise ValueError(f"give {what}= or d=")
    return float(r if r is not None else d / 2.0)  # type: ignore[operator]


def _extrude(cs, h: float, twist: float = 0.0, scale_top: float = 1.0):
    """CrossSection -> solid (the method moved between manifold3d versions)."""
    if hasattr(cs, "extrude"):
        return cs.extrude(float(h), 0, float(twist), (float(scale_top), float(scale_top)))
    return Manifold.extrude(cs, float(h), 0, float(twist), (float(scale_top), float(scale_top)))


def _revolve(cs, fn: int, degrees: float = 360.0):
    if hasattr(cs, "revolve"):
        return cs.revolve(int(fn), float(degrees))
    return Manifold.revolve(cs, int(fn), float(degrees))


def _ccw(points: Sequence[Sequence[float]]) -> List[Tuple[float, float]]:
    pts = [(float(p[0]), float(p[1])) for p in points]
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
    return pts if area >= 0 else pts[::-1]


# --- solids ---------------------------------------------------------------------------
def box(x: float, y: float, z: float, center: bool = False):
    """Box x by y by z. Corner at the origin, or centred with center=True."""
    _need()
    return Manifold.cube((float(x), float(y), float(z)), center)


def cube(size, center: bool = False):
    """cube(10) or cube([x, y, z]), like OpenSCAD."""
    s = size if isinstance(size, (list, tuple)) else (size, size, size)
    return box(s[0], s[1], s[2], center=center)


def cylinder(h: float, r: Optional[float] = None, d: Optional[float] = None, r2: Optional[float] = None,
             d2: Optional[float] = None, center: bool = False, fn: int = FN):
    """Cylinder (or cone with r2/d2) of height h standing on z=0 (centred with center=True)."""
    _need()
    r1 = _r(r, d)
    top = r1 if (r2 is None and d2 is None) else _r(r2, d2, "r2")
    return Manifold.cylinder(float(h), r1, top, int(fn), center)


def cone(h: float, r1: float, r2: float = 0.0, fn: int = FN):
    return cylinder(h, r=r1, r2=r2, fn=fn)


def sphere(r: Optional[float] = None, d: Optional[float] = None, fn: int = FN):
    """Sphere centred on the origin."""
    _need()
    return Manifold.sphere(_r(r, d), int(fn))


def torus(R: float, r: float, fn: int = FN):
    """Ring: R from the centre to the middle of the tube, r the tube's radius. Centred on the origin."""
    _need()
    return _revolve(CrossSection.circle(float(r), int(fn)).translate((float(R), 0.0)), fn)


def tube(h: float, od: float, id: float, center: bool = False, fn: int = FN):
    """Hollow cylinder: outer diameter od, inner diameter id."""
    outer = cylinder(h, d=od, center=center, fn=fn)
    inner = cylinder(h + 0.2, d=id, center=center, fn=fn)
    return outer - (inner if center else inner.translate((0, 0, -0.1)))


def rounded_box(x: float, y: float, z: float, r: float, fn: int = FN):
    """Box with its vertical edges rounded to radius r."""
    r = min(float(r), x / 2 - 0.01, y / 2 - 0.01)
    return hull(*[cylinder(z, r=r, fn=fn).translate((px, py, 0)) for px in (r, x - r) for py in (r, y - r)])


def polygon_extrude(points: Sequence[Sequence[float]], h: float, twist: float = 0.0, scale_top: float = 1.0):
    """Extrude a 2D outline [(x, y), ...] up by h (optionally twisting, in degrees, or scaling the top)."""
    _need()
    return _extrude(CrossSection([_ccw(points)]), h, twist, scale_top)


def revolve(profile: Sequence[Sequence[float]], degrees: float = 360.0, fn: int = FN):
    """Spin a 2D profile [(radius, z), ...] (radius >= 0) around the Z axis."""
    _need()
    return _revolve(CrossSection([_ccw(profile)]), fn, degrees)


def hull(*shapes):
    """Convex hull around shapes (like shrink-wrapping them)."""
    _need()
    return Manifold.batch_hull(list(_flat(shapes)))


def hull_points(points: Sequence[Sequence[float]]):
    _need()
    return Manifold.hull_points(np.asarray(points, dtype=np.float64).reshape(-1, 3))


def union(*shapes):
    items = list(_flat(shapes))
    if not items:
        raise ValueError("union() of nothing")
    return reduce(lambda a, b: a + b, items)


def difference(base, *cutters):
    cut = list(_flat(cutters))
    return base - union(*cut) if cut else base


def intersection(*shapes):
    return reduce(lambda a, b: a ^ b, list(_flat(shapes)))


def _flat(items: Iterable) -> Iterable:
    for s in items:
        if isinstance(s, (list, tuple)):
            yield from _flat(s)
        else:
            yield s


# --- bodies from outlines and cross-sections ----------------------------------------------------
def _span(*outlines) -> float:
    pts = [abs(float(c)) for o in outlines if o for p in o for c in p]
    return 4 * max(pts or [10.0]) + 10


def silhouette(side, top, front=None):
    """Body from outlines: side = [(x, z), ...] (length along X, height up Z), top = [(x, y), ...]
    (seen from above), optional front = [(y, z), ...] (seen from the front). Keeps what's inside all
    of them. Great for vehicles, animals, furniture and tools: anything with a clear outline."""
    _need()
    big = _span(side, top, front)
    s = _extrude(CrossSection([_ccw(side)]), big).rotate((90.0, 0.0, 0.0)).translate((0.0, big / 2, 0.0))
    t_ = _extrude(CrossSection([_ccw(top)]), big).translate((0.0, 0.0, -big / 2))
    body = s ^ t_
    if front is not None and len(front) > 2:
        f = _extrude(CrossSection([_ccw(front)]), big).rotate((90.0, 0.0, 90.0)).translate((-big / 2, 0.0, 0.0))
        body = body ^ f
    return body


def _resample(outline, n: int) -> np.ndarray:
    """An outline as n points evenly spaced along its edge, counter-clockwise, starting nearest the bottom."""
    pts = np.asarray(_ccw(outline), dtype=np.float64)
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    start = int(np.argmin(pts[:, 1] * 1e6 + pts[:, 0]))       # lowest point, then leftmost
    target = (dist[start] + np.linspace(0, dist[-1], n, endpoint=False)) % dist[-1]
    out = np.empty((n, 2))
    for k in (0, 1):
        out[:, k] = np.interp(target, dist, closed[:, k])
    return out


def loft_mesh(sections, n: int = 64):
    """Vertices and faces of a skin through cross-sections [(x, [(y, z), ...]), ...] along X."""
    secs = sorted(((float(x), outline) for x, outline in sections), key=lambda s: s[0])
    if len(secs) < 2:
        raise ValueError("loft needs at least two cross-sections")
    rings = [np.column_stack([np.full(n, x), _resample(o, n)]) for x, o in secs]
    verts = np.vstack(rings + [np.array([[secs[0][0], *rings[0][:, 1:].mean(0)]]),
                               np.array([[secs[-1][0], *rings[-1][:, 1:].mean(0)]])])
    tri_list: List[Tuple[int, int, int]] = []
    for r in range(len(rings) - 1):
        a, b = r * n, (r + 1) * n
        for i in range(n):
            j = (i + 1) % n
            tri_list += [(a + i, b + j, b + i), (a + i, a + j, b + j)]
    c0, c1 = len(verts) - 2, len(verts) - 1
    last = (len(rings) - 1) * n
    for i in range(n):
        j = (i + 1) % n
        tri_list += [(c0, j, i), (c1, last + i, last + j)]
    faces = np.array(tri_list, dtype=np.int64)
    tris = verts[faces]
    vol = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()
    if vol < 0:
        faces = faces[:, ::-1]
    return verts, faces


def loft(sections, n: int = 64):
    """Smooth body through cross-sections along X: sections = [(x, [(y, z), ...]), ...], each the
    outline seen from the front at that x (any shape; they're matched up point by point)."""
    _need()
    verts, faces = loft_mesh(sections, n)
    return Manifold(_Mesh(vert_properties=np.ascontiguousarray(verts, dtype=np.float32),
                          tri_verts=np.ascontiguousarray(faces, dtype=np.uint32)))


def wheel_set(wheelbase: float, track: float, d: float, w: float, x0: float = 0.0, z: Optional[float] = None,
              fn: int = FN):
    """Four wheels for a vehicle running along X: axles at x0 and x0 + wheelbase, wheel centres
    track apart side to side, at height z (default: touching z = 0). Axles run along Y."""
    zc = d / 2 if z is None else z
    wheel = cylinder(w, d=d, center=True, fn=fn).rotate((90.0, 0.0, 0.0))
    return union(*[wheel.translate((x, y, zc)) for x in (x0, x0 + wheelbase) for y in (-track / 2, track / 2)])


# --- placing and patterns ---------------------------------------------------------------
def move(shape, x: float = 0, y: float = 0, z: float = 0):
    return shape.translate((float(x), float(y), float(z)))


def turn(shape, x: float = 0, y: float = 0, z: float = 0):
    """Rotate by x, then y, then z degrees about the origin."""
    return shape.rotate((float(x), float(y), float(z)))


def linear_array(shape, n: int, step: Sequence[float]):
    """n copies, each moved by step [dx, dy, dz] from the last."""
    return union(*[shape.translate(tuple(float(s) * i for s in step)) for i in range(int(n))])


def circular_array(shape, n: int, degrees: float = 360.0):
    """n copies spun around the Z axis."""
    span = float(degrees) / (n if abs(degrees - 360) < 1e-9 else max(1, n - 1))
    return union(*[shape.rotate((0, 0, span * i)) for i in range(int(n))])


def bounds(shape) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """((min x, y, z), (max x, y, z))."""
    b = shape.bounding_box()
    if hasattr(b, "min"):
        return tuple(b.min), tuple(b.max)  # type: ignore[return-value]
    b = tuple(b)
    return (b[0], b[1], b[2]), (b[3], b[4], b[5])


def size(shape) -> Tuple[float, float, float]:
    lo, hi = bounds(shape)
    return (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])


def volume(shape) -> float:
    for name in ("volume", "get_volume"):
        f = getattr(shape, name, None)
        if f:
            return float(f())
    raise AttributeError("no volume()")


def on_plate(shape):
    """Move the shape so its lowest point sits on z=0."""
    lo, _ = bounds(shape)
    return shape.translate((0.0, 0.0, -lo[2]))


def center_xy(shape):
    lo, hi = bounds(shape)
    return shape.translate((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0.0))


def keep_above(shape, z: float):
    """Cut the shape at height z and keep the part above."""
    return shape.trim_by_plane((0.0, 0.0, 1.0), float(z))


def keep_below(shape, z: float):
    return shape.trim_by_plane((0.0, 0.0, -1.0), -float(z))


def info(shape, label: str = "part") -> None:
    s = size(shape)
    print(f"{label}: {s[0]:.1f} x {s[1]:.1f} x {s[2]:.1f} mm, {volume(shape) / 1000:.2f} cm3")


# --- STL files ----------------------------------------------------------------------------
def load_triangles(name: str) -> np.ndarray:
    """Triangles of an attached STL as an (N, 3, 3) numpy array (mm)."""
    data = open(_inside(name), "rb").read()
    head = data[:512].lstrip()
    if head.startswith(b"solid") and b"facet" in data[:4096]:
        import re
        nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
        v = np.array(nums, dtype=np.float64)
        return v[: len(v) // 3 * 3].reshape(-1, 3, 3)
    (n,) = struct.unpack_from("<I", data, 80)
    n = min(n, (len(data) - 84) // 50)
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                        count=n, offset=84)
    return rec["v"].astype(np.float64)


def triangles_to_mesh(tris: np.ndarray, tol: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    """(N, 3, 3) triangles -> (vertices, faces), merging shared corners."""
    pts = tris.reshape(-1, 3)
    keys = np.round(pts / tol).astype(np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    verts = np.zeros((len(uniq), 3))
    np.add.at(verts, inverse.ravel(), pts)
    verts /= np.bincount(inverse.ravel())[:, None]
    faces = inverse.reshape(-1, 3)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return verts, faces[keep]


def load_stl(name: str):
    """An attached STL as a solid you can cut, combine and move. It must be watertight."""
    _need()
    verts, faces = triangles_to_mesh(load_triangles(name))
    mesh = _Mesh(vert_properties=np.ascontiguousarray(verts, dtype=np.float32),
                 tri_verts=np.ascontiguousarray(faces, dtype=np.uint32))
    if hasattr(mesh, "merge"):
        mesh.merge()
    solid = Manifold(mesh)
    status = getattr(solid, "status", lambda: None)()
    if (status is not None and "NoError" not in str(status)) or solid.is_empty():
        raise ValueError(f"{name} isn't a closed (watertight) solid ({status}). Use load_triangles() "
                         "to edit its triangles directly, or repair it first.")
    return solid


def save_mesh(vertices, faces, name: str = "design") -> str:
    """Save raw triangles (vertices (N, 3), faces (M, 3) indices) as out/<name>.stl."""
    v = np.asarray(vertices, dtype=np.float64)[:, :3]
    f = np.asarray(faces, dtype=np.int64)
    if not len(f):
        raise ValueError("nothing to save: the mesh has no triangles")
    return _write(v[f], name)


def save_triangles(tris, name: str = "design") -> str:
    return _write(np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3), name)


def save(shape, name: str = "design") -> str:
    """Save a solid (or a list of them, joined) as out/<name>.stl. Call this at the end."""
    if isinstance(shape, (list, tuple)):
        shape = union(*shape)
    if shape.is_empty():
        raise ValueError("the shape is empty: check the booleans (did a cut remove everything?)")
    mesh = shape.to_mesh()
    v = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    f = np.asarray(mesh.tri_verts, dtype=np.int64)
    return _write(v[f], name)


def _write(tris: np.ndarray, name: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name))[:60] or "design"
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, safe + ".stl")
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, length, out=np.zeros_like(n), where=length > 0)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tris
    with open(path, "wb") as f:
        f.write(b"SHEP mesh".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())
    print(f"saved {path}: {len(tris):,} triangles")
    return path


def _inside(name: str) -> str:
    """Only files in this folder (the attachments) can be read."""
    base = os.path.realpath(os.getcwd())
    path = os.path.realpath(os.path.join(base, name))
    if not path.startswith(base + os.sep):
        raise ValueError(f"can only open attached files in this folder, not {name!r}")
    return path


__all__ = ["box", "cube", "cylinder", "cone", "sphere", "torus", "tube", "rounded_box", "polygon_extrude",
           "revolve", "hull", "hull_points", "union", "difference", "intersection", "move", "turn",
           "linear_array", "circular_array", "bounds", "size", "volume", "on_plate", "center_xy",
           "keep_above", "keep_below", "info", "load_triangles", "triangles_to_mesh", "load_stl",
           "save_mesh", "save_triangles", "save", "silhouette", "loft", "loft_mesh", "wheel_set", "math", "np", "FN"]
