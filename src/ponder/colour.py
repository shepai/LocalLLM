"""Model colours: "make it green".

An STL is only a shape, so a colour is kept two ways:
- in the binary STL header ("COLOR=" then R, G, B, A bytes, the Materialise convention), which SHEP's
  3D viewer and renders show;
- in a .3mf copy with a base material colour, which slicers such as PrusaSlicer, Bambu Studio and
  Cura can read.
The printed colour still comes from the filament you load.
"""
from __future__ import annotations

import io
import re
import struct
import zipfile
from typing import Optional, Tuple

RGB = Tuple[int, int, int]

COLOURS = {
    "red": (200, 40, 40), "dark red": (120, 20, 20), "orange": (240, 130, 30), "yellow": (240, 200, 40),
    "lime": (140, 210, 40), "green": (40, 150, 60), "dark green": (20, 90, 40), "light green": (120, 200, 120),
    "olive": (110, 120, 40), "teal": (30, 140, 140), "cyan": (40, 190, 210), "blue": (40, 90, 200),
    "light blue": (110, 170, 230), "dark blue": (20, 40, 120), "navy": (20, 30, 90), "purple": (120, 60, 170),
    "violet": (150, 90, 200), "pink": (240, 130, 170), "magenta": (200, 40, 150), "brown": (120, 80, 40),
    "tan": (200, 170, 120), "beige": (225, 210, 180), "white": (240, 240, 240), "grey": (130, 130, 130),
    "gray": (130, 130, 130), "light grey": (190, 190, 190), "dark grey": (70, 70, 70), "black": (35, 35, 35),
    "silver": (190, 195, 200), "gold": (210, 170, 50),
}
_NAMES = sorted(COLOURS, key=len, reverse=True)


def colour_in(text: str) -> Optional[Tuple[str, RGB]]:
    """A colour asked for in the text: a name ("dark green") or a hex code ("#2e8b57")."""
    low = text.lower()
    m = re.search(r"#([0-9a-f]{6})\b", low)
    if m:
        h = m.group(1)
        return "#" + h, (int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16))
    for name in _NAMES:
        if re.search(rf"\b{re.escape(name)}\b", low):
            return name, COLOURS[name]
    return None


_RECOLOUR = re.compile(r"\b(make|paint|colou?r|turn|change|recolou?r|set|in|want)\b", re.I)
_OTHER_EDIT = re.compile(r"\b(bigger|smaller|scale|resize|taller|shorter|wider|thinner|thicker|longer|hole|cut|drill|"
                         r"add|remove|mirror|rotate|flip|hollow|split|chop|trim|merge|combine|engrave|emboss|text|"
                         r"fillet|chamfer|mount|stand|\d+\s*(mm|cm|%))\b", re.I)


def colour_only(text: str) -> Optional[Tuple[str, RGB]]:
    """"make it green" (and nothing else to change): the colour, else None."""
    found = colour_in(text)
    if not found or _OTHER_EDIT.search(text) or not _RECOLOUR.search(text):
        return None
    return found


def to_binary(stl: bytes) -> bytes:
    from .mesh import stl_triangles
    tris = stl_triangles(stl)
    out = bytearray(b"\0" * 80 + struct.pack("<I", len(tris)))
    for t in tris:
        out += struct.pack("<12fH", 0, 0, 0, *(float(v) for v in t.ravel()), 0)
    return bytes(out)


def with_colour(stl: bytes, rgb: RGB) -> bytes:
    """The same STL with its colour in the header (binary; ASCII files are converted)."""
    if stl[:5].lower() == b"solid" and b"facet" in stl[:4096]:
        stl = to_binary(stl)
    head = (b"SHEP model COLOR=" + bytes([*rgb, 255])).ljust(80, b" ")
    return head + stl[80:]


def colour_of(stl: bytes) -> Optional[RGB]:
    if stl[:5].lower() == b"solid":
        return None
    i = stl[:80].find(b"COLOR=")
    return (stl[i + 6], stl[i + 7], stl[i + 8]) if 0 <= i <= 70 else None


def to_3mf(stl: bytes, rgb: RGB, name: str = "model") -> bytes:
    """A 3MF with one object in one colour."""
    import numpy as np
    from .mesh import stl_triangles
    tris = stl_triangles(stl).reshape(-1, 3)
    verts, index = np.unique(np.round(tris, 5), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    hexc = "#%02X%02X%02XFF" % rgb
    safe = re.sub(r"[^A-Za-z0-9 _.-]", "", name)[:60] or "model"
    body = io.StringIO()
    body.write('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
               'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n<resources>\n'
               f'<basematerials id="1"><base name="{safe} colour" displaycolor="{hexc}"/></basematerials>\n'
               f'<object id="2" type="model" name="{safe}" pid="1" pindex="0"><mesh><vertices>\n')
    for x, y, z in verts:
        body.write(f'<vertex x="{x:.5g}" y="{y:.5g}" z="{z:.5g}"/>\n')
    body.write("</vertices><triangles>\n")
    for a, b, c in faces:
        body.write(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>\n')
    body.write('</triangles></mesh></object>\n</resources>\n<build><item objectid="2"/></build>\n</model>\n')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.'
                   'openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/'
                   'vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://'
                   'schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", body.getvalue())
    return buf.getvalue()


__all__ = ["COLOURS", "colour_in", "colour_only", "with_colour", "colour_of", "to_3mf", "to_binary"]
