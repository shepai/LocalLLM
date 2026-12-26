"""Colour themes shared by the web page and the desktop app.

Three built-in choices plus a custom one:
    light, dark      fixed palettes
    custom           you pick a primary colour (the background) and a secondary colour
                     (accents: buttons, your messages, links). Text on each switches to black or
                     white automatically, whichever is easier to read.
The web page has a JavaScript copy of palette() in web/index.html; keep the two in step.
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

THEMES = ("system", "light", "dark", "custom")   # "system" follows the OS (web page only)
DEFAULT_PRIMARY = "#1e2a38"
DEFAULT_SECONDARY = "#e8553e"

LIGHT = {
    "bg": "#f6f5f2", "panel": "#ffffff", "text": "#1d1d1b", "muted": "#6b6a66", "line": "#e3e1db",
    "accent": "#2f6f5e", "accent_text": "#ffffff", "user": "#e8f0ed", "user_text": "#1d1d1b",
    "code": "#f0efea", "err": "#a33a2c", "link": "#2f6f5e", "sidebar": "#efede8",
}
DARK = {
    "bg": "#161716", "panel": "#1f201f", "text": "#e9e8e4", "muted": "#9a9993", "line": "#333431",
    "accent": "#5fb39b", "accent_text": "#0f1a16", "user": "#23302c", "user_text": "#e9e8e4",
    "code": "#2a2b29", "err": "#e07a6b", "link": "#5fb39b", "sidebar": "#111211",
}

_HEX = re.compile(r"^#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")


def parse_hex(colour: str) -> Tuple[int, int, int]:
    m = _HEX.match(colour.strip())
    if not m:
        raise ValueError(f"not a hex colour: {colour!r} (use e.g. #1e2a38)")
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def to_hex(rgb: Tuple[float, float, float]) -> str:
    return "#" + "".join(f"{max(0, min(255, round(c))):02x}" for c in rgb)


def luminance(colour: str) -> float:
    """WCAG relative luminance, 0 (black) to 1 (white)."""
    def channel(c: int) -> float:
        s = c / 255
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
    r, g, b = parse_hex(colour)
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def text_on(colour: str) -> str:
    """Black or white, whichever reads better on `colour`."""
    return "#000000" if contrast(colour, "#000000") >= contrast(colour, "#ffffff") else "#ffffff"


def mix(a: str, b: str, t: float) -> str:
    """Blend from a (t=0) to b (t=1)."""
    ra, rb = parse_hex(a), parse_hex(b)
    return to_hex(tuple(x + (y - x) * t for x, y in zip(ra, rb)))  # type: ignore[arg-type]


def is_dark(colour: str) -> bool:
    return text_on(colour) == "#ffffff"


def palette(theme: str = "light", primary: str = DEFAULT_PRIMARY,
            secondary: str = DEFAULT_SECONDARY) -> Dict[str, str]:
    """All the colours a UI needs for one theme."""
    if theme == "dark":
        return dict(DARK)
    if theme != "custom":
        return dict(LIGHT)
    bg = to_hex(parse_hex(primary))
    accent = to_hex(parse_hex(secondary))
    text = text_on(bg)
    dark = text == "#ffffff"
    panel = mix(bg, "#ffffff" if dark else "#000000", 0.06)
    sidebar = mix(bg, "#000000" if dark else "#ffffff", 0.18 if dark else 0.35)
    # links need to read on the background; fall back to the text colour if the accent doesn't
    link = accent if contrast(accent, bg) >= 3 else text
    return {
        "bg": bg, "panel": panel, "text": text,
        "muted": mix(text, bg, 0.42), "line": mix(text, bg, 0.82),
        "accent": accent, "accent_text": text_on(accent),
        "user": accent, "user_text": text_on(accent),
        "code": mix(bg, text, 0.08), "err": "#ff8a7a" if dark else "#a33a2c",
        "link": link, "sidebar": sidebar,
    }
