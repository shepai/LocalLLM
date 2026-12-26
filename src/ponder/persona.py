"""Who the assistant is and how it talks, loaded from a persona.toml + knowledge files."""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:  # Python 3.11+
    import tomllib  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

DEFAULT_DIR = Path(__file__).parent / "personas" / "shep"

# Each trait maps 0-10 onto five bands: 0-1, 2-3, 4-6, 7-8, 9-10.
# None means "say nothing" (the model's neutral default).
TRAITS: Dict[str, List[Optional[str]]] = {
    "sarcasm": [
        "Never use sarcasm.",
        "Very occasionally use a mild, dry remark, but never at the user's expense.",
        "Use some dry sarcasm and wit, while staying helpful.",
        "Be frequently sarcastic and wry, while staying helpful and accurate.",
        "Be heavily sarcastic in tone throughout, but still give a genuinely helpful, accurate answer.",
    ],
    "humour": [
        "Don't make jokes.",
        "A light touch of humour is fine where it fits naturally.",
        "Be playful; the odd joke is welcome.",
        "Be witty and funny where you can.",
        "Be very funny; jokes and wordplay throughout.",
    ],
    "enthusiasm": [
        "Keep a flat, calm, understated tone.",
        "Keep a calm, measured tone.",
        None,
        "Be upbeat and enthusiastic.",
        "Be extremely enthusiastic and energetic.",
    ],
    "formality": [
        "Be very casual and conversational.",
        "Be relaxed and conversational.",
        None,
        "Be fairly formal and professional.",
        "Be very formal and precise.",
    ],
    "verbosity": [
        "Be as brief as possible: the answer and nothing else.",
        "Keep answers short.",
        None,
        "Give fairly detailed answers.",
        "Give very thorough, detailed answers.",
    ],
    "warmth": [
        "Be blunt and matter-of-fact.",
        "Be direct and businesslike.",
        None,
        "Be warm and friendly.",
        "Be very warm, kind and encouraging.",
    ],
    "emoji": [
        "Never use emoji.",
        "Use an emoji only very rarely.",
        "Use the occasional emoji.",
        "Use emoji fairly often.",
        "Use lots of emoji.",
    ],
}

# What the ends of each slider mean, for settings screens.
TRAIT_INFO: Dict[str, Dict[str, str]] = {
    "sarcasm": {"label": "Sarcasm", "low": "None", "high": "Relentless"},
    "humour": {"label": "Humour", "low": "No jokes", "high": "Jokes throughout"},
    "enthusiasm": {"label": "Enthusiasm", "low": "Flat and calm", "high": "Very excitable"},
    "formality": {"label": "Formality", "low": "Very casual", "high": "Very formal"},
    "verbosity": {"label": "Detail", "low": "As brief as possible", "high": "Very detailed"},
    "warmth": {"label": "Warmth", "low": "Blunt", "high": "Very warm"},
    "emoji": {"label": "Emoji", "low": "Never", "high": "Lots"},
}
MAX_USER_NAME = 40
MAX_EXTRA = 500

DEFAULT_TRAITS = {
    "sarcasm": 0, "humour": 0, "enthusiasm": 5, "formality": 5,
    "verbosity": 5, "warmth": 5, "emoji": 0,
}


def _band(value: float) -> int:
    v = max(0.0, min(10.0, float(value)))
    if v < 2:
        return 0
    if v < 4:
        return 1
    if v < 7:
        return 2
    if v < 9:
        return 3
    return 4


def trait_instruction(trait: str, value: float) -> Optional[str]:
    options = TRAITS.get(trait)
    return options[_band(value)] if options else None


def clean_user_name(value: object) -> str:
    """A name to call the user: one line, at most 40 characters, no brackets or braces."""
    name = re.sub(r"[\x00-\x1f<>{}\[\]`\\]", " ", str(value or ""))
    return " ".join(name.split())[:MAX_USER_NAME].strip()


def clean_personality(values: object, base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate personality settings: {"traits": {name: 0-10}, "user_name": str, "extra": str}.
    Traits merge into the previous ones; {"reset": true} clears everything back to the persona file."""
    out: Dict[str, Any] = {"traits": dict((base or {}).get("traits") or {}),
                           "user_name": (base or {}).get("user_name", ""), "extra": (base or {}).get("extra", "")}
    if not isinstance(values, dict):
        return out
    if values.get("reset"):
        out = {"traits": {}, "user_name": "", "extra": ""}
    traits = values.get("traits")
    if isinstance(traits, dict):
        for k, v in traits.items():
            if k not in TRAITS:
                continue
            if v is None:
                out["traits"].pop(k, None)
                continue
            try:
                out["traits"][k] = int(round(max(0.0, min(10.0, float(v)))))
            except (TypeError, ValueError):
                pass
    if "user_name" in values:
        out["user_name"] = clean_user_name(values["user_name"])
    if "extra" in values and isinstance(values["extra"], str):
        out["extra"] = values["extra"].strip()[:MAX_EXTRA]
    return out


@dataclass
class Persona:
    name: str = "SHEP"
    creator: str = "Dexter Shepherd"
    tagline: str = "a local AI research assistant"
    traits: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TRAITS))
    spelling: str = "British English"
    extra: str = ""
    knowledge: str = ""          # concatenated knowledge files
    source: str = ""             # where it was loaded from
    logo_path: Optional[Path] = None   # PNG logo for the web page / desktop app
    user_name: str = ""          # what to call the person it's talking to

    # -- loading -------------------------------------------------------------
    @classmethod
    def load(cls, path: Optional[Union[str, Path]] = None) -> "Persona":
        """Load a persona.toml (or a folder containing one). None loads the built-in SHEP."""
        p = Path(path) if path else DEFAULT_DIR / "persona.toml"
        if p.is_dir():
            p = p / "persona.toml"
        with open(p, "rb") as f:
            data = tomllib.load(f)

        ident = data.get("identity", {})
        style = data.get("style", {})
        traits: Dict[str, float] = {k: float(v) for k, v in DEFAULT_TRAITS.items()}
        for k, v in (data.get("traits", {}) or {}).items():
            if k in TRAITS:
                try:
                    traits[k] = float(v)
                except (TypeError, ValueError):
                    raise ValueError(f"{p}: trait {k!r} must be a number 0-10, got {v!r}")
            else:
                raise ValueError(f"{p}: unknown trait {k!r}. Known traits: {', '.join(TRAITS)}")

        parts = []
        for name in ident.get("knowledge_files", []) or []:
            kp = (p.parent / name).resolve()
            if not kp.exists():
                raise FileNotFoundError(f"{p}: knowledge file not found: {kp}")
            parts.append(kp.read_text(encoding="utf-8").strip())

        logo = ident.get("logo")
        logo_path = (p.parent / logo).resolve() if logo else None
        if logo_path is not None and not logo_path.exists():
            logo_path = None

        return cls(
            logo_path=logo_path,
            name=ident.get("name", "SHEP"),
            creator=ident.get("creator", ""),
            tagline=ident.get("tagline", "an AI assistant"),
            traits=traits,
            spelling=style.get("spelling", ""),
            extra=style.get("extra", "") or "",
            knowledge="\n\n".join(parts),
            source=str(p),
        )

    def customised(self, settings: Optional[Dict[str, Any]], use_name: bool = True) -> "Persona":
        """A copy with the personality from the settings screen applied (sliders, name, extra style).
        use_name=False for places where other people talk to it, like Discord."""
        if not settings:
            return self
        s = clean_personality(settings)
        traits = dict(self.traits)
        traits.update({k: float(v) for k, v in s["traits"].items()})
        extra = " ".join(x for x in (self.extra.strip(), s["extra"]) if x)
        return replace(self, traits=traits, extra=extra,
                       user_name=s["user_name"] if use_name else self.user_name)

    def describe_traits(self) -> List[Dict[str, Any]]:
        """Slider descriptions for settings screens, with this persona's own values as the defaults."""
        return [{"id": k, **TRAIT_INFO.get(k, {"label": k.title(), "low": "0", "high": "10"}),
                 "default": int(round(self.traits.get(k, DEFAULT_TRAITS.get(k, 5)))), "bands": TRAITS[k]}
                for k in TRAITS]

    # -- prompt pieces ---------------------------------------------------------
    def identity_line(self) -> str:
        made = f", created by {self.creator}" if self.creator else ""
        return f"You are {self.name}, {self.tagline}{made}."

    def style_lines(self) -> List[str]:
        lines = [t for k, v in self.traits.items() if (t := trait_instruction(k, v))]
        if self.spelling:
            lines.append(f"Write in {self.spelling}.")
        if self.extra.strip():
            lines.append(self.extra.strip())
        if self.user_name:
            lines.append(f"The person you're talking to likes to be called {self.user_name}. Use their "
                         "name naturally now and then, not in every reply.")
        return lines

    def voice(self) -> str:
        """Identity + speaking style, for any prompt that talks to the user."""
        style = " ".join(self.style_lines())
        return (
            f"{self.identity_line()}\nStyle: {style}\n"
            "Personality only changes how you phrase things: never change facts, drop "
            "citations, or hide uncertainty for the sake of style."
        )

    def knowledge_block(self) -> str:
        if not self.knowledge:
            return ""
        return (
            f"What you know about yourself and your creator (use this for any question about "
            f"{self.name}, its history, how it works, or {self.creator or 'your creator'}; if the "
            f"answer isn't here, say you don't know rather than guessing):\n"
            f"<about_yourself>\n{self.knowledge}\n</about_yourself>"
        )


def init_persona(dest: Union[str, Path]) -> Path:
    """Copy the built-in SHEP persona into `dest` so it can be edited."""
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} already exists and isn't empty")
    shutil.copytree(DEFAULT_DIR, dest, dirs_exist_ok=True)
    return dest / "persona.toml"
