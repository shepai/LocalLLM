"""Chat modes: which models, effort, instructions and tools each kind of chat uses.

Each mode has a `full`, an optional `mid` and a `lite` model set. For each role (model,
fast_model, vision_model) the full model is used if it's downloaded, else the mid one, else the
lite one, else the full one (and `missing` says what to pull).
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

try:  # Python 3.11+
    import tomllib  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

from ..config import EFFORTS

BUILTIN = Path(__file__).parent / "modes.toml"
ROLES = ("model", "fast_model", "vision_model")
TOOLS = ("web", "papers", "openscad", "python", "images")
DESIGN_TOOLS = ("auto", "openscad", "python")


@dataclass
class Mode:
    id: str
    name: str
    description: str = ""
    effort: Optional[str] = None
    tools: Tuple[str, ...] = ("web",)
    prompt: str = ""
    write_files: bool = False
    num_ctx: Optional[int] = None    # context length for this mode's models (None = the config's)
    full: Dict[str, str] = field(default_factory=dict)
    lite: Dict[str, str] = field(default_factory=dict)
    design_tool: str = "auto"        # 3D design: "auto", "openscad" or "python"
    mid: Dict[str, str] = field(default_factory=dict)   # for ~12 GB GPUs

    def uses(self, tool: str) -> bool:
        return tool in self.tools

    def all_models(self, tier: str = "both") -> List[str]:
        sets = {"both": [self.full, self.lite], "all": [self.full, self.mid, self.lite], "full": [self.full],
                "lite": [self.lite], "mid": [self.mid or self.lite]}[tier]
        out: List[str] = []
        for s in sets:
            for role in ROLES:
                if s.get(role) and s[role] not in out:
                    out.append(s[role])
        return out


@dataclass
class Resolved:
    models: Dict[str, str]          # role -> model to use
    tiers: Dict[str, str]           # role -> "full" | "mid" | "lite" | "missing" | "unknown"
    missing: List[str]              # full models to pull (when neither full nor lite is there)

    @property
    def tier(self) -> str:
        values = set(self.tiers.values())
        if values <= {"full", "unknown"}:
            return "full"
        if "missing" in values:
            return "missing"
        if values <= {"mid"}:
            return "mid"
        return "lite" if values <= {"lite"} else "mixed"


def _installed(name: str, have: Iterable[str]) -> bool:
    have = set(have)
    return name in have or (":" not in name and f"{name}:latest" in have)


def resolve(mode: Mode, installed: Optional[Iterable[str]]) -> Resolved:
    """Pick a model per role. installed=None means we can't tell (use full, report "unknown")."""
    models: Dict[str, str] = {}
    tiers: Dict[str, str] = {}
    missing: List[str] = []
    have = list(installed) if installed is not None else None
    # prefer a whole tier that's fully downloaded, so models of one size are used together
    complete: Optional[Tuple[str, Dict[str, str]]] = None
    if have is not None:
        for tier_name, s in (("full", mode.full), ("mid", mode.mid), ("lite", mode.lite)):
            if s and all(_installed(v, have) for v in s.values()):
                complete = (tier_name, s)
                break
    for role in ROLES:
        if complete and complete[1].get(role):
            models[role], tiers[role] = complete[1][role], complete[0]
            continue
        full, mid, lite = mode.full.get(role), mode.mid.get(role), mode.lite.get(role)
        if not full and not lite and not mid:
            continue
        if have is None:
            models[role], tiers[role] = (full or lite), "unknown"  # type: ignore[assignment]
        elif full and _installed(full, have):
            models[role], tiers[role] = full, "full"
        elif mid and _installed(mid, have):
            models[role], tiers[role] = mid, "mid"
        elif lite and _installed(lite, have):
            models[role], tiers[role] = lite, "lite"
        else:
            models[role], tiers[role] = (full or lite), "missing"  # type: ignore[assignment]
            missing.append(full or lite)  # type: ignore[arg-type]
    return Resolved(models, tiers, missing)


@dataclass
class ModeSet:
    modes: Dict[str, Mode]
    default: str
    source: str = ""

    def get(self, mode_id: Optional[str]) -> Mode:
        return self.modes.get(mode_id or "", self.modes[self.default])

    def ids(self) -> List[str]:
        return list(self.modes)

    def models_to_pull(self, tier: str = "full", mode_id: Optional[str] = None) -> List[str]:
        modes = [self.modes[mode_id]] if mode_id else list(self.modes.values())
        out: List[str] = []
        for m in modes:
            for name in m.all_models(tier):
                if name not in out:
                    out.append(name)
        return out


def user_modes_path(home: Optional[Path] = None) -> Path:
    from ..store import default_home
    return (home or default_home()) / "modes.toml"


def load_modes(path: Optional[Union[str, Path]] = None) -> ModeSet:
    """Load modes: the given file, else ~/.shep/modes.toml if it exists, else the built-in set."""
    if path:
        p = Path(path)
    else:
        user = user_modes_path()
        p = user if user.exists() else BUILTIN
    with open(p, "rb") as f:
        data = tomllib.load(f)
    raw = data.get("modes") or {}
    if not raw:
        raise ValueError(f"{p}: no [modes.*] sections")
    modes: Dict[str, Mode] = {}
    for mid, m in raw.items():
        effort = m.get("effort")
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"{p}: mode {mid!r} has unknown effort {effort!r}")
        tools = tuple(m.get("tools", ["web"]))
        bad = [t for t in tools if t not in TOOLS]
        if bad:
            raise ValueError(f"{p}: mode {mid!r} has unknown tools {bad}; known: {', '.join(TOOLS)}")
        full = {k: str(v) for k, v in (m.get("full") or {}).items() if k in ROLES and v}
        lite = {k: str(v) for k, v in (m.get("lite") or {}).items() if k in ROLES and v}
        middle = {k: str(v) for k, v in (m.get("mid") or {}).items() if k in ROLES and v}
        if "model" not in full and "model" not in lite and "model" not in middle:
            raise ValueError(f"{p}: mode {mid!r} needs a model in [modes.{mid}.full]")
        num_ctx = m.get("num_ctx")
        if num_ctx is not None and (not isinstance(num_ctx, int) or num_ctx < 1024):
            raise ValueError(f"{p}: mode {mid!r} num_ctx must be a whole number >= 1024")
        design_tool = str(m.get("design_tool", "auto"))
        if design_tool not in DESIGN_TOOLS:
            raise ValueError(f"{p}: mode {mid!r} design_tool must be one of {', '.join(DESIGN_TOOLS)}")
        modes[mid] = Mode(mid, m.get("name", mid.title()), m.get("description", ""), effort, tools,
                          (m.get("prompt") or "").strip(), bool(m.get("write_files", False)), num_ctx,
                          full, lite, design_tool, middle)
    default = data.get("default", next(iter(modes)))
    if default not in modes:
        default = next(iter(modes))
    return ModeSet(modes, default, str(p))


def init_modes(dest: Optional[Union[str, Path]] = None) -> Path:
    """Copy the built-in modes.toml to ~/.shep/modes.toml (or dest) for editing."""
    target = Path(dest) if dest else user_modes_path()
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BUILTIN, target)
    return target
