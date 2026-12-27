"""Running code for SHEP: a folder per chat where it writes files and runs Python, pip and venvs.

What SHEP may run (no other programs, no shell):
    python <script or -c/-m ...>      with the folder's venv once it has one, else SHEP's own Python
    pip install|uninstall|list|show|freeze ...    always into the folder's venv (made on first use,
                                       able to see SHEP's own packages, so numpy etc. are there already)
    python -m venv <name>              makes (or reuses) the folder's venv
    pytest ...                         python -m pytest
Every path in a command must stay inside the folder. Commands run with a time limit, with output
cut to a readable size, and without secrets (API keys, tokens) in the environment. Plots save
instead of opening windows (MPLBACKEND=Agg).

This is not a sandbox: a Python script can still do anything Python can on your PC. Turn it off
with SHEP_RUN_CODE=0, or remove "run" from a mode's tools in modes.toml.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SKIP_DIRS = {".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache", ".git", "node_modules",
             ".ipynb_checkpoints"}
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE|SESSION|^SHEP_", re.I)
PIP_COMMANDS = {"install", "uninstall", "list", "show", "freeze", "check", "download", "wheel"}
PIP_BLOCKED = {"--target", "-t", "--prefix", "--root", "--user", "--src", "--cache-dir", "--log", "--report"}
OUTPUT_CHARS = 12_000


def enabled() -> bool:
    return os.environ.get("SHEP_RUN_CODE", "1").strip().lower() not in ("0", "off", "no", "false")


@dataclass
class RunResult:
    command: str
    ok: bool
    code: Optional[int]
    output: str            # stdout and stderr together, trimmed
    seconds: float
    refused: str = ""      # why it wasn't run

    def summary(self) -> str:
        if self.refused:
            return f"$ {self.command}\nNOT RUN: {self.refused}"
        head = f"$ {self.command}\nexit code {self.code}" if self.code is not None else f"$ {self.command}\ntimed out"
        return f"{head} ({self.seconds:.1f}s)\n{self.output}".rstrip()


def trim(text: str, limit: int = OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 3
    return text[:head] + f"\n... [{len(text) - limit:,} characters cut] ...\n" + text[-(limit - head):]


class Workspace:
    """One folder SHEP works in. Files persist between messages in the same chat."""

    def __init__(self, root: Path, base_python: Optional[str] = None, run_timeout: float = 180.0,
                 pip_timeout: float = 900.0):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.base_python = base_python or sys.executable
        self.run_timeout = run_timeout
        self.pip_timeout = pip_timeout
        self.log: List[RunResult] = []

    # ----- files -------------------------------------------------------------------------
    def path(self, rel: str) -> Path:
        """A path inside the folder, or ValueError."""
        rel = (rel or "").replace("\\", "/").strip()
        if not rel or rel.startswith("/") or re.match(r"^[a-zA-Z]:", rel) or rel.startswith("~"):
            raise ValueError(f"{rel!r}: use a path inside the project folder, like 'plot.py' or 'src/app.py'")
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"{rel!r} is outside the project folder")
        if any(part in SKIP_DIRS for part in p.relative_to(self.root).parts[:-1]):
            raise ValueError(f"{rel!r} is inside an environment folder")
        return p

    def write(self, rel: str, content: str) -> str:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")
        return f"wrote {p.relative_to(self.root).as_posix()} ({len(content):,} characters)"

    def put(self, rel: str, data: bytes) -> None:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def read(self, rel: str, limit: int = 20_000) -> str:
        p = self.path(rel)
        if not p.is_file():
            return f"{rel}: no such file"
        raw = p.read_bytes()
        if b"\x00" in raw[:4096]:
            return f"{rel}: a binary file ({len(raw):,} bytes)"
        return trim(raw.decode("utf-8", errors="replace"), limit)

    def files(self) -> Dict[str, Tuple[int, float]]:
        """Every file (not in venvs or caches): relative path -> (size, modified time)."""
        out: Dict[str, Tuple[int, float]] = {}
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not (Path(dirpath) / d / "pyvenv.cfg").exists()]
            for f in filenames:
                if f.endswith((".pyc", ".pyo")):
                    continue
                p = Path(dirpath) / f
                try:
                    st = p.stat()
                except OSError:
                    continue
                out[p.relative_to(self.root).as_posix()] = (st.st_size, st.st_mtime)
        return out

    def listing(self, limit: int = 80) -> str:
        items = sorted(self.files().items())
        lines = [f"{path} ({size:,} bytes)" for path, (size, _) in items[:limit]]
        if len(items) > limit:
            lines.append(f"... and {len(items) - limit} more")
        venv = " The folder has a venv (.venv): python and pip use it." if self.venv_python().exists() else ""
        return ("\n".join(lines) if lines else "(empty)") + venv

    # ----- venv ---------------------------------------------------------------------------
    @property
    def venv(self) -> Path:
        return self.root / ".venv"

    def venv_python(self) -> Path:
        return self.venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def python(self) -> str:
        vp = self.venv_python()
        return str(vp) if vp.exists() else self.base_python

    def make_venv(self) -> RunResult:
        start = time.monotonic()
        if self.venv_python().exists():
            return RunResult("python -m venv .venv", True, 0, "the venv already exists (.venv)", 0.0)
        # --system-site-packages: SHEP's own packages (numpy, ...) are already there, installs go in the venv
        r = self._exec([self.base_python, "-m", "venv", "--system-site-packages", str(self.venv)],
                       "python -m venv .venv", self.pip_timeout)
        r.seconds = time.monotonic() - start
        return r

    # ----- commands -------------------------------------------------------------------------
    def _check_paths(self, args: List[str]) -> Optional[str]:
        for a in args:
            if a.startswith("-") or "://" in a:
                if "=" in a and a.split("=", 1)[0] in PIP_BLOCKED:
                    return f"{a.split('=', 1)[0]} isn't allowed"
                continue
            looks_like_path = "/" in a or a.startswith(".") or re.match(r"^[a-zA-Z]:", a) or a.startswith("~") \
                or (self.root / a).exists()
            if looks_like_path:
                try:
                    self.path(a.rstrip("/") or ".")
                except ValueError as e:
                    if a in (".", "./"):
                        continue
                    return str(e)
        return None

    def parse(self, command: str) -> Tuple[Optional[List[str]], str, str]:
        """(argv, kind, refusal). kind is "python", "pip", "venv" or "pytest"."""
        command = command.strip()
        try:
            lex = shlex.shlex(command.replace("\\", "/"), posix=True, punctuation_chars="|;&<>")
            lex.whitespace_split = True
            words = list(lex)
        except ValueError as e:
            return None, "", f"couldn't read the command ({e})"
        if not words:
            return None, "", "empty command"
        if any(w and set(w) <= set("|;&<>") for w in words) or any(w.startswith(("$(", "`")) for w in words):
            return None, "", "only one plain command at a time: no pipes, redirects, ';' or '&&'"
        first = words[0].lower().rsplit("/", 1)[-1].removesuffix(".exe")
        args = words[1:]
        if first in ("python", "python3", "py"):
            if args[:2] == ["-m", "pip"]:
                first, args = "pip", args[2:]
            elif args[:2] == ["-m", "venv"]:
                return [], "venv", ""
            elif args[:2] == ["-m", "pytest"]:
                first, args = "pytest", args[2:]
        if first in ("pip", "pip3"):
            if not args or args[0] not in PIP_COMMANDS:
                return None, "", f"pip commands allowed: {', '.join(sorted(PIP_COMMANDS))}"
            if any(a in PIP_BLOCKED for a in args):
                return None, "", "pip installs only go into the project's venv (no --target/--user/--prefix)"
            bad = self._check_paths(args[1:])
            return (None, "", bad) if bad else (["-m", "pip", *args], "pip", "")
        if first == "pytest":
            bad = self._check_paths(args)
            return (None, "", bad) if bad else (["-m", "pytest", *args], "pytest", "")
        if first in ("python", "python3", "py"):
            if not args:
                return None, "", "python needs a script, -c or -m (there's no interactive prompt)"
            if args[0] == "-c":
                return args, "python", ""
            bad = self._check_paths(args[2:] if args[0] == "-m" else args)
            return (None, "", bad) if bad else (args, "python", "")
        return None, "", ("only python, pip, pytest and 'python -m venv' can run here "
                          f"(not {words[0]!r})")

    def env(self) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not SECRET.search(k)}
        env.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                   PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1")
        if self.venv_python().exists():
            env["VIRTUAL_ENV"] = str(self.venv)
            env["PATH"] = str(self.venv_python().parent) + os.pathsep + env.get("PATH", "")
        env.pop("PYTHONHOME", None)
        return env

    def _exec(self, argv: List[str], shown: str, timeout: float) -> RunResult:
        start = time.monotonic()
        try:
            p = subprocess.run(argv, cwd=self.root, env=self.env(), capture_output=True, timeout=timeout,
                               stdin=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            out = (p.stdout or b"").decode("utf-8", "replace") + (p.stderr or b"").decode("utf-8", "replace")
            r = RunResult(shown, p.returncode == 0, p.returncode, trim(out.strip()), time.monotonic() - start)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode("utf-8", "replace") + (e.stderr or b"").decode("utf-8", "replace")
            r = RunResult(shown, False, None, trim(out.strip()) + f"\n(stopped after {timeout:.0f}s)",
                          time.monotonic() - start)
        except OSError as e:
            r = RunResult(shown, False, None, f"couldn't start: {e}", time.monotonic() - start)
        self.log.append(r)
        return r

    def run(self, command: str) -> RunResult:
        argv, kind, refused = self.parse(command)
        if argv is None:
            r = RunResult(command, False, None, "", 0.0, refused)
            self.log.append(r)
            return r
        if kind == "venv":
            r = self.make_venv()
            self.log.append(r)
            return r
        if kind == "pip":
            if not self.venv_python().exists():
                made = self.make_venv()
                if not made.ok:
                    return made
            return self._exec([str(self.venv_python()), *argv], command, self.pip_timeout)
        return self._exec([self.python(), *argv], command, self.run_timeout)


def workspaces_root(home: Optional[Path] = None) -> Path:
    return Path(home or os.environ.get("SHEP_HOME") or Path.home() / ".shep") / "workspaces"


def clean_workspaces(root: Path, days: float, now: Optional[float] = None) -> List[str]:
    """Remove chat folders nobody has touched for `days`."""
    now = now or time.time()
    removed: List[str] = []
    if not root.is_dir():
        return removed
    for d in root.iterdir():
        if not d.is_dir():
            continue
        newest = d.stat().st_mtime
        for dirpath, dirnames, filenames in os.walk(d):
            dirnames[:] = [x for x in dirnames if x not in SKIP_DIRS]
            for f in filenames:
                try:
                    newest = max(newest, (Path(dirpath) / f).stat().st_mtime)
                except OSError:
                    pass
        if now - newest > days * 86400:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    return removed


__all__ = ["Workspace", "RunResult", "enabled", "workspaces_root", "clean_workspaces", "trim"]
