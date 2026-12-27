"""Running code for SHEP: a folder per chat where it writes files and runs Python, pip and venvs.

What SHEP may run (no other programs, no shell):
    python <script or -c/-m ...>      with the active venv once there is one, else SHEP's own Python
    pip install|uninstall|list|show|freeze ...    into the active venv (.venv is made on first use)
    python -m venv NAME [--python 3.11] [--clear] [--system-site-packages]
                                       a venv in the folder, with any Python version: installed ones are
                                       found (py launcher, pythonX.Y on PATH), others are fetched with uv
    python3.11 ... / py -3.11 ... / NAME/Scripts/python ...    a particular Python or venv
    use NAME / venvs                   pick the active venv / list venvs and Python versions
    pytest ...                         python -m pytest
Venvs are isolated from SHEP's own packages unless --system-site-packages is given, so a project's
installs can't clash with what SHEP has installed.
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
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".git", "node_modules",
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
    finished_at: float = 0.0   # wall-clock time it ended (time.time())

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
        self.cancel: Optional[threading.Event] = None     # set: the running command is killed

    # ----- files -------------------------------------------------------------------------
    def path(self, rel: str) -> Path:
        """A path inside the folder, or ValueError."""
        rel = (rel or "").replace("\\", "/").strip()
        if not rel or rel.startswith("/") or re.match(r"^[a-zA-Z]:", rel) or rel.startswith("~"):
            raise ValueError(f"{rel!r}: use a path inside the project folder, like 'plot.py' or 'src/app.py'")
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"{rel!r} is outside the project folder")
        parts = p.relative_to(self.root).parts
        for i in range(1, len(parts)):
            if parts[i - 1] in SKIP_DIRS or (self.root.joinpath(*parts[:i]) / "pyvenv.cfg").exists():
                raise ValueError(f"{rel!r} is inside a venv or cache folder")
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

    def tree(self, rel: str = "", depth: int = 3, limit: int = 150) -> str:
        """The files under a folder, indented under their folders, with sizes (venvs and caches left out).
        Deeper than `depth`, a folder shows how many files it holds."""
        base = self.path(rel) if rel.strip(" ./") else self.root
        if not base.is_dir():
            return f"{rel}: no such folder"
        lines: List[str] = []
        shown_dirs: set = set()
        deep: Dict[str, int] = {}
        for path, (size, _) in sorted(self.files().items()):
            p = self.root / path
            if base != self.root and base not in p.parents:
                continue
            parts = p.relative_to(base).parts
            for k in range(1, min(len(parts), depth + 1)):
                d = "/".join(parts[:k])
                if d not in shown_dirs:
                    shown_dirs.add(d)
                    lines.append("  " * (k - 1) + parts[k - 1] + "/")
            if len(parts) > depth:
                d = "/".join(parts[:depth])
                deep[d] = deep.get(d, 0) + 1
                continue
            lines.append("  " * (len(parts) - 1) + f"{parts[-1]} ({size:,} bytes)")
        for d, n in deep.items():
            at = next((i for i, ln in enumerate(lines) if ln.strip() == d.rsplit("/", 1)[-1] + "/"
                       and ln.startswith("  " * (d.count("/")))), None)
            if at is not None:
                lines[at] += f"  ({n} more file{'s' if n > 1 else ''} inside: list this folder to see them)"
        if len(lines) > limit:
            lines = lines[:limit] + [f"... and {len(lines) - limit} more lines (list a sub-folder to see them)"]
        return "\n".join(lines) or "(empty)"

    def grep(self, query: str, rel: str = "", limit: int = 60) -> str:
        """Lines containing `query` (case-insensitive) in the folder's text files, as path:line: text."""
        q = query.strip().lower()
        if not q:
            return "give some text to search for"
        base = self.path(rel) if rel.strip(" ./") else self.root
        hits: List[str] = []
        for path, (size, _) in sorted(self.files().items()):
            p = self.root / path
            if (base != self.root and base not in p.parents) or size > 2_000_000:
                continue
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue
            for n, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
                if q in line.lower():
                    hits.append(f"{path}:{n}: {line.strip()[:200]}")
                    if len(hits) >= limit:
                        return "\n".join(hits) + f"\n... (stopped at {limit} matches: search a sub-folder)"
        return "\n".join(hits) or f"no lines contain {query!r}"

    def overview(self, rel: str) -> str:
        """What a downloaded project holds: its layout, README, model files and runnable scripts."""
        base = self.path(rel)
        files = [p for p in self.files() if (self.root / p) == base or base in (self.root / p).parents]
        rels = [Path(p).relative_to(base.relative_to(self.root)).as_posix() for p in files]
        readme = next((p for p in sorted(rels, key=len) if Path(p).name.lower().startswith("readme")), "")
        models = [p for p in rels if p.lower().endswith((".xml", ".urdf", ".mjcf", ".sdf", ".usd", ".stl", ".obj"))]
        scripts = [p for p in rels if p.endswith(".py")]
        mains = []
        for p in scripts[:200]:
            try:
                txt = (base / p).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "__main__" in txt or re.search(r"mujoco\.viewer|launch_passive|plt\.show|while True", txt):
                flags = [f for f, pat in (("opens a viewer window", r"mujoco\.viewer|launch_passive|\.launch\("),
                                          ("shows plots in a window", r"plt\.show"),
                                          ("loops forever", r"while True"), ("asks for input", r"\binput\("))
                         if re.search(pat, txt)]
                mains.append(p + (f"  ({', '.join(flags)}: won't finish here)" if flags else ""))
        deps = [p for p in rels if Path(p).name.lower() in ("requirements.txt", "pyproject.toml", "setup.py",
                                                           "environment.yml", "setup.cfg")]
        out = [f"Layout of {base.relative_to(self.root).as_posix()}/:", self.tree(rel, depth=3, limit=80)]
        if readme:
            text = (base / readme).read_text(encoding="utf-8", errors="replace")
            out.append(f"\n{readme} (start):\n" + trim(text, 3000))
        if models:
            out.append("\nModel and mesh files: " + ", ".join(models[:30]))
        if deps:
            out.append("Dependency files: " + ", ".join(deps))
        if mains:
            out.append("Scripts that run something: " + "; ".join(mains[:15]))
        return "\n".join(out)

    def listing(self, limit: int = 80) -> str:
        items = sorted(self.files().items())
        lines = [f"{path} ({size:,} bytes)" for path, (size, _) in items[:limit]]
        if len(items) > limit:
            lines.append(f"... and {len(items) - limit} more")
        return ("\n".join(lines) if lines else "(empty)") + "\n" + self.describe_venvs()

    # ----- venvs ---------------------------------------------------------------------------
    @staticmethod
    def _venv_python_in(folder: Path) -> Path:
        return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def venvs(self) -> Dict[str, Path]:
        """The folder's venvs: name -> folder (any top-level folder with a pyvenv.cfg)."""
        out: Dict[str, Path] = {}
        try:
            for d in sorted(self.root.iterdir()):
                if d.is_dir() and (d / "pyvenv.cfg").exists():
                    out[d.name] = d
        except OSError:
            pass
        return out

    @property
    def active(self) -> str:
        """The venv python and pip use: the last one made or picked with `use NAME`."""
        names = self.venvs()
        try:
            chosen = (self.root / ".shep-venv").read_text(encoding="utf-8").strip()
        except OSError:
            chosen = ""
        if chosen in names:
            return chosen
        return ".venv" if ".venv" in names else (next(iter(names)) if names else "")

    def _set_active(self, name: str) -> None:
        (self.root / ".shep-venv").write_text(name, encoding="utf-8")

    @property
    def venv(self) -> Path:
        return self.root / (self.active or ".venv")

    def venv_python(self) -> Path:
        return self._venv_python_in(self.venv)

    def python(self) -> str:
        vp = self.venv_python()
        return str(vp) if self.active and vp.exists() else self.base_python

    def venv_version(self, folder: Path) -> str:
        try:
            cfg = (folder / "pyvenv.cfg").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        m = re.search(r"^\s*(?:version|version_info)\s*=\s*(\d+\.\d+)", cfg, re.M)
        return m.group(1) if m else ""

    def make_venv(self, name: str = ".venv", version: str = "", clear: bool = False,
                  system_site: bool = False) -> RunResult:
        """Make (or reuse) a venv in the folder, with a given Python version if asked for. A version that
        isn't installed is fetched with uv (installed into ~/.shep/tools the first time)."""
        start = time.monotonic()
        shown = f"make venv {name}" + (f" with Python {version}" if version else "")
        try:
            folder = self.path(name)
        except ValueError as e:
            return RunResult(shown, False, None, "", 0.0, str(e))
        if folder.parent != self.root:
            return RunResult(shown, False, None, "", 0.0, "make venvs at the top of the project folder (a plain name)")
        if (folder / "pyvenv.cfg").exists() and not clear:
            have = self.venv_version(folder)
            if not version or have == version:
                self._set_active(name)
                return RunResult(shown, True, 0, f"{name} already exists (Python {have or '?'}); python and pip now "
                                 f"use it. To start it fresh, add --clear.", 0.0)
            return RunResult(shown, False, 1, f"{name} already exists with Python {have}, not {version}. Pick another "
                             "name, or add --clear to replace it.", 0.0)
        if folder.exists() and clear:
            shutil.rmtree(folder, ignore_errors=True)
        flags = ["--system-site-packages"] if system_site else []
        exe = self.base_python
        if version:
            found = python_versions().get(version)
            if found:
                exe = found
            else:
                uv = find_uv(install=True)
                if not uv:
                    return RunResult(shown, False, 1, f"Python {version} isn't installed, and uv (which can fetch "
                                     "it) couldn't be set up. Installed: " + (", ".join(python_versions()) or "none"),
                                     time.monotonic() - start)
                r = self._exec([uv, "venv", "--seed", "--python", version, *flags, str(folder)], shown,
                               self.pip_timeout, log=False)
                r.seconds = time.monotonic() - start
                if r.ok:
                    self._set_active(name)
                    r.output = (r.output + f"\nMade {name} with Python {version} (fetched by uv); python and pip "
                                "now use it.").strip()
                return r
        r = self._exec([exe, "-m", "venv", *flags, str(folder)], shown, self.pip_timeout, log=False)
        r.seconds = time.monotonic() - start
        if r.ok:
            self._set_active(name)
            v = self.venv_version(folder)
            r.output = (r.output + f"\nMade {name} (Python {v or '?'}); python and pip now use it.").strip()
        return r

    # ----- downloads -------------------------------------------------------------------------
    def download(self, url: str, rel: str = "", unzip: bool = True) -> str:
        """Fetch a public URL into the folder. A GitHub repository page comes as the repo's files;
        a .zip is unpacked (safely) into a folder."""
        from .models_online import MAX_ZIP_TOTAL, _fetch
        import io
        import zipfile
        gh = re.match(r"https?://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?(?:tree/([^?#]+))?$", url.strip())
        if gh:
            ref = gh.group(3) or "HEAD"
            name = gh.group(2)
            url = f"https://codeload.github.com/{gh.group(1)}/{name}/zip/{ref}"
            rel = rel or name
        name = rel or (url.split("?")[0].rstrip("/").rsplit("/", 1)[-1] or "download")
        data = _fetch(url, None, 300_000_000, 120.0)
        if unzip and data[:2] == b"PK":
            dest = self.path(re.sub(r"\.zip$", "", name, flags=re.I) or "download")
            total, count = 0, 0
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                members = [m for m in z.infolist() if not m.is_dir()]
                # GitHub zips put everything in one top folder (repo-main/): drop it
                tops = {m.filename.split("/", 1)[0] for m in members}
                strip = len(tops) == 1 and all("/" in m.filename for m in members)
                for m in members:
                    inner = m.filename.split("/", 1)[1] if strip else m.filename
                    total += m.file_size
                    if total > MAX_ZIP_TOTAL or count > 20_000:
                        raise ValueError("the zip is too big to unpack")
                    target = (dest / inner).resolve()
                    if dest.resolve() not in target.parents:
                        continue                                   # a path trying to escape the folder
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(m))
                    count += 1
            where = dest.relative_to(self.root).as_posix()
            return f"downloaded and unpacked {count} files into {where}/\n\n" + self.overview(where)
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return f"downloaded {p.relative_to(self.root).as_posix()} ({len(data):,} bytes)"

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

    def _interpreter(self, word: str, args: List[str]) -> Tuple[Optional[str], List[str], str, str]:
        """Which Python a command names: (exe or None for the active venv, remaining args, version, refusal)."""
        low = word.lower().removesuffix(".exe")
        base = low.rsplit("/", 1)[-1]
        if "/" in low:                                     # .venv/Scripts/python, tf311/bin/python3
            p = Path(os.path.normpath(self.root / word))       # not resolve(): venv pythons are often symlinks
            if os.name == "nt" and not p.exists():
                p = Path(str(p) + ".exe")
            venv = p.parent.parent
            if (self.root not in p.parents or venv.parent != self.root or not (venv / "pyvenv.cfg").exists()
                    or not p.exists() or not re.match(r"python(3(\.\d+)?)?$", base)):
                return None, args, "", f"{word} isn't a Python in one of the project's venvs"
            return str(p), args, "", ""
        m = re.match(r"python(\d\.\d+)$", base)
        if m:
            return "", args, m.group(1), ""
        if base == "py" and args and re.match(r"^-\d\.\d+$", args[0]):
            return "", args[1:], args[0][1:], ""
        return None, args, "", ""

    def parse(self, command: str) -> Tuple[Optional[List[str]], str, str]:
        """(argv, kind, refusal). kind is "python", "pip", "venv", "use", "venvs" or "pytest".
        For "venv", argv is [name, version, "clear"/"", "system"/""]."""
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
        if first == "use":
            return (args[:1], "use", "") if len(args) == 1 else (None, "", "use NAME: pick which venv python/pip use")
        if first == "venvs":
            return [], "venvs", ""
        exe: Optional[str] = None
        version = ""
        if re.match(r"(python(3|\d\.\d+)?|py)$", first) or "/" in words[0]:
            exe, args, version, refused = self._interpreter(words[0], args)
            if refused:
                return None, "", refused
            first = "python"
        if first == "python":
            if args[:2] == ["-m", "venv"]:
                rest = args[2:]
                opts = {a for a in rest if a.startswith("-")}
                pyver = ""
                for i, a in enumerate(rest):
                    if a == "--python" and i + 1 < len(rest):
                        pyver = rest[i + 1]
                    elif a.startswith("--python="):
                        pyver = a.split("=", 1)[1]
                names = [a for i, a in enumerate(rest) if not a.startswith("-") and not (i and rest[i - 1] == "--python")]
                if len(names) != 1:
                    return None, "", "python -m venv NAME (one name; add --python 3.11 for another Python version)"
                unknown = opts - {"--clear", "--system-site-packages", "--upgrade-deps"} - {o for o in opts
                                                                                        if o.startswith("--python")}
                if unknown:
                    return None, "", f"venv options allowed: --clear, --system-site-packages, --python X.Y (not {sorted(unknown)})"
                return [names[0], pyver or version, "clear" if "--clear" in opts else "",
                        "system" if "--system-site-packages" in opts else ""], "venv", ""
            if args[:2] == ["-m", "pip"]:
                first, args = "pip", args[2:]
            elif args[:2] == ["-m", "pytest"]:
                first, args = "pytest", args[2:]
        if first in ("pip", "pip3"):
            if not args or args[0] not in PIP_COMMANDS:
                return None, "", f"pip commands allowed: {', '.join(sorted(PIP_COMMANDS))}"
            if any(a in PIP_BLOCKED for a in args):
                return None, "", "pip installs only go into a project venv (no --target/--user/--prefix)"
            bad = self._check_paths(args[1:])
            return (None, "", bad) if bad else ([exe or "", version, "-m", "pip", *args], "pip", "")
        if first == "pytest":
            bad = self._check_paths(args)
            return (None, "", bad) if bad else ([exe or "", version, "-m", "pytest", *args], "pytest", "")
        if first == "python":
            if not args:
                return None, "", "python needs a script, -c or -m (there's no interactive prompt)"
            if args[0] == "-c":
                return [exe or "", version, *args], "python", ""
            bad = self._check_paths(args[2:] if args[0] == "-m" else args)
            return (None, "", bad) if bad else ([exe or "", version, *args], "python", "")
        return None, "", ("only python, pip, pytest, 'python -m venv NAME', 'use NAME' and 'venvs' can run here "
                          f"(not {words[0]!r})")

    def env(self, venv: Optional[Path] = None) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not SECRET.search(k)}
        env.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                   PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1")
        for k in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
            env.pop(k, None)
        venv = venv if venv is not None else (self.venv if self.active else None)
        if venv is not None:
            env["VIRTUAL_ENV"] = str(venv)
            env["PATH"] = str(self._venv_python_in(venv).parent) + os.pathsep + env.get("PATH", "")
        return env

    def _exec(self, argv: List[str], shown: str, timeout: float, log: bool = True,
              venv: Optional[Path] = None) -> RunResult:
        start = time.monotonic()
        try:
            with tempfile.TemporaryFile() as out_f:
                p = subprocess.Popen(argv, cwd=self.root, env=self.env(venv), stdout=out_f, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                stopped = timed_out = False
                while True:
                    try:
                        p.wait(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        if self.cancel is not None and self.cancel.is_set():
                            stopped = True
                        elif time.monotonic() - start > timeout:
                            timed_out = True
                        else:
                            continue
                        _kill(p)
                        break
                out_f.seek(0)
                out = out_f.read(4_000_000).decode("utf-8", "replace")
            if stopped:
                from .cancel import Stopped
                raise Stopped()
            if timed_out:
                r = RunResult(shown, False, None, trim(out.strip()) + f"\n(stopped after {timeout:.0f}s)",
                              time.monotonic() - start)
            else:
                r = RunResult(shown, p.returncode == 0, p.returncode, trim(out.strip()), time.monotonic() - start)
        except OSError as e:
            r = RunResult(shown, False, None, f"couldn't start: {e}", time.monotonic() - start)
        r.finished_at = time.time()
        if log:
            self.log.append(r)
        return r

    def describe_venvs(self) -> str:
        names = self.venvs()
        act = self.active
        lines = [f"{'* ' if n == act else '  '}{n} (Python {self.venv_version(d) or '?'})" for n, d in names.items()]
        vers = python_versions()
        return (("Venvs (* = the one python and pip use):\n" + "\n".join(lines)) if lines else "No venvs yet.") + \
            ("\nPython versions installed: " + ", ".join(vers) if vers else "") + \
            "\nOther versions can be fetched: python -m venv NAME --python 3.11"

    def run(self, command: str, timeout: Optional[float] = None) -> RunResult:
        """Run one allowed command. `timeout` (seconds, up to 30 minutes) for a longer job such as training."""
        if timeout:
            saved = self.run_timeout
            self.run_timeout = max(10.0, min(float(timeout), 1800.0))
            try:
                return self.run(command)
            finally:
                self.run_timeout = saved
        argv, kind, refused = self.parse(command)
        if argv is None:
            r = RunResult(command, False, None, "", 0.0, refused)
            self.log.append(r)
            return r
        if kind == "venv":
            r = self.make_venv(argv[0], argv[1], argv[2] == "clear", argv[3] == "system")
            r.command = command
            self.log.append(r)
            return r
        if kind == "use":
            names = self.venvs()
            if argv[0] not in names:
                r = RunResult(command, False, 1, f"no venv called {argv[0]!r}. " + self.describe_venvs(), 0.0)
            else:
                self._set_active(argv[0])
                r = RunResult(command, True, 0, f"python and pip now use {argv[0]} "
                              f"(Python {self.venv_version(names[argv[0]]) or '?'})", 0.0)
            self.log.append(r)
            return r
        if kind == "venvs":
            r = RunResult(command, True, 0, self.describe_venvs(), 0.0)
            self.log.append(r)
            return r
        exe, version, rest = argv[0], argv[1], argv[2:]
        venv: Optional[Path] = None
        if version and not exe:
            # python3.11 ...: a venv with that version if there is one, else that installed Python
            match = [d for d in self.venvs().values() if self.venv_version(d) == version]
            if match:
                venv = match[0]
                exe = str(self._venv_python_in(venv))
            else:
                exe = python_versions().get(version, "")
                if not exe:
                    r = RunResult(command, False, 1, f"Python {version} isn't installed. Make a venv with it: "
                                  f"python -m venv py{version.replace('.', '')} --python {version}", 0.0)
                    self.log.append(r)
                    return r
        elif exe:
            venv = Path(exe).parent.parent
        if kind == "pip":
            if not exe:
                if not self.active:
                    made = self.make_venv(".venv")
                    if not made.ok:
                        self.log.append(made)
                        return made
                exe, venv = str(self.venv_python()), self.venv
            elif venv is None or not (venv / "pyvenv.cfg").exists():
                r = RunResult(command, False, None, "", 0.0, "pip only installs into a project venv")
                self.log.append(r)
                return r
            return self._exec([exe, *rest], command, self.pip_timeout, venv=venv)
        if not exe:
            exe = self.python()
            venv = self.venv if self.active else None
        return self._exec([exe, *rest], command, self.run_timeout, venv=venv)


def _kill(p: "subprocess.Popen[bytes]") -> None:
    """Stop a command and anything it started (pip's build steps, a script's worker processes)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=15,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        p.kill()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def python_versions() -> Dict[str, str]:
    """Installed Pythons: "3.11" -> path. From SHEP's own Python, the Windows py launcher, pythonX.Y on
    PATH, and Pythons uv has fetched."""
    global _VERSIONS
    if _VERSIONS is not None:
        return _VERSIONS
    found: Dict[str, str] = {f"{sys.version_info[0]}.{sys.version_info[1]}": sys.executable}

    def ask(argv: List[str]) -> str:
        try:
            return subprocess.run(argv, capture_output=True, timeout=20, stdin=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.decode("utf-8", "replace")
        except (OSError, subprocess.SubprocessError):
            return ""
    if os.name == "nt" and shutil.which("py"):
        for line in ask(["py", "-0p"]).splitlines():          #  -V:3.11 *   C:\...\python.exe
            m = (re.search(r"-V:(\d+\.\d+)\S*\s+\*?\s*(\S.*python\w*\.exe)", line, re.I) or
                 re.search(r"^\s*-(\d+\.\d+)(?:-\d+)?\s+\*?\s*(\S.*python\w*\.exe)", line, re.I))
            if m:
                found.setdefault(m.group(1), m.group(2).strip())
    for minor in range(8, 15):
        exe = shutil.which(f"python3.{minor}")
        if exe:
            found.setdefault(f"3.{minor}", exe)
    uv = find_uv(install=False)
    if uv:
        for line in ask([uv, "python", "list", "--only-installed"]).splitlines():
            m = re.match(r"\S*?-(\d+\.\d+)\.\d+\S*\s+(.+?)(?:\s+->.*)?$", line.strip())
            if m and os.path.exists(m.group(2).strip()):
                found.setdefault(m.group(1), m.group(2).strip())
    _VERSIONS = dict(sorted(found.items(), key=lambda kv: [int(x) for x in kv[0].split(".")]))
    return _VERSIONS


_VERSIONS: Optional[Dict[str, str]] = None


def tools_dir() -> Path:
    return Path(os.environ.get("SHEP_HOME") or Path.home() / ".shep") / "tools"


def find_uv(install: bool = False) -> str:
    """uv, the tool that fetches Python versions. On PATH, or in SHEP's own tools venv
    (~/.shep/tools/uv), which is made and filled with `pip install uv` when needed."""
    global _VERSIONS
    on_path = shutil.which("uv")
    if on_path:
        return on_path
    venv = tools_dir() / "uv"
    exe = venv / ("Scripts/uv.exe" if os.name == "nt" else "bin/uv")
    if exe.exists():
        return str(exe)
    if not install:
        return ""
    try:
        subprocess.run([sys.executable, "-m", "venv", str(venv)], capture_output=True, timeout=300, check=True)
        py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run([str(py), "-m", "pip", "install", "--quiet", "uv"], capture_output=True, timeout=600,
                       check=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    _VERSIONS = None                    # uv may know more Pythons now
    return str(exe) if exe.exists() else ""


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


__all__ = ["Workspace", "RunResult", "enabled", "python_versions", "find_uv", "workspaces_root", "clean_workspaces", "trim"]
