"""SHEP's run-code loop: write files, run Python / pip / venv commands, read the output, fix, repeat.

The model answers each step with one JSON action. Results go back to it as the next message.
At the end, files it made or changed come back as answer files: plots and pictures show in the
chat, STLs in the 3D viewer, and everything is in the download zip.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from .files import OutputFile
from .llm import LLMError, RepetitionError
from .runner import RunResult, Workspace, trim
from .text import parse_json

if TYPE_CHECKING:
    from .agent import Researcher

# steps per message: big projects need room to plan, write, test, fix and visualise
STEPS = {"low": 12, "medium": 30, "high": 60, "extra": 100}
MAX_OUT_FILES, MAX_OUT_FILE, MAX_OUT_TOTAL = 40, 50_000_000, 200_000_000

ACTIONS = ["write_file", "edit_file", "append_file", "run", "read_file", "list_files", "search_code", "inspect",
           "download", "search_web", "read_url", "finish"]
ACTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": ACTIONS},
        "path": {"type": "string"},
        "content": {"type": "string"},
        "command": {"type": "string"},
        "answer": {"type": "string"},
        "url": {"type": "string"},
        "query": {"type": "string"},
        "timeout": {"type": "integer"},
        "code": {"type": "string"},
        "old": {"type": "string"},
        "new": {"type": "string"},
        "expr": {"type": "string"},
    },
    "required": ["action"],
}

SYSTEM = """{voice}

You work in a project folder on the user's PC, and you can write files there and run commands.
Reply with ONE JSON object per turn, choosing one action:
  {{"thought": "short plan", "action": "write_file", "path": "plot.py", "content": "<the whole file>"}}
  {{"thought": "...", "action": "edit_file", "path": "plot.py", "old": "<exact lines now>", "new": "<replacement>"}}
      (change part of a file: the best way to fix a bug, instead of rewriting the whole file)
  {{"thought": "...", "action": "append_file", "path": "big.py", "content": "<more of the file>"}}
      (long files: write_file the first part, then append_file the rest, so no reply gets cut off)
  {{"thought": "...", "action": "run", "command": "python plot.py"}}
      (add "timeout": 900 for a long job such as training; the default stop is 180 seconds)
  {{"thought": "...", "action": "read_file", "path": "data.csv"}}
  {{"thought": "...", "action": "list_files", "path": "repo/sim"}}   (a folder's files; no path = everything)
  {{"thought": "...", "action": "search_code", "query": "actuator", "path": "repo"}}   (lines that contain it)
  {{"thought": "...", "action": "inspect", "code": "import mujoco\nm = mujoco.MjModel.from_xml_path('robot.xml')",
    "expr": "m.actuator(0)", "query": "range"}}
      (runs the code, then shows what expr really is: its type, its attributes containing the query,
       their values, and its docs. Use it instead of guessing attribute names.)
  {{"thought": "...", "action": "download", "url": "https://github.com/owner/repo", "path": "repo"}}
      (a GitHub repo comes as its files in that folder; a .zip is unpacked; anything else is saved)
  {{"thought": "...", "action": "search_web", "query": "tensorflow supported python versions"}}
  {{"thought": "...", "action": "read_url", "url": "https://..."}}   (a web page as text)
  {{"thought": "...", "action": "finish", "answer": "<your reply to the user, in Markdown>"}}

Commands you can run (one at a time, no pipes, '&&' or redirects):
  python <script.py> [args]    python -c "..."    python -m <module>    pytest [args]
  pip install <packages>       (into the active venv; .venv is made the first time)
  python -m venv NAME --python 3.11    a venv with that Python version (fetched if not installed);
                                        it becomes the active one. Add --clear to remake one.
  use NAME                     switch the active venv          venvs    list venvs and Python versions
  python3.11 ... / NAME/Scripts/python ...    run with a particular Python or venv
Nothing else runs (no ls, cd, git, npm). Paths are relative to the project folder.

Environments:
- Venvs start empty (they don't see SHEP's packages), so install what the project needs.
- "No matching distribution found" or "requires-python" usually means the package doesn't support
  this Python version: check which versions it supports (search_web), then make a venv with one, e.g.
  python -m venv tf-py311 --python 3.11, and install there.
- Dependency conflicts: start a fresh venv for the project instead of forcing versions back and forth.
- A repo with requirements.txt or pyproject.toml: download it, read its README, install what it needs.

Working with someone else's code (a downloaded repo, attached files):
- READ before you run. Look at the overview you get after downloading, read the README and the files
  that matter (the model XML, the main classes), and use search_code to find things (e.g. "actuator",
  "def step"). Understand what's there, then write your own script that uses it.
- Don't run a repo's example or demo scripts unless the user asks you to. Many open a viewer window
  or loop forever, so here they never finish. Never edit a repo's files unless asked: put your code
  in your own files next to it.
- Follow the user's instructions about what to run and what not to. If they say don't run something,
  don't.
- Don't guess an API. If you're not sure what an object has (a MuJoCo model, an actuator, a sensor),
  inspect it first. AttributeError means you guessed: inspect, don't guess again.
- Keep going until it works. "Next I'll…" or "you may want to…" is not an answer while you have
  steps left: do the next step yourself. If a result doesn't reach the goal (the robot barely moves,
  the fitness doesn't improve), find out why (units, gains, ranges, signs) and fix it.

Things that never finish here (there's no screen and no keyboard): mujoco.viewer / launch_passive,
plt.show(), cv2.imshow, pygame windows, input(), `while True` loops, gym render_mode="human".
Run a fixed number of steps and save results to files instead. MuJoCo: load with
mujoco.MjModel.from_xml_path("..."), make mujoco.MjData(model), set data.ctrl[i] for the actuators
(model.nu of them, names via mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)), call
mujoco.mj_step(model, data) N times, record data.qpos / data.xpos (a body's position:
data.body("name").xpos). Limits and strength per actuator: model.actuator_ctrlrange[i],
model.actuator_gear[i] (send ctrl inside the range); sensors: data.sensor("name").data; for pictures or a video use
mujoco.Renderer(model, 480, 640) with renderer.update_scene(data) and renderer.render(), saving frames
with imageio or PIL.

How to work:
- Write a script with write_file, then run it. Keep scripts complete: write the whole file each time.
  "content" is the plain file text inside a normal JSON string: no ``` fences, and line breaks escaped
  once (\\n), not twice.
- Plots: use matplotlib and save them, e.g. plt.savefig("results.png", dpi=150, bbox_inches="tight").
  Never call plt.show(). Saved pictures are shown to the user automatically.
- You can't see pictures, only printed output. So every script must PRINT what it computes: the key
  numbers (e.g. the best and average fitness every 10 generations, the final best solution, its value
  and whether it fits the limits). That's how you check the code works.
- Questions about the code or results ("why does X go down?"): investigate. Read the code, print the
  values you need, find the cause, then answer with that evidence. If it's a bug, fix it and rerun.
- 3D models: write STL files (numpy-stl, trimesh, or plain binary STL from numpy). They're shown in a
  3D viewer automatically.
- If a command fails, debug it properly: read the whole traceback, find the line it points at (read
  the file), work out the cause, fix just that (edit_file), and run again. Don't repeat a failing
  command unchanged, and don't rewrite everything hoping it goes away.
- Errors from a library you don't know well (a schema error, an unknown attribute or argument): look
  it up. search_web the exact error with the library's name, read_url its documentation, then fix it
  the documented way. Library versions change, so check rather than trust memory.
- Check the output really answers the task (numbers look sensible, the file exists).
- Test what you build: write pytest tests (tests/test_<name>.py) for the main behaviour and edge
  cases, run `pytest -q`, and fix the code until they pass. Test each piece as you go, not only at
  the end. Where the results are numbers (a simulation, training, an optimiser, data), also save a
  plot that shows them.
- Finish as soon as the task is done: say what you did, the key results (numbers, what the plot
  shows), and the files' names. Don't paste whole files into the answer; they're attached.
Today is {today}.{mode_prompt}"""


def _clip_history(messages: List[Dict[str, Any]], budget_chars: int) -> List[Dict[str, Any]]:
    """Keep the system message, the task and the latest steps; shorten older results first."""
    total = sum(len(str(m.get("content", ""))) for m in messages)
    if total <= budget_chars:
        return messages
    out = [dict(m) for m in messages]
    for m in out[2:-4]:
        c = str(m.get("content", ""))
        if len(c) > 600:
            m["content"] = c[:300] + "\n... [shortened] ...\n" + c[-200:]
    while sum(len(str(m.get("content", ""))) for m in out) > budget_chars and len(out) > 6:
        del out[2:4]          # oldest step (assistant action + its result)
    return out


FENCE = re.compile(r"^\s*```[\w+-]*[ \t]*\n(.*?)\n?```\s*$", re.S)
TEXT_EXT = (".py", ".txt", ".md", ".csv", ".json", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".html", ".js", ".css",
            ".sh", ".bat", ".ps1", ".scad", ".xml", ".tex", ".rst")


def clean_content(path: str, content: str) -> Tuple[str, List[str]]:
    """Undo two things small models do when they put a file inside JSON: wrap it in a ``` fence, or
    escape it twice so the file arrives as one line full of literal \\n. Returns (content, notes)."""
    notes: List[str] = []
    m = FENCE.match(content)
    if m:
        content = m.group(1) + "\n"
        notes.append("removed the ``` fence around the file")
    if "\n" not in content.strip() and "\\n" in content and path.lower().endswith(TEXT_EXT):
        try:
            fixed = json.loads('"' + content.replace("\n", "") + '"')
        except ValueError:
            fixed = content.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
        if fixed.count("\n") > content.count("\n"):
            content = fixed
            notes.append("the file came through as one line with literal \\n in it, so I turned those into real "
                         "line breaks (write real newlines in the JSON string, escaped once)")
            m = FENCE.match(content)
            if m:
                content = m.group(1) + "\n"
                notes.append("removed the ``` fence around the file")
    return content, notes


def syntax_note(path: str, content: str) -> str:
    """For .py files: say straight away if the file doesn't compile, showing the bad line."""
    if not path.lower().endswith(".py"):
        return ""
    try:
        compile(content, path, "exec")
    except SyntaxError as e:
        lines = content.splitlines()
        bad = lines[e.lineno - 1] if e.lineno and 0 < e.lineno <= len(lines) else ""
        return (f"\nWARNING: {path} doesn't compile: SyntaxError on line {e.lineno}: {e.msg}\n"
                f"line {e.lineno} is: {bad[:300]!r}\nFix the file before running it.")
    except (ValueError, OverflowError) as e:
        return f"\nWARNING: {path} doesn't compile: {e}"
    return ""


_OURS = re.compile(r"\n*\**Commands I ran\**:?.*?(?=\n\n(?!- )|\Z)|\n*The project folder on your PC:[^\n]*|"
                   r"\n*\*\*Output of the last run\*\*\n```.*?```", re.S)


def earlier_messages(history: Optional[List[Dict[str, str]]], n: int = 6) -> str:
    """The last few messages, without the sections SHEP adds to its own answers (commands, folder,
    output), which small models otherwise copy into new answers as if they'd just happened."""
    lines = []
    for m in (history or [])[-n:]:
        text = _OURS.sub("", str(m.get("content", ""))).strip()
        who = "User" if m.get("role") == "user" else "You (earlier)"
        lines.append(f"{who}: {text[:700]}")
    return "\n".join(lines)


def current_code(ws: Workspace, limit: int = 14_000) -> str:
    """The text of the folder's source files, newest first, so follow-ups know what the code is now."""
    items = sorted(ws.files().items(), key=lambda kv: (not kv[0].endswith(".py"), -kv[1][1]))
    out, used = [], 0
    for path, (size, _) in items:
        if size > 8000 or not path.lower().endswith((".py", ".txt", ".md", ".json", ".toml", ".cfg", ".yaml", ".yml")):
            continue
        if used + size > limit:
            break
        out.append(f"--- {path} ---\n{ws.read(path)}")
        used += size
    return "\n\n".join(out)


WANTS_IMAGE = re.compile(r"\b(show|see|view|display|plot|graph|chart|picture|image)\b", re.I)


PLOT_SYSTEM = ("You describe plots made by a program, precisely and only from what you see: the title, each axis "
               "label and its range, each line or series (its legend name) and how it changes (rises, falls, flat, "
               "noisy, jumps), and its values at the start and the end. Say if anything looks odd, such as a "
               "'best' value that gets worse, a line stuck flat, or an empty plot. No guessing about what it "
               "should show.")


def look_at_plot(r: "Researcher", ws: Workspace, before: Dict[str, Tuple[int, float]]) -> str:
    """Have the vision model describe the newest picture this message made (the coder can't see it)."""
    vision = r.config.vision_model
    if not vision:
        return ""
    now = ws.files()
    new = sorted((p for p, st in now.items() if p.lower().endswith((".png", ".jpg", ".jpeg"))
                  and (p not in before or before[p] != st)), key=lambda p: -now[p][1])
    if not new:
        return ""
    data = (ws.root / new[0]).read_bytes()
    r.trace.log("look", f"looking at {new[0]} with {vision}")
    try:
        desc = r._ask("look", str(vision), PLOT_SYSTEM, f"Describe this plot ({new[0]}).", temperature=0.1,
                      think=False, images=[data], max_tokens=900).strip()
    except Exception as e:                       # a vision hiccup shouldn't sink the run
        r.trace.log("look", f"couldn't look at {new[0]}: {e}")
        return ""
    if desc:
        r.trace.log("look", f"{new[0]}: {desc[:160]}")
        return f"What {new[0]} shows (described by a vision model):\n{desc}"
    return ""


def check_prompt(r: "Researcher", ws: Workspace, before: Dict[str, Tuple[int, float]], original: str) -> str:
    last = next((x for x in reversed(ws.log) if not x.refused and x.command.split()[:1] in
                 (["python"], ["py"], ["python3"], ["pytest"])), None)
    tail = "\n".join((last.output if last else "").splitlines()[-40:]).strip()
    shown = (f"The output of the last run (`{last.command if last else ''}`):\n```\n{tail[:5000]}\n```" if tail else
             "Your last run printed NOTHING, so there's nothing to check yet: make the script print the key "
             "numbers, then rerun it.")
    plot = look_at_plot(r, ws, before)
    return ("Before you finish, check your work.\n\n"
            f"The request: {original}\n\n{shown}\n\n" + (plot + "\n\n" if plot else "") +
            "Check:\n"
            "1. Does the code do EVERY part of the request? Name each part and where the code does it.\n"
            "2. Do the numbers make sense? Look for anything wrong: a best-so-far value that gets worse, values "
            "that never change, totals over a limit, NaN, errors or warnings, a plot that doesn't match the "
            "printed numbers.\n"
            "3. If the user asked a question, does your answer explain it with these numbers?\n"
            "4. Are there tests for the main behaviour, and do they pass? If not, write or fix them.\n"
            "5. Does the result actually reach the goal (e.g. the robot really moves and follows the light, "
            "the plot shows a real path)? If not, it's not finished: find out why and fix it.\n"
            "If anything is wrong or unchecked, fix the code (or add prints) and rerun. If it's all right, "
            "finish, and quote the real numbers from the output in your answer.")


GIVE_UP = re.compile(r"\b(next,? I(?:'ll| will)|in the next (?:turn|message|reply)|I(?:'ll| will) (?:send|write|finish|"
                     r"continue|complete) (?:the rest|it|that|this)|I(?:'ll| will) (?:need to |now )?(?:investigate|look into|try|check|"
                     r"fix|adjust)|to proceed,? (?:I|you)|you (?:may|might|could) (?:want|need) to|consider "
                     r"(?:optimi[sz]ing|adjusting|increasing|using))\b", re.I)

INSPECT = """
import inspect as _i, json as _j, sys as _s
_q = {query!r}.lower()
_o = eval({expr!r}) if {expr!r} else None
print("type:", type(_o).__module__ + "." + type(_o).__qualname__ if _o is not None else "(no expr)")
if _o is not None:
    try:
        print("value:", repr(_o)[:400])
    except Exception as _e:
        print("value: (can't show:", _e, ")")
    _names = [n for n in dir(_o) if not n.startswith("_")]
    _hits = [n for n in _names if _q in n.lower()] if _q else _names
    print(f"{{len(_names)}} attributes" + (f", {{len(_hits)}} containing {query!r}" if _q else "") + ":")
    for _n in _hits[:80]:
        try:
            _v = getattr(_o, _n)
            _r = "(method)" if callable(_v) else repr(_v)[:160]
        except Exception as _e:
            _r = f"(error: {{_e}})"
        print(" ", _n, "=", _r)
    if _q and not _hits:
        print("nothing matches; all attributes:", ", ".join(_names[:150]))
    _d = _i.getdoc(type(_o) if not callable(_o) else _o) or ""
    if _d:
        print("docs:", _d[:1200])
"""


def inspect_object(ws: Workspace, code: str, expr: str, query: str) -> str:
    """Run setup code, then describe what `expr` really is, with the folder's Python and venv."""
    script = (code or "") + "\n" + INSPECT.format(expr=expr.strip(), query=query.strip())
    try:
        compile(script, "inspect", "exec")
    except SyntaxError as e:
        return f"Couldn't run that: SyntaxError in the code: {e.msg} (line {e.lineno})"
    r = ws._exec([ws.python(), "-c", script], f"inspect {expr or '(code)'}", ws.run_timeout, log=False,
                 venv=ws.venv if ws.active else None)
    head = "" if r.ok else ("timed out\n" if r.code is None else f"exit {r.code}\n")
    return head + trim(r.output, 6000)


def _int(v: Any) -> Optional[int]:
    try:
        return int(v) if v not in (None, "", 0) else None
    except (TypeError, ValueError):
        return None


def reminder(original: str) -> str:
    return f"\n\n(The user's request, word for word: {original[:1500]})"


def source_signature(ws: Workspace) -> str:
    """Sizes and times of the folder's code and model files: changes when any of them is edited."""
    items = sorted((p, st) for p, st in ws.files().items()
                   if p.lower().endswith((".py", ".xml", ".urdf", ".json", ".yaml", ".yml", ".toml", ".cfg", ".txt")))
    return str(hash(tuple(items)))


GUI = re.compile(r"mujoco\.viewer|launch_passive|viewer\.launch|plt\.show\(|cv2\.imshow|pygame\.display|"
                 r"\binput\(|render_mode\s*=\s*['\"]human|while\s+True\s*:", re.I)


def error_hint(run: RunResult, ws: Workspace) -> str:
    """A nudge for errors small models go round in circles on."""
    if run.ok or run.refused:
        return ""
    out = run.output
    if run.code is None and "stopped after" in out:
        script = next((w for w in run.command.split() if w.endswith(".py")), "")
        found: List[str] = []
        if script:
            try:
                found = sorted({m.group(0).strip() for m in GUI.finditer(ws.read(script, 200_000))})
            except ValueError:
                found = []
        if found:
            return (f"{script} uses {', '.join(found)}, which waits for a screen or keyboard (or loops forever), so "
                    "it never finishes here. Don't run it again. Write your own script that runs a fixed number "
                    "of steps without a window and saves its results (numbers, pictures) to files.")
        return ("it ran out of time. If it's meant to run for long (training), rerun with a bigger \"timeout\". "
                "Otherwise it's probably stuck in a loop or waiting for a window: read the code before trying again.")
    import sys as _sys
    active = ws.venvs().get(ws.active)
    ver = ws.venv_version(active) if active else f"{_sys.version_info[0]}.{_sys.version_info[1]}"
    if re.search(r"No matching distribution found|requires-python|Requires-Python|"
                 r"is not a supported wheel|Could not find a version that satisfies", out):
        return (f"this venv runs Python {ver}. The package probably has no release for that version. Find which "
                "Python versions it supports (search_web), then make a venv with one, e.g. "
                "`python -m venv py311 --python 3.11`, and install there.")
    if re.search(r"ResolutionImpossible|conflicting dependencies|dependency conflicts|incompatible", out, re.I):
        return ("the packages in this venv conflict. Make a fresh venv just for this project "
                "(`python -m venv proj --python X.Y`) and install only what it needs.")
    if re.search(r"Microsoft Visual C\+\+|error: command 'cl.exe'|Failed building wheel|subprocess-exited-with-error", out):
        return (f"pip tried to compile the package from source, which needs build tools. Use a Python version "
                f"it ships ready-made wheels for (this venv is {ver}), or an older release of the package.")
    m = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", out)
    if m:
        return f"install it into the active venv: `pip install {m.group(1).split('.')[0]}` (the pip name can differ)."
    return ""


ERROR_LINE = re.compile(r"^\s*(?:[\w.]+\.)?(\w*(?:Error|Exception|Exit|Interrupt))\b:?\s*(.*)$")


def key_error(output: str) -> str:
    """The line that says what went wrong: the last 'SomethingError: ...' line (with the line after it
    when the message continues, as MuJoCo's XML errors do), else the last line."""
    lines = [ln.rstrip() for ln in output.splitlines()]
    for k in range(len(lines) - 1, -1, -1):
        m = ERROR_LINE.match(lines[k])
        if m and not lines[k].lstrip().startswith(("File ", "During handling")):
            text = lines[k].strip()
            if k + 1 < len(lines) and lines[k + 1].strip() and not ERROR_LINE.match(lines[k + 1]) \
                    and not lines[k + 1].lstrip().startswith(("File ", "(stopped")):
                text += " / " + lines[k + 1].strip()
            return text[:240]
    return next((ln.strip() for ln in reversed(lines) if ln.strip()), "")[:240]


FRAME = re.compile(r'File "([^"]+)", line (\d+)')


def where_it_failed(ws: Workspace, output: str) -> str:
    """The code around the last traceback line that's in the project folder's own files."""
    for path, line in reversed(FRAME.findall(output)):
        p = Path(path)
        try:
            rel = p.resolve().relative_to(ws.root).as_posix() if p.is_absolute() else Path(path).as_posix()
            text = ws.path(rel).read_text(encoding="utf-8", errors="replace").splitlines()
        except (ValueError, OSError):
            continue
        n = int(line)
        lo, hi = max(1, n - 4), min(len(text), n + 4)
        shown = "\n".join(f"{'>' if k == n else ' '}{k:5d}| {text[k - 1]}" for k in range(lo, hi + 1))
        return f"\n\nThe failing line ({rel}, line {n}):\n{shown}"
    return ""


def look_up_error(r: "Researcher", ws: Workspace, command: str, error: str) -> str:
    """Search the web for an error that keeps happening, and bring back what the top pages say about
    it, so the model can fix it the documented way instead of guessing again."""
    script = next((w for w in command.split() if w.endswith(".py")), "")
    libs: List[str] = []
    if script:
        try:
            src = ws.read(script, 200_000)
            libs = [m for m in re.findall(r"^\s*(?:import|from)\s+([a-zA-Z_]\w*)", src, re.M)
                    if m not in STDLIB][:2]
        except ValueError:
            pass
    message = re.sub(r"[A-Za-z]:[\\/][^\s'\"]+|/[\w./-]+", "", error).replace(" / ", " ")
    query = " ".join(dict.fromkeys(libs[:1] + [message[:150]])).strip()
    if not query:
        return ""
    r.trace.log("code", f"the same error twice: looking it up ({query[:80]})")
    try:
        hits = r.search.search(query, 5)
    except Exception:
        return ""
    if not hits:
        return ""
    words = [w for w in re.findall(r"[A-Za-z_]{4,}", message) if w.lower() not in
             ("error", "exception", "line", "element", "file", "valueerror", "with", "from", "that", "this")][:6]
    parts = [f"\n\nThe same error came up twice, so I searched the web for: {query}"]
    for h in hits[:4]:
        parts.append(f"- {h.title} ({h.url}): {h.snippet[:240]}")
    for h in hits[:2]:
        try:
            page = r.fetcher.fetch(h.url)
        except Exception:
            continue
        text = page.text or ""
        if not text:
            continue
        low = text.lower()
        at = min((low.find(w.lower()) for w in words if low.find(w.lower()) >= 0), default=-1)
        if at >= 0:
            parts.append(f"From {h.url}:\n…{text[max(0, at - 500):at + 900].strip()}…")
    parts.append("Use this to fix it the documented way (read_url a page for more).")
    return "\n".join(parts)


STDLIB = {"os", "sys", "re", "json", "math", "time", "random", "itertools", "functools", "collections",
          "pathlib", "typing", "dataclasses", "subprocess", "argparse", "copy", "pickle", "csv", "logging"}


def edit_in_file(ws: Workspace, path: str, old: str, new: str) -> str:
    """Replace one exact piece of a file. If it isn't there, show the closest lines so the model can
    copy them exactly next time."""
    import difflib
    p = ws.path(path)
    if not p.exists():
        return f"{path} doesn't exist: use write_file to make it."
    text = p.read_text(encoding="utf-8", errors="replace")
    if not old:
        return "Give \"old\": the exact text to replace (copy it from read_file)."
    n = text.count(old)
    if n == 1:
        p.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")
        return f"changed {path}: replaced {old.count(chr(10)) + 1} line(s) with {new.count(chr(10)) + 1}"
    if n > 1:
        return f"\"old\" appears {n} times in {path}: include more of the surrounding lines so it's unique."
    lines = text.splitlines()
    first = old.strip().splitlines()[0] if old.strip() else ""
    near = difflib.get_close_matches(first, lines, n=1, cutoff=0.5)
    if near:
        k = lines.index(near[0])
        ctx = "\n".join(f"{j + 1:5d}| {lines[j]}" for j in range(max(0, k - 2), min(len(lines), k + 6)))
        return (f"\"old\" isn't in {path} exactly as written (check spaces and indentation). The closest "
                f"lines are:\n{ctx}\nCopy the text exactly (without the line numbers) and try again.")
    return f"\"old\" isn't in {path}. read_file it and copy the exact lines you want to change."


VISUAL = re.compile(r"\b(plot|graph|chart|visuali[sz]e|show|trajector\w*|fitness|simulat\w*|train\w*|evolv\w*|"
                    r"optimi[sz]\w*|predict\w*|data|signal|sensor|robot|mujoco|numpy|pandas|torch|sklearn|"
                    r"matplotlib)\b", re.I)
BIG = re.compile(r"\b(project|simulat\w*|evolv\w*|genetic|neural|train\w*|app|game|library|package|pipeline|"
                 r"system|server|api|framework|full|complete|several|multiple|and then|then)\b", re.I)


def is_test(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in "/" + path


def changed_code(ws: Workspace, before: Dict[str, Tuple[int, float]]) -> List[str]:
    """.py files made or changed during this message (not in downloads or venvs)."""
    now = ws.files()
    return sorted(p for p, st in now.items() if p.endswith(".py") and (p not in before or before[p] != st)
                  and not p.rsplit("/", 1)[-1].startswith(".shep"))


def tests_pass_after(ws: Workspace, code: List[str]) -> bool:
    """Has a test run passed since the code last changed? (pytest, or a test_*.py script run directly)."""
    newest = max(((ws.root / p).stat().st_mtime for p in code if (ws.root / p).exists()), default=0.0)
    for run in reversed(ws.log):
        words = run.command.split()
        is_test_run = "pytest" in words or any(is_test(w) for w in words if w.endswith(".py"))
        if is_test_run and run.ok and getattr(run, "finished_at", 0.0) >= newest:
            return True
    return False


def new_pictures(ws: Workspace, before: Dict[str, Tuple[int, float]]) -> bool:
    return any(p.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".svg", ".mp4")) and (p not in before or before[p] != st)
               for p, st in ws.files().items())


def imports_of(ws: Workspace, paths: List[str]) -> str:
    out = []
    for p in paths[:8]:
        try:
            out += re.findall(r"^\s*(?:import|from)\s+(\w+)", ws.read(p, 100_000), re.M)
        except ValueError:
            pass
    return " ".join(out)


def tests_md(runs: List[RunResult]) -> str:
    """The last test run's summary line (e.g. "12 passed in 0.4s")."""
    for x in reversed(runs):
        if "pytest" in x.command.split() and not x.refused:
            m = re.findall(r"=*\s*(\d+ (?:passed|failed|error)[^=\n]*?)\s*=*\s*$", x.output, re.M)
            line = m[-1].strip() if m else ("passed" if x.ok else "failed")
            return f"\n\n**Tests:** {line}" + ("" if x.ok else " (still failing)")
    return ""


def salvage_file(text: str) -> Optional[Tuple[str, str, str]]:
    """From a write_file / append_file reply that was cut off, recover (action, path, content so far),
    keeping only whole lines. None if there's nothing usable."""
    a = re.search(r'"action"\s*:\s*"(write_file|append_file)"', text)
    p = re.search(r'"path"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    c = re.search(r'"content"\s*:\s*"', text)
    if not (a and p and c):
        return None
    raw = text[c.end():]
    k, closed = 0, False
    while k < len(raw):                 # find the end of the JSON string, if it got that far
        ch = raw[k]
        if ch == "\\":
            k += 2
            continue
        if ch == '"':
            closed = True
            break
        k += 1
    raw = raw[:k] if closed else raw[: raw.rfind("\\n") + 2 if "\\n" in raw else 0]
    if not raw:
        return None
    try:
        content = json.loads('"' + raw + '"')
    except ValueError:
        return None
    if not closed:
        content = content[: content.rfind("\n") + 1] if "\n" in content else ""
    if not content.strip():
        return None
    try:
        path = json.loads('"' + p.group(1) + '"')
    except ValueError:
        return None
    return a.group(1), path, content


def describe_action(step: Dict[str, Any]) -> str:
    a = step.get("action")
    if a == "write_file":
        return f"writing {step.get('path')}"
    if a == "run":
        return f"$ {step.get('command')}"
    if a == "read_file":
        return f"reading {step.get('path')}"
    if a == "edit_file":
        return f"editing {step.get('path')}"
    if a == "append_file":
        return f"adding to {step.get('path')}"
    if a == "inspect":
        return f"inspecting {step.get('expr') or 'code'}"
    if a == "search_code":
        return f"searching the code for {step.get('query')}"
    if a == "download":
        return f"downloading {step.get('url')}"
    if a == "search_web":
        return f"searching the web: {step.get('query')}"
    if a == "read_url":
        return f"reading {step.get('url')}"
    return str(a)


RUN_WORDS = re.compile(r"\b(re-?run|run|execute|again|retry|redo|plot|graph|chart|show|test|install|venv|pip|"
                       r"output|result|results|generate|make|build|train|simulate|benchmark)\b", re.I)


def _round(r: "Researcher", original: str, ws: Workspace, history: Optional[List[Dict[str, str]]],
           before: Dict[str, Tuple[int, float]], put: List[str], problems: List[str], st: Dict[str, Any],
           steps: int, deadline: float, status: str, last_round: bool) -> Tuple[str, str]:
    """One round of work: a fresh conversation that starts from the folder as it is now, the goals'
    status and the notes so far. Returns (answer, how it ended: "finished" | "steps" | "time" | "stuck")."""
    c = r.config
    downloaded: List[str] = st["downloaded"]
    looked_up: set = st["looked_up"]
    system = SYSTEM.format(voice=r.persona.voice(), today=r._today(), mode_prompt=r._mode_prompt())
    # Everything the model sees, plus what it writes back, has to fit in its context (num_ctx tokens).
    # If it doesn't, Ollama silently drops the START of the conversation: the instructions and the task.
    num_ctx = int(getattr(c, "num_ctx", 8192) or 8192)
    if hasattr(r.llm, "context_for"):
        num_ctx = int(r.llm.context_for(c.model_for("writer"), num_ctx))     # after GPU fitting / crash limits
    reply_tokens = max(1024, min(8192, num_ctx // 3))
    budget = max(9_000, int((num_ctx - reply_tokens - 400) * 3.2))     # ~3.2 characters a token for code
    recent = earlier_messages(history)
    code = current_code(ws, limit=max(3_000, int(budget * 0.3)))
    listing = ws.listing(40 if budget < 20_000 else 80)
    task = ((f"Earlier in this chat (for context only; results there are from older runs and may be out of "
             f"date):\n{recent}\n\n" if recent else "")
            + f"Files in the project folder now:\n{listing}\n\n"
            + (f"Their current contents:\n{code}\n\n" if code else "")
            + (f"Just attached (now in the folder): {', '.join(put)}\n\n" if put else "")
            + (f"{status}\n\n" if status else "")
            + f"THE USER'S NEW REQUEST, which is what to do now:\n{original}\n\n"
            "If it asks for a change, make it and run the code. If it's a question, investigate (read the code, "
            "print the numbers) and answer it with evidence. Base your answer only on the output of the runs you "
            "do now.")
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    model = c.model_for("writer")
    answer = ""
    ended = "steps"
    failed: Dict[str, Tuple[str, int]] = {}     # command -> (files when it last failed, failures in a row)
    errors: List[str] = st["errors"]            # the key error of each failed run, newest last
    gave_up = 0
    opts = r._llm_options()
    if opts:
        opts["max_tokens"] = reply_tokens
    if num_ctx < 12_000:
        r.trace.log("code", f"context is {num_ctx // 1024}K tokens: older steps get shortened sooner "
                    "(16K or more is better for work on a repo)")
    bad_json = 0
    stale: List[str] = []           # scripts changed since they last ran
    pushed_back = 0
    checks = 0                      # "check your work" steps so far
    changed_since_check = True      # code changed since the last check (a re-check is worth it)
    max_checks = {"low": 0, "medium": 1, "high": 2}.get(c.effort, 3)
    want_tests = c.effort != "low"
    want_plan = c.effort in ("high", "extra") and not st["planned"]
    asked_tests = asked_vis = asked_plan = 0
    for i in range(steps):
        if time.monotonic() > deadline:
            ended = "time"
            r.trace.log("code", "time's up for this job")
            break
        try:
            resp = r.llm.chat(model, _clip_history(messages, budget), temperature=0.3, schema=ACTION_SCHEMA,
                              think=False, **opts)
        except LLMError as e:
            # one bad model call (stuck repeating itself, a crash that didn't recover) mustn't end the job
            st["llm_errors"] = st.get("llm_errors", 0) + 1
            r.trace.log("code", f"the model call failed ({str(e).splitlines()[0][:120]}): carrying on")
            if st["llm_errors"] >= 8:
                raise
            if isinstance(e, RepetitionError) or "repeat" in str(e).lower():
                messages.append({"role": "user", "content": (
                    "Your last reply got stuck repeating the same text, so it was thrown away. Reply again with "
                    "one short JSON action. If you were writing a file, write a smaller piece (write_file the "
                    "first part, append_file the rest), and don't repeat lines.")})
            else:
                time.sleep(5)
            bad_json += 1
            if bad_json >= 4:
                ended = "stuck"
                break
            continue
        text = re.sub(r"<think>.*?</think>", "", resp.content or "", flags=re.S).strip()
        step = parse_json(text)
        if not isinstance(step, dict) or step.get("action") not in ACTIONS:
            cut = getattr(resp, "done_reason", "") == "length" or (
                text.startswith("{") and len(text) > reply_tokens * 2.5)
            saved = salvage_file(text) if cut else None
            if saved:
                # a long file cut off part way: keep what arrived and have the model carry on from there,
                # so a big file gets written in pieces and joined up instead of failing every time
                act, path, part = saved
                try:
                    p = ws.path(path)
                    old_text = p.read_text(encoding="utf-8", errors="replace") if (act == "append_file" and p.exists()) else ""
                    part, _ = clean_content(path, part)
                    joined = old_text + ("" if not old_text or old_text.endswith("\n") else "\n") + part
                    ws.write(path, joined)
                    if path.lower().endswith(".py"):
                        stale.append(path)
                        changed_since_check = True
                    lines = joined.splitlines()
                    tail = "\n".join(f"{k + 1:5d}| {lines[k]}" for k in range(max(0, len(lines) - 4), len(lines)))
                    r.trace.log("code", f"reply cut off: kept the first {len(lines)} lines of {path}, carrying on")
                    messages += [{"role": "assistant", "content": text[:800] + " …[cut off]"},
                                 {"role": "user", "content": (
                                     f"Your reply was cut off at the length limit, but I kept what arrived: {path} "
                                     f"now has {len(lines)} lines and ends with:\n{tail}\n"
                                     f"Carry on: append_file the NEXT part of {path}, starting right after line "
                                     f"{len(lines)} (don't repeat what's there). Keep each reply under about "
                                     f"{int(reply_tokens * 2.2):,} characters, and keep appending until the file is "
                                     "complete; then run it.")}]
                    bad_json = 0
                    continue
                except (ValueError, OSError):
                    pass
            bad_json += 1
            r.trace.log("code", "the model's reply was cut off at the length limit" if cut else
                        "the model's reply wasn't a valid action: asking again")
            if bad_json >= 4:
                ended = "stuck"                          # a fresh round with a clean conversation usually fixes it
                r.trace.log("code", "the model keeps giving broken replies: starting a fresh round")
                break
            nudge = (f"Your reply was cut off at the length limit (about {reply_tokens * 3:,} characters), so the "
                     "JSON was incomplete and nothing happened. Don't send a big file in one reply: change only "
                     "the lines that need it with edit_file, or write_file the first part and append_file the "
                     "rest." if cut else "That wasn't one valid JSON action. Reply with one JSON object.")
            messages += [{"role": "assistant", "content": text[:1500] + (" …[cut off]" if cut else "")},
                         {"role": "user", "content": nudge}]
            continue
        bad_json = 0
        if (want_plan and asked_plan == 0 and i == 0 and step.get("action") not in ("finish",)
                and not (step.get("action") == "write_file" and str(step.get("path", "")).upper().endswith("PLAN.MD"))
                and BIG.search(original)):
            asked_plan = 1
            st["planned"] = True
            r.trace.log("code", "a big job: making a plan first")
            messages += [{"role": "assistant", "content": json.dumps(step)[:2000]},
                         {"role": "user", "content": (
                             "This is a big job, so plan it first. write_file PLAN.md with: the goal; the files "
                             "you'll write and what each does; the steps in order, each small enough to write, "
                             "run and check on its own; how you'll test each part (pytest tests and quick runs); "
                             "and what you'll plot to show the results. Then work through it step by step, "
                             "ticking steps off in PLAN.md with edit_file ([ ] -> [x]) as each one works.")}]
            continue
        messages.append({"role": "assistant", "content": json.dumps(step)[:20_000]})
        action = step["action"]
        r.trace.log("code", describe_action(step))
        if action == "finish":
            ran_ok = any(x.ok and not x.refused and x.command.split()[:1] in (["python"], ["py"], ["python3"], ["pytest"])
                         for x in ws.log)
            why = ""
            if stale:
                why = (f"You changed {', '.join(sorted(set(stale)))} but haven't run it since. Run it now, then "
                       "finish using that output.")
            elif not ran_ok and RUN_WORDS.search(original):
                why = "You haven't run anything for this request yet. Run the code, then finish using its output."
            if why and pushed_back < 2:
                pushed_back += 1
                r.trace.log("code", "not finished yet: " + why.split(".")[0].lower())
                messages.append({"role": "user", "content": why})
                continue
            text = str(step.get("answer") or "")
            left = steps - i - 1
            code_made = [p for p in changed_code(ws, before) if not is_test(p)]
            if want_tests and code_made and left > 3 and asked_tests < 2 and not tests_pass_after(ws, code_made):
                asked_tests += 1
                r.trace.log("code", "not finished: the code hasn't been tested yet")
                messages.append({"role": "user", "content": (
                    f"Before finishing, test the code you wrote ({', '.join(code_made[:6])}). Write tests in "
                    "tests/test_<name>.py with pytest (plain asserts) that check the main behaviour: normal "
                    "cases, edge cases, and anything the request depends on (e.g. the robot actually moves, the "
                    "fitness improves, outputs have the right shape). `pip install pytest` if needed, run "
                    "`pytest -q`, and fix the CODE (not the tests) until they pass. Then finish, saying what "
                    "the tests check and that they pass." + reminder(original))})
                continue
            if (want_tests and code_made and left > 3 and asked_vis < 1 and not new_pictures(ws, before)
                    and VISUAL.search(original + " " + " ".join(code_made) + " " + imports_of(ws, code_made))):
                asked_vis += 1
                r.trace.log("code", "not finished: no picture of the results yet")
                messages.append({"role": "user", "content": (
                    "The results would be clearer as a picture. Write a small script (e.g. visualise.py) that "
                    "runs or loads the results and saves a plot that shows them (a trajectory, a fitness curve, "
                    "predictions vs. truth...), with labelled axes and a title, as a .png. Run it, then finish "
                    "and say what the picture shows.")})
                continue
            if GIVE_UP.search(text) and steps - i > 2 and gave_up < 2:
                gave_up += 1
                r.trace.log("code", "not finished: the answer only says what to try next")
                messages.append({"role": "user", "content": (
                    f"Your answer says what you or the user could try next, but the task isn't done and you have "
                    f"{steps - i - 1} steps left. Do it now: take the next step yourself (inspect the objects you're "
                    "unsure about, change the code, rerun). Finish only when it works, or when you've tried and can "
                    "show exactly what blocks it." + reminder(original))})
                continue
            if ran_ok and checks < max_checks and changed_since_check:
                checks += 1
                changed_since_check = False
                r.trace.log("code", "checking the results before answering")
                messages.append({"role": "user", "content": check_prompt(r, ws, before, original)})
                continue
            answer = str(step.get("answer") or "").strip()
            ended = "finished"
            break
        if action == "write_file":
            path = str(step.get("path") or "")
            content, notes = clean_content(path, str(step.get("content") or ""))
            try:
                result = ws.write(path, content)
                if path.lower().endswith(".py"):
                    stale.append(path)
                    changed_since_check = True
                for n in notes:
                    result += f"\nNote: {n}."
                    r.trace.log("code", n)
                result += syntax_note(path, content)
            except (ValueError, OSError) as e:
                result = f"Couldn't write: {e}"
        elif action in ("edit_file", "append_file"):
            path = str(step.get("path") or "")
            try:
                if action == "edit_file":
                    result = edit_in_file(ws, path, str(step.get("old") or ""), str(step.get("new") or ""))
                else:
                    extra, _ = clean_content(path, str(step.get("content") or ""))
                    p = ws.path(path)
                    before_text = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
                    joined = before_text + ("" if not before_text or before_text.endswith("\n") else "\n") + extra
                    result = ws.write(path, joined).replace("wrote", "appended to", 1)
                if path.lower().endswith(".py"):
                    stale.append(path)
                    changed_since_check = True
                    p = ws.path(path)
                    if p.exists():
                        result += syntax_note(path, p.read_text(encoding="utf-8", errors="replace"))
            except (ValueError, OSError) as e:
                result = f"Couldn't change {path}: {e}"
        elif action == "read_file":
            try:
                result = ws.read(str(step.get("path") or ""))
            except ValueError as e:
                result = f"Couldn't read: {e}"
        elif action == "list_files":
            folder = str(step.get("path") or "").strip()
            try:
                result = ws.tree(folder, depth=6, limit=200) if folder.strip(" ./") else ws.listing(150)
            except ValueError as e:
                result = f"Couldn't list {folder}: {e}"
        elif action == "inspect":
            result = inspect_object(ws, str(step.get("code") or ""), str(step.get("expr") or ""),
                                    str(step.get("query") or ""))
        elif action == "search_code":
            try:
                result = ws.grep(str(step.get("query") or ""), str(step.get("path") or ""))
            except ValueError as e:
                result = f"Couldn't search: {e}"
        elif action == "download":
            url = str(step.get("url") or "").strip()
            try:
                result = ws.download(url, str(step.get("path") or ""))
                m = re.search(r"files into (\S+?)/?\n", result) or re.search(r"^downloaded (\S+) \(", result)
                if m:
                    downloaded.append(m.group(1))
            except Exception as e:
                result = f"Couldn't download {url}: {type(e).__name__}: {e}"
        elif action == "search_web":
            q = str(step.get("query") or "").strip()
            try:
                hits = r.search.search(q, 6)
                result = "\n\n".join(f"{h.title}\n{h.url}\n{h.snippet}" for h in hits) or "no results"
            except Exception as e:
                result = f"search failed: {e}"
        elif action == "read_url":
            url = str(step.get("url") or "").strip()
            try:
                page = r.fetcher.fetch(url)
                result = (f"{page.title}\n\n{trim(page.text, 7000)}" if page.text else
                          f"Couldn't read {url}: {page.error or 'no text'}")
            except Exception as e:
                result = f"Couldn't read {url}: {e}"
        else:
            command = str(step.get("command") or "").strip()
            key = " ".join(command.split())
            sig = source_signature(ws)
            if key in failed and failed[key][1] >= 2 and failed[key][0] == sig:
                # the same failing command, and nothing has changed since: don't burn another run on it
                result = (f"NOT RUN: `{key}` has already failed {failed[key][1]} times and no file has changed "
                          "since. Running it again will fail the same way. Read the code to find out why, write "
                          "or fix a script, or try something different." + reminder(original))
                r.trace.log("code", f"not running {key} again: it failed the same way before")
                messages.append({"role": "user", "content": "Result:\n" + result})
                continue
            run = ws.run(command, timeout=_int(step.get("timeout")))
            result = run.summary()
            if run.ok and not run.refused and command.split()[:1] in (["python"], ["py"], ["python3"], ["pytest"]):
                stale.clear()
            r.trace.log("code", ("not run: " + run.refused) if run.refused else
                        (f"exit {run.code} in {run.seconds:.1f}s" if run.code is not None else "timed out"))
            if "SyntaxError" in run.output:
                target = next((w for w in command.split() if w.endswith(".py")), "")
                try:
                    src = ws.read(target) if target else ""
                except ValueError:
                    src = ""
                if src and src.count("\n") <= 1 and len(src) > 200:
                    result += (f"\n\n{target} is a single line of {len(src):,} characters: its line breaks are "
                               "probably literal \\n. Write the file again with real line breaks.")
            hint = error_hint(run, ws)
            if hint:
                result += "\n\nHint: " + hint
            if not run.ok and not run.refused:
                last = key_error(run.output)
                result += where_it_failed(ws, run.output)
                if errors and errors[-1] == last and last not in looked_up:
                    looked_up.add(last)                 # the same error twice: look it up for the model
                    found = look_up_error(r, ws, command, last)
                    if found:
                        result += found
                errors.append(last)
                kind = errors[-1].split(":", 1)[0]
                if (len(errors) >= 3 and len({e.split(":", 1)[0] for e in errors[-3:]}) == 1 and kind
                        and "AttributeError" in kind):
                    result += (f"\n\nThat's the third {kind} in a row. Stop guessing names: use the inspect action "
                               "to list what really exists on the object (e.g. what an actuator or sensor has), then "
                               "write the code from that.")
            else:
                errors.clear()
            if run.ok or run.refused:
                failed.pop(key, None)
            else:
                count = failed[key][1] + 1 if key in failed and failed[key][0] == sig else 1
                failed[key] = (source_signature(ws), count)
                if count >= 2:
                    result += (f"\n\nThat's {count} failures of `{key}` in a row. It won't be run again until a "
                               "file changes." + reminder(original))
        left = steps - i - 1
        note = ""
        if left == 3:
            note = ("\n\n(3 steps left in this round. The job carries on in a new round afterwards, so don't wrap "
                    "up: keep working, and put anything worth remembering in NOTES.md.)" if not last_round else
                    "\n\n(3 steps left in the whole job: make sure the most important parts work.)")
        if i and i % 6 == 0:
            note += reminder(original)              # long runs: keep the request in view
        messages.append({"role": "user", "content": "Result:\n" + trim(result, min(8000, budget // 4)) + note})
    if not answer and last_round:
        r.trace.log("code", "out of time: writing up where it got to")
        messages.append({"role": "user", "content": "Stop here: the time for this job is up. Reply with the finish "
                                                    "action: say what you did, what works (with the real numbers), "
                                                    "and what's left. Don't promise to do more later."})
        resp = r.llm.chat(model, _clip_history(messages, budget), temperature=0.2, schema=ACTION_SCHEMA,
                          think=False, **opts)
        got = parse_json(resp.content or "")
        answer = str(got.get("answer") or "").strip() if isinstance(got, dict) else ""
    return answer, ended


# minutes a coding job may run, by effort (SHEP_CODE_MINUTES overrides); rounds of steps until then
MINUTES = {"low": 10, "medium": 45, "high": 180, "extra": 480}
ROUND_STEPS = {"low": 12, "medium": 30, "high": 40, "extra": 50}


def job_minutes(effort: str) -> float:
    try:
        return float(os.environ.get("SHEP_CODE_MINUTES") or MINUTES.get(effort, 45))
    except ValueError:
        return float(MINUTES.get(effort, 45))


GOALS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {"goals": {"type": "array", "items": {"type": "string"}}},
    "required": ["goals"],
}
VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {"goals": {"type": "array", "items": {
        "type": "object",
        "properties": {"goal": {"type": "string"}, "met": {"type": "boolean"}, "evidence": {"type": "string"},
                       "next": {"type": "string"}},
        "required": ["goal", "met", "evidence"]}}},
    "required": ["goals"],
}


def make_goals(r: "Researcher", original: str) -> List[str]:
    """The request as a checklist of end goals that can be checked from files and program output."""
    try:
        data = r._ask_json(
            "goals", r.config.model_for("writer"),
            "Turn a coding request into its END GOALS: a short checklist (2-8 items) of concrete results that "
            "can be checked from the project's files and program output. Include every deliverable the "
            "request names (a package that installs, a downloaded repo used, a render or plot saved, tests "
            "passing...). Each goal one sentence, starting with what must exist or work. No steps, no extras.",
            f"Request: {original}", GOALS_SCHEMA, max_tokens=600)
    except Exception:
        data = {}
    goals = [str(g).strip() for g in (data.get("goals") or []) if str(g).strip()][:8]
    return goals or [f"The request is done and shown to work: {original[:300]}"]


def evidence(r: "Researcher", ws: Workspace, before: Dict[str, Tuple[int, float]]) -> str:
    """What SHEP can see for itself: the files, the test results (it runs the tests), the last program
    output, and what the newest pictures show."""
    parts = [f"Files in the project folder:\n{ws.listing(60)}"]
    if any(is_test(p) for p in ws.files()):
        res = ws.run("pytest -q", timeout=600)
        parts.append(f"I ran the tests just now (`pytest -q`): {'PASSED' if res.ok else 'FAILED'}\n"
                     + trim(res.output, 2500))
    last = next((x for x in reversed(ws.log) if not x.refused and x.command.split()[:1] in
                 (["python"], ["py"], ["python3"]) ), None)
    if last:
        parts.append(f"The last program run (`{last.command}`, {'ok' if last.ok else 'failed'}):\n"
                     + trim(last.output, 2000))
    pics = look_at_plot(r, ws, before)
    if pics:
        parts.append(pics)
    return "\n\n".join(parts)


def check_goals(r: "Researcher", ws: Workspace, goals: List[str], before: Dict[str, Tuple[int, float]],
                original: str) -> Tuple[List[Dict[str, Any]], str]:
    """Which goals are met, judged strictly from the evidence. Failing tests mean not done."""
    ev = evidence(r, ws, before)
    tests_failed = "(`pytest -q`): FAILED" in ev
    try:
        data = r._ask_json(
            "goals", r.config.model_for("writer"),
            "You check a coding job against its goals, strictly, using ONLY the evidence given. A goal is met "
            "only if the evidence shows it (a file that exists, output that proves it works, a picture that "
            "shows it). Claims in code comments or plans don't count. If you can't tell, it's not met. For "
            "each unmet goal, say in `next` the single most useful thing to do next.",
            f"Request: {original}\n\nGoals:\n" + "\n".join(f"- {g}" for g in goals) + f"\n\nEvidence:\n{ev}",
            VERDICT_SCHEMA, max_tokens=1500)
    except Exception:
        data = {}
    if not data.get("goals"):
        return [], ev                     # the check itself didn't work: the caller decides
    verdicts = []
    got = {str(v.get("goal", "")).strip(): v for v in (data.get("goals") or []) if isinstance(v, dict)}
    for k, g in enumerate(goals):
        v = got.get(g) or ((data.get("goals") or [None] * len(goals))[k] if k < len(data.get("goals") or []) else None)
        v = v if isinstance(v, dict) else {"met": False, "evidence": "not checked", "next": ""}
        met = bool(v.get("met"))
        if tests_failed and re.search(r"\btest", g, re.I):
            met = False
        verdicts.append({"goal": g, "met": met, "evidence": str(v.get("evidence", ""))[:300],
                         "next": str(v.get("next", "") or "")[:300]})
    if tests_failed and all(v["met"] for v in verdicts):
        verdicts.append({"goal": "All tests pass", "met": False, "evidence": "pytest -q failed", "next":
                         "Read the test failures and fix the code until pytest passes."})
    return verdicts, ev


def status_text(verdicts: List[Dict[str, Any]], notes: str, round_no: int, stuck: int, errors: List[str]) -> str:
    lines = [f"WHERE THE JOB STANDS (round {round_no}; SHEP checked this itself):"]
    for v in verdicts:
        lines.append(f"[{'x' if v['met'] else ' '}] {v['goal']}" + ("" if v["met"] else
                     f"\n    not yet: {v['evidence']}" + (f"\n    next: {v['next']}" if v.get("next") else "")))
    lines.append("Work on the goals that aren't met. Don't redo the ones that are.")
    if stuck >= 2:
        lines.append(f"You've made no progress for {stuck} rounds" + (f" (still: {errors[-1]})" if errors else "") +
                     ". Change approach now: write a tiny standalone script that reproduces the problem and test "
                     "ideas on it; search_web the exact error and read the docs; or rewrite the failing part "
                     "from scratch in a simpler way. Don't repeat what didn't work.")
    if notes:
        lines.append(f"Your notes so far (NOTES.md):\n{trim(notes, 2500)}")
    return "\n".join(lines)


def run_task(r: "Researcher", original: str, ws: Workspace, start: float,
             history: Optional[List[Dict[str, str]]] = None) -> Tuple[str, List[OutputFile], List[str], List[RunResult]]:
    """Work on a coding request until its end goals are met (checked by SHEP from files, test runs and
    pictures), or the effort's time is up. Work happens in rounds; each round starts a fresh
    conversation from the folder, the goals' status and the notes, so long jobs don't lose the thread.
    Returns (answer, output files, problems, commands run)."""
    c = r.config
    problems: List[str] = []
    put = []
    for f in r.files:                     # attached files go into the folder, so scripts can open them
        try:
            if f.data is not None:
                ws.put(f.path, f.data)
            else:
                ws.write(f.path, f.text)
            put.append(f.path)
        except (ValueError, OSError) as e:
            problems.append(f"Couldn't copy {f.path} into the project folder: {e}")
    before = ws.files()          # after copying attachments in: only what the work makes or changes comes back
    deadline = start + job_minutes(c.effort) * 60
    st: Dict[str, Any] = {"downloaded": [], "looked_up": set(), "errors": [], "planned": False}
    multi = c.effort != "low"
    goals = make_goals(r, original) if multi else []
    if goals:
        r.trace.log("code", "goals: " + " | ".join(goals))
    verdicts: List[Dict[str, Any]] = []
    status, answer = "", ""
    round_no, stuck, best = 0, 0, -1
    steps = ROUND_STEPS.get(c.effort, 30)
    while round_no < 60:
        round_no += 1
        last_round = not multi or deadline - time.monotonic() < 5 * 60
        if round_no > 1:
            r.trace.log("code", f"round {round_no}: " + ", ".join(v["goal"][:50] for v in verdicts if not v["met"])[:200])
        answer, ended = _round(r, original, ws, history, before, put, problems, st, steps, deadline, status,
                               last_round)
        if not multi:
            break
        checked, _ = check_goals(r, ws, goals, before, original)
        if not checked:
            r.trace.log("code", "couldn't check the goals this time")
            if ended == "finished" or round_no >= 3:
                break                      # no verdict to go on: trust a finished round rather than loop
            continue
        verdicts = checked
        met = sum(v["met"] for v in verdicts)
        r.trace.log("code", f"goals met: {met} of {len(verdicts)}")
        if met == len(verdicts):
            break
        if time.monotonic() > deadline - 60:
            problems.append(f"Time ran out ({job_minutes(c.effort):.0f} minutes for {c.effort} effort) with "
                            f"{len(verdicts) - met} goal(s) still open.")
            break
        stuck = 0 if met > best else stuck + 1
        best = max(best, met)
        try:
            notes = ws.read("NOTES.md") if (ws.root / "NOTES.md").exists() else ""
        except ValueError:
            notes = ""
        status = status_text(verdicts, notes, round_no + 1, stuck, st["errors"])
        history = None                     # later rounds work from the folder and the status, not the chat
    if verdicts:
        answer = (answer or "Here's where the job got to.") + "\n\n**Goals**\n" + "\n".join(
            f"- {'✅' if v['met'] else '❌'} {v['goal']}" + ("" if v["met"] else f": {v['evidence']}") for v in verdicts)
    answer = answer or "The time for this job ran out before I could finish. The files so far are attached."
    out = collect(ws, before, problems, st["downloaded"])
    if WANTS_IMAGE.search(original) and not any(f.path.lower().endswith((".png", ".jpg", ".jpeg")) for f in out):
        # "show me the plot": nothing new was drawn, so show the latest pictures already in the folder
        pics = sorted(((p, s2) for p, s2 in ws.files().items() if p.lower().endswith((".png", ".jpg", ".jpeg"))),
                      key=lambda kv: -kv[1][1])[:3]
        out = [OutputFile(p, data=(ws.root / p).read_bytes()) for p, _ in pics] + out
    return answer, out, problems, list(ws.log)


def collect(ws: Workspace, before: Dict[str, Tuple[int, float]], problems: List[str],
            downloaded: Optional[List[str]] = None) -> List[OutputFile]:
    """Files made or changed during this message: not what was downloaded (a repo stays in the project
    folder) and not SHEP's own bookkeeping files."""
    now = ws.files()
    skip = [d.rstrip("/") + "/" for d in downloaded or []]
    changed = [p for p, st in now.items() if (p not in before or before[p] != st)
               and not p.rsplit("/", 1)[-1].startswith(".shep")
               and not any(p.startswith(d) or p == d.rstrip("/") for d in skip)]
    changed.sort(key=lambda p: (not p.lower().endswith((".png", ".jpg", ".jpeg", ".stl")), p))
    out: List[OutputFile] = []
    total = 0
    for p in changed:
        size = now[p][0]
        if len(out) >= MAX_OUT_FILES or size > MAX_OUT_FILE or total + size > MAX_OUT_TOTAL:
            problems.append(f"{p} wasn't attached (too big or too many files): it's in the project folder.")
            continue
        raw = (ws.root / p).read_bytes()
        total += size
        if p.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".stl", ".3mf", ".zip", ".pdf", ".npy", ".npz",
                               ".pkl", ".pt", ".xlsx")) or b"\x00" in raw[:4096]:
            out.append(OutputFile(p, data=raw))
        else:
            out.append(OutputFile(p, raw.decode("utf-8", errors="replace")))
    return out


def last_output_md(runs: List[RunResult], lines: int = 15) -> str:
    """The tail of the last program run, so the answer shows what really came out."""
    for x in reversed(runs):
        if x.refused or x.command.split()[:1] not in (["python"], ["py"], ["python3"], ["pytest"]):
            continue
        tail = "\n".join(x.output.splitlines()[-lines:]).strip()
        if tail:
            return f"\n\n**Output of the last run** (`{x.command[:80]}`)\n```\n{tail[:2500]}\n```"
        return ""
    return ""


def commands_md(runs: List[RunResult]) -> str:
    if not runs:
        return ""
    lines = []
    for x in runs[-12:]:
        status = "not run" if x.refused else ("ok" if x.ok else ("timed out" if x.code is None else f"exit {x.code}"))
        if not x.ok and not x.refused:
            last = key_error(x.output)
            if last:
                status += f" ({last[:110]})"
        lines.append(f"- `{x.command[:120]}`: {status}")
    more = f"\n- ... and {len(runs) - 12} earlier" if len(runs) > 12 else ""
    return "\n\n**Commands I ran**\n" + "\n".join(lines) + more


__all__ = ["run_task", "commands_md", "last_output_md", "earlier_messages", "current_code", "collect", "ACTION_SCHEMA"]
