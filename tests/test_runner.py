"""Running code: the project folder, allowed commands, and the write-run-fix loop (real subprocesses)."""
import json
import os
import sys

import pytest

from ponder import Config
from ponder.llm import ChatResponse
from ponder.runner import Workspace, clean_workspaces
from ponder.service import Assistant

from test_pipeline import FakeFetcher, FakeLLM, FakeSearch


def test_commands_allowed_and_refused(tmp_path):
    w = Workspace(tmp_path / "ws")
    w.write("hello.py", "import sys\nprint('hi', sys.argv[1:])\n")
    r = w.run("python hello.py a b")
    assert r.ok and "hi ['a', 'b']" in r.output
    assert w.run('python -c "import os; print(1+1)"').output == "2"
    for cmd, why in [("ls", "only python"), ("python hello.py && del x", "one plain command"),
                     ("python hello.py > out.txt", "one plain command"), ("python ../escape.py", "outside"),
                     ("python C:/Windows/x.py", "inside the project"), ("pip install --user numpy", "venv"),
                     ("pip config set x y", "pip commands allowed"), ("python", "needs a script")]:
        got = w.run(cmd)
        assert not got.ok and why in got.refused, (cmd, got.refused)
    with pytest.raises(ValueError):
        w.write("../x.py", "")
    with pytest.raises(ValueError):
        w.write(".venv/lib/x.py", "")


def test_venvs_are_isolated_named_and_switchable(tmp_path):
    w = Workspace(tmp_path / "ws")
    assert w.run("python -m venv .venv").ok and w.venv_python().exists()
    r = w.run('python -c "import sys; print(sys.prefix)"')
    assert r.ok and r.output.endswith(".venv")
    assert "No module named 'numpy'" in w.run('python -c "import numpy"').output     # isolated from SHEP's packages
    assert w.run("pip list").ok
    r = w.run("python -m venv sci --system-site-packages")
    assert r.ok and "sci" in r.output and w.active == "sci"
    assert w.run('python -c "import numpy, sys; print(sys.prefix)"').output.endswith("sci")
    assert w.run("use .venv").ok and w.active == ".venv"
    assert w.run('sci/bin/python -c "import numpy; print(42)"' if os.name != "nt" else
                 'sci/Scripts/python -c "import numpy; print(42)"').output == "42"
    again = w.run("python -m venv sci")
    assert again.ok and "already exists" in again.output and w.active == "sci"
    v = f"{sys.version_info[0]}.{sys.version_info[1]}"
    assert w.run(f"python{v} -c \"print('ok')\"").output == "ok"
    listing = w.listing()
    assert "* sci" in listing and "  .venv" in listing and v in listing
    assert ".venv/" not in listing.split("Venvs")[0]                  # venv files aren't listed as project files
    assert not w.run("python -m venv a b").ok and not w.run("python -m venv x --foo").ok
    assert not w.run("../other/bin/python x.py").ok
    assert "--clear" in w.run(f"python -m venv sci --python 2.7").output or not w.run("python -m venv sci --python 2.7").ok


def test_a_missing_python_version_is_fetched_with_uv(tmp_path, monkeypatch):
    import ponder.runner as R
    calls = []
    monkeypatch.setattr(R, "python_versions", lambda: {"3.12": sys.executable})
    monkeypatch.setattr(R, "find_uv", lambda install=False: "/fake/uv")
    w = Workspace(tmp_path / "ws")

    def fake_exec(argv, shown, timeout, log=True, venv=None):
        calls.append(argv)
        (tmp_path / "ws" / "tf311").mkdir()
        (tmp_path / "ws" / "tf311" / "pyvenv.cfg").write_text("version = 3.11.9\n")
        return R.RunResult(shown, True, 0, "", 0.1)
    monkeypatch.setattr(w, "_exec", fake_exec)
    r = w.run("python -m venv tf311 --python 3.11")
    assert calls == [["/fake/uv", "venv", "--seed", "--python", "3.11", str(tmp_path / "ws" / "tf311")]]
    assert r.ok and "fetched by uv" in r.output and w.active == "tf311"


def test_secrets_are_kept_out_and_timeouts_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "s3cret")
    monkeypatch.setenv("SHEP_THINGIVERSE_TOKEN", "t0ken")
    w = Workspace(tmp_path / "ws", run_timeout=1.5)
    r = w.run('python -c "import os; print(os.environ.get(\'MY_API_KEY\'), os.environ.get(\'MPLBACKEND\'))"')
    assert r.output == "None Agg"
    w.write("slow.py", "import time\nprint('start', flush=True)\ntime.sleep(30)\n")
    r = w.run("python slow.py")
    assert r.code is None and "start" in r.output and "stopped after" in r.output


def test_old_workspaces_are_cleaned(tmp_path):
    import os
    import time
    old, new = tmp_path / "old", tmp_path / "new"
    for d in (old, new):
        d.mkdir()
        (d / "a.py").write_text("x")
    t = time.time() - 40 * 86400
    for p in (old, old / "a.py"):
        os.utime(p, (t, t))
    assert clean_workspaces(tmp_path, 30) == ["old"] and new.exists() and not old.exists()


PLOT = """import matplotlib.pyplot as plt
import numpy as np
x = np.linspace(0, 6.28, 50)
plt.plot(x, np.sin(x))
plt.savefig("sine.png")
print("peak", round(float(np.sin(x).max()), 2))
"""


class CoderLLM(FakeLLM):
    """Writes a broken script, sees the error, fixes it, runs it, finishes."""

    def __init__(self):
        super().__init__(mode="direct")
        self.steps = []

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        system = messages[0]["content"]
        if "Reply with ONE JSON object per turn" not in system:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        last = messages[-1]["content"]
        self.steps.append(last)
        n = len([m for m in messages if m["role"] == "assistant"])
        script = [
            {"action": "write_file", "path": "plot.py", "content": PLOT.replace("np.sin(x).max()", "np.sinn(x).max()")},
            {"action": "run", "command": "python plot.py"},
            {"action": "write_file", "path": "plot.py", "content": PLOT},
            {"action": "run", "command": "python plot.py"},
            {"action": "finish", "answer": "I plotted sin(x): the peak is 1.0. See `sine.png`."},
        ]
        if n == 2:
            assert "AttributeError" in last and "sinn" in last        # it sees the traceback
        if n == 4:
            assert "peak 1.0" in last
        return ChatResponse(json.dumps(script[min(n, 4)]))


def test_coding_mode_writes_runs_fixes_and_returns_the_plot(tmp_path):
    llm = CoderLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    events = []
    res = a.ask("plot sin(x) from 0 to 2 pi and tell me the peak", mode="code", workspace=tmp_path / "ws",
                on_event=lambda s, m, d: events.append((s, m)))
    paths = [f.path for f in res.files]
    assert paths[0] == "sine.png" and "plot.py" in paths
    png = res.files[0].data
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert res.answer.startswith("I plotted sin(x)") and "`python plot.py`: exit 1" in res.answer
    assert "`python plot.py`: ok" in res.answer and str(tmp_path / "ws") in res.answer
    assert ("code", "$ python plot.py") in events
    # a follow-up in the same folder only returns what changed
    llm2 = CoderLLM()
    res2 = Assistant(Config(), llm=llm2, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "run it again", mode="code", workspace=tmp_path / "ws")
    assert "plot.py" in llm2.steps[0] and "sine.png" in llm2.steps[0]     # it sees the folder's files


def test_routing():
    from ponder.agent import Researcher
    from ponder.modes import load_modes
    modes = load_modes()
    code = Researcher(Config(), llm=FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher(), mode=modes.get("code"))
    chat = Researcher(Config(), llm=FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher(), mode=modes.get("chat"))
    assert code._wants_run("make a venv and install requests")
    assert code._wants_run("plot the attached csv")
    assert not code._wants_run("explain what a decorator is")
    assert chat._wants_run("run this python script") and chat._wants_run("plot a graph of y = x^2")
    assert not chat._wants_run("what time does the race run on sunday?")


def test_run_code_can_be_turned_off(monkeypatch):
    from ponder.agent import Researcher
    from ponder.modes import load_modes
    monkeypatch.setenv("SHEP_RUN_CODE", "0")
    r = Researcher(Config(), llm=FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher(), mode=load_modes().get("code"))
    assert not r._wants_run("run this script")


class EscapingLLM(CoderLLM):
    """Sends the script fenced and double-escaped, as small models do: one line full of literal \\n."""

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        n = len([m for m in messages if m["role"] == "assistant"])
        self.steps.append(messages[-1]["content"])
        if n == 0:
            mangled = json.dumps("```python\n" + PLOT + "```")[1:-1]
            return ChatResponse(json.dumps({"action": "write_file", "path": "plot.py", "content": mangled}))
        if n == 1:
            return ChatResponse(json.dumps({"action": "run", "command": "python plot.py"}))
        return ChatResponse(json.dumps({"action": "finish", "answer": "Done."}))


def test_double_escaped_and_fenced_files_are_repaired(tmp_path):
    llm = EscapingLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "plot sin x", mode="code", workspace=tmp_path / "ws")
    assert "literal" in llm.steps[1] and "doesn't compile" not in llm.steps[1]
    assert "peak 1.0" in llm.steps[2]
    assert [f.path for f in res.files][:1] == ["sine.png"] and "`python plot.py`: ok" in res.answer


def test_syntax_errors_are_reported_on_write_and_in_the_summary(tmp_path):
    from ponder.coder import commands_md, syntax_note
    assert "SyntaxError on line 2" in syntax_note("a.py", "x = 1\nif x\n")
    assert syntax_note("a.txt", "if x") == "" and syntax_note("a.py", "x = 1\n") == ""
    w = Workspace(tmp_path / "ws")
    w.write("bad.py", "x = (\n")
    w.run("python bad.py")
    assert "exit 1 (SyntaxError" in commands_md(w.log)


class LazyLLM(CoderLLM):
    """Follow-up: edits the script, then tries to finish without running it (copying old results)."""

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        self.steps.append(messages[-1]["content"])
        acts = [m for m in messages if m["role"] == "assistant"]
        if not acts:
            return ChatResponse(json.dumps({"action": "write_file", "path": "plot.py",
                                            "content": PLOT.replace("50)", "500)")}))
        last = messages[-1]["content"]
        if "haven't run it since" in last:
            return ChatResponse(json.dumps({"action": "run", "command": "python plot.py"}))
        return ChatResponse(json.dumps({"action": "finish", "answer": "Done: peak 1.0 with 500 points."}))


def test_follow_up_sees_current_code_not_old_answers_and_must_run(tmp_path):
    ws = tmp_path / "ws"
    Assistant(Config(), llm=CoderLLM(), search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "plot sin(x)", mode="code", workspace=ws)
    history = [{"role": "user", "content": "plot sin(x)"},
               {"role": "assistant", "content": "I plotted sin(x): the peak is 1.0.\n\n**Commands I ran**\n"
                "- `python plot.py`: ok\n\nThe project folder on your PC: `C:/x`"}]
    llm = LazyLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "use 500 points and rerun", history=history, mode="code", workspace=ws)
    first = llm.steps[0]
    assert "--- plot.py ---" in first and "np.linspace(0, 6.28, 50)" in first        # it sees the code as it is
    assert "Commands I ran" not in first and "project folder on your PC" not in first
    assert first.rstrip().endswith("only on the output of the runs you do now.") and "use 500 points" in first
    assert any("haven't run it since" in s for s in llm.steps)                       # pushed back once
    assert "`python plot.py`: ok" in res.answer and "**Output of the last run**" in res.answer
    assert "peak 1.0" in res.answer.split("**Output of the last run**")[1]
    assert [f.path for f in res.files][:1] == ["sine.png"]


def test_show_me_the_plot_returns_the_latest_picture(tmp_path):
    ws = tmp_path / "ws"
    Assistant(Config(), llm=CoderLLM(), search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "plot sin(x)", mode="code", workspace=ws)

    class Shower(CoderLLM):
        def chat(self, model, messages, **kw):
            if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
                return super().chat(model, messages, **kw)
            return ChatResponse(json.dumps({"action": "read_file", "path": "plot.py"} if len(messages) < 3 else
                                           {"action": "finish", "answer": "Here it is."}))
    res = Assistant(Config(), llm=Shower(), search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "show me the plot", mode="code", workspace=ws)
    assert [f.path for f in res.files] == ["sine.png"]


def test_coding_follow_ups_stay_in_the_project(tmp_path):
    from ponder.agent import Researcher
    from ponder.modes import load_modes
    ws = tmp_path / "ws"
    code = load_modes().get("code")
    r = Researcher(Config(), llm=FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher(), mode=code, workspace=ws)
    assert not r._wants_run("explain list comprehensions")          # nothing in the folder yet
    assert r._wants_run("have a larger genotype and rerun")
    ws.mkdir()
    (ws / ".venv").mkdir()
    assert not r._wants_run("explain list comprehensions")          # a venv alone isn't a project
    (ws / "knapsack_ga.py").write_text("print(1)")
    assert r._wants_run("Have a larger genotype")                   # the folder has code: keep working there


GA_BUGGY = """import random
random.seed(1)
best = [10 - g * 0.5 + random.random() for g in range(10)]   # no elitism: the best gets worse
for g in range(0, 10, 3):
    print(f"gen {g}: best {best[g]:.2f}")
"""
GA_FIXED = GA_BUGGY.replace("10 - g * 0.5", "5 + g * 0.5")


class CheckingLLM(CoderLLM):
    """Writes a GA whose best fitness falls, is asked to check, spots it, fixes it."""

    def __init__(self):
        super().__init__()
        self.looked = []

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        system = messages[0]["content"]
        if "You describe plots" in system:
            self.looked.append(model)
            return ChatResponse("A line falling from 10 to 5: the best fitness gets worse.")
        if "Reply with ONE JSON object per turn" not in system:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        last = messages[-1]["content"]
        self.steps.append(last)
        if "Before you finish, check your work." in last:
            assert "gen 9: best" in last and "best-so-far value that gets worse" in last
            return ChatResponse(json.dumps({"action": "write_file", "path": "ga.py", "content": GA_FIXED}))
        if last.startswith("Result:\nwrote ga.py") and "5 + g" not in json.dumps(messages[-2]):
            return ChatResponse(json.dumps({"action": "run", "command": "python ga.py"}))
        if last.startswith("Result:\nwrote ga.py"):
            return ChatResponse(json.dumps({"action": "run", "command": "python ga.py"}))
        if last.startswith("Result:\n$ python ga.py"):
            return ChatResponse(json.dumps({"action": "finish", "answer": "Done: the best fitness rises to 9.5."}))
        return ChatResponse(json.dumps({"action": "write_file", "path": "ga.py", "content": GA_BUGGY}))


def test_it_checks_the_output_before_answering_and_fixes_what_is_wrong(tmp_path):
    llm = CheckingLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "write a GA and run it", mode="code", effort="medium", workspace=tmp_path / "ws")
    assert sum("Before you finish, check your work." in s for s in llm.steps) == 1
    out = res.answer.split("**Output of the last run**")[1]
    assert "gen 9: best 9." in out                                   # the fixed version is what's reported
    assert (tmp_path / "ws" / "ga.py").read_text() == GA_FIXED


def test_check_prompt_asks_for_prints_and_describes_the_plot(tmp_path):
    from ponder.agent import Researcher
    from ponder.coder import check_prompt
    ws = Workspace(tmp_path / "ws")
    before = ws.files()
    ws.write("quiet.py", "x = 1\n")
    ws.run("python quiet.py")
    llm = CheckingLLM()
    cfg = Config(vision_model="qwen3-vl:8b")
    r = Researcher(cfg, llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    from ponder.scratchpad import Trace
    r.trace = Trace(None)
    assert "printed NOTHING" in check_prompt(r, ws, before, "do it")
    ws.write("p.py", PLOT)
    ws.run("python p.py")
    text = check_prompt(r, ws, before, "plot it")
    assert llm.looked == ["qwen3-vl:8b"] and "the best fitness gets worse" in text and "peak 1.0" in text


def test_downloading_a_github_repo_unpacks_it(tmp_path, monkeypatch):
    import io
    import zipfile
    import ponder.models_online as MO
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("OpenEduBot-main/README.md", "# OpenEduBot")
        z.writestr("OpenEduBot-main/sim/robot.xml", "<mujoco/>")
        z.writestr("OpenEduBot-main/../../evil.py", "boom")
    got = []
    monkeypatch.setattr(MO, "_get", lambda url, *a, **k: (got.append(url), buf.getvalue())[1])
    w = Workspace(tmp_path / "ws")
    msg = w.download("https://github.com/shepai/OpenEduBot")
    assert got == ["https://codeload.github.com/shepai/OpenEduBot/zip/HEAD"]
    assert "2 files" in msg and (tmp_path / "ws" / "OpenEduBot" / "sim" / "robot.xml").exists()
    assert not (tmp_path / "evil.py").exists() and not (tmp_path / "ws" / "evil.py").exists()
    monkeypatch.setattr(MO, "_get", lambda url, *a, **k: b"a,b\n1,2\n")
    assert "downloaded data.csv" in w.download("https://example.com/data.csv")


def test_error_hints():
    from ponder.coder import error_hint
    from ponder.runner import RunResult
    w = None

    class W:
        def venvs(self):
            return {}
        active = ""

        def venv_version(self, d):
            return ""
    hint = error_hint(RunResult("pip install tensorflow==2.13.0", False, 1,
                                "ERROR: No matching distribution found for tensorflow==2.13.0", 1.0), W())
    assert "--python 3.11" in hint and "search_web" in hint
    assert "fresh venv" in error_hint(RunResult("pip install x", False, 1, "ResolutionImpossible", 1.0), W())
    assert "pip install cv2" in error_hint(RunResult("python a.py", False, 1,
                                                     "ModuleNotFoundError: No module named 'cv2'", 1.0), W())
    assert error_hint(RunResult("python a.py", True, 0, "ok", 1.0), W()) == ""


def test_python_versions_from_the_windows_launcher(monkeypatch):
    import subprocess
    import ponder.runner as R
    out = (" -V:3.12 *        C:\\Users\\d\\AppData\\Local\\Programs\\Python\\Python312\\python.exe\n"
           " -V:3.11          C:\\Program Files\\Python311\\python.exe\n"
           " -3.9-64          C:\\Python39\\python.exe\n")
    monkeypatch.setattr(R, "_VERSIONS", None)
    monkeypatch.setattr(R.os, "name", "nt")
    monkeypatch.setattr(R.shutil, "which", lambda name: "C:/py.exe" if name == "py" else None)
    monkeypatch.setattr(R, "find_uv", lambda install=False: "")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out.encode(), b""))
    try:
        v = R.python_versions()
    finally:
        R._VERSIONS = None
    assert v["3.11"] == "C:\\Program Files\\Python311\\python.exe" and v["3.9"].endswith("Python39\\python.exe")
    assert "3.12" in v


class StubbornLLM(CoderLLM):
    """Keeps running a broken example, like a small model does, until it's refused."""

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        last = messages[-1]["content"]
        self.steps.append(last)
        if "NOT RUN:" in last:
            return ChatResponse(json.dumps({"action": "read_file", "path": "repo/example.py"}))
        if last.startswith("Result:\nimport sys"):
            return ChatResponse(json.dumps({"action": "finish", "answer": "The example is broken: it exits 3."}))
        return ChatResponse(json.dumps({"action": "run", "command": "python repo/example.py"}))


def test_a_failing_command_is_not_rerun_until_something_changes(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.write("repo/example.py", "import sys\nsys.exit(3)\n")
    llm = StubbornLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "explain why the example fails", mode="code", workspace=tmp_path / "ws")
    runs = [s for s in llm.steps if s.startswith("Result:\n$ python repo/example.py")]
    assert len(runs) == 2                                    # then it's refused
    refused = next(s for s in llm.steps if "NOT RUN:" in s)
    assert "explain why the example fails" in refused          # the request is put back in view
    assert res.answer.startswith("The example is broken")


def test_timeouts_explain_windows_and_endless_loops(tmp_path):
    from ponder.coder import error_hint
    w = Workspace(tmp_path / "ws", run_timeout=1.0)
    w.write("demo.py", "import time\nwhile True:\n    time.sleep(0.1)\n")
    r = w.run("python demo.py")
    assert r.code is None
    hint = error_hint(r, w)
    assert "while True:" in hint and "Write your own script" in hint
    w.write("train.py", "import time\ntime.sleep(5)\n")
    r = w.run("python train.py")
    assert "bigger \"timeout\"" in error_hint(r, w)
    r = w.run("python train.py", timeout=20)                 # a longer limit for this one run
    assert r.ok and w.run_timeout == 1.0


def test_downloads_come_with_an_overview_and_code_can_be_searched(tmp_path, monkeypatch):
    import io
    import zipfile
    import ponder.models_online as MO
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("OpenEduBot-main/README.md", "# OpenEduBot\nA two-wheeled robot.")
        z.writestr("OpenEduBot-main/main/Mujoco_Simulation/robot.xml",
                   "<mujoco><actuator><motor name='left' joint='l'/><motor name='right' joint='r'/></actuator></mujoco>")
        z.writestr("OpenEduBot-main/main/Mujoco_Simulation/example.py",
                   "import mujoco.viewer\nwith mujoco.viewer.launch_passive(m, d) as v:\n    while True:\n        pass\n")
    monkeypatch.setattr(MO, "_get", lambda url, *a, **k: buf.getvalue())
    w = Workspace(tmp_path / "ws")
    msg = w.download("https://github.com/shepai/OpenEduBot")
    assert "A two-wheeled robot." in msg and "Model and mesh files: main/Mujoco_Simulation/robot.xml" in msg
    assert "example.py  (opens a viewer window, loops forever: won't finish here)" in msg
    assert "Mujoco_Simulation/" in msg
    found = w.grep("motor", "OpenEduBot")
    assert found.count("robot.xml:1:") == 1
    assert "robot.xml" in w.tree("OpenEduBot/main")


def test_the_loop_fits_its_context_with_room_to_reply(tmp_path):
    ws = Workspace(tmp_path / "ws")
    for k in range(12):
        ws.write(f"big{k}.py", "x = 1  # " + "pad " * 1500 + "\n")      # lots of code already there
    sizes, budgets = [], []

    class Measuring(CoderLLM):
        def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
            if "Reply with ONE JSON object per turn" in messages[0]["content"]:
                sizes.append(sum(len(m["content"]) for m in messages))
                budgets.append(kw.get("max_tokens"))
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think, **kw)
    Assistant(Config(num_ctx=8192), llm=Measuring(), search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "plot sin(x) and tell me the peak", mode="code", workspace=tmp_path / "ws")
    assert sizes and max(sizes) <= (8192 - 2730 - 400) * 3.2 + 2000      # input chars, with the reply's room left
    assert set(budgets) <= {2730, None}


def test_inspect_shows_what_an_object_really_has(tmp_path):
    from ponder.coder import inspect_object
    ws = Workspace(tmp_path / "ws")
    out = inspect_object(ws, "class Act:\n    ctrlrange = (-1.0, 1.0)\n    gear = 5\na = Act()", "a", "range")
    assert "type: __main__.Act" in out and "ctrlrange = (-1.0, 1.0)" in out and "gear" not in out.split("docs:")[0]
    assert "nothing matches; all attributes: ctrlrange, gear" in inspect_object(ws, "class A:\n    ctrlrange=1\n    gear=2\na=A()", "a", "zzz")
    assert "SyntaxError" in inspect_object(ws, "def (", "x", "")


class GivesUpLLM(CoderLLM):
    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        last = messages[-1]["content"]
        self.steps.append(last)
        acts = [m for m in messages if m["role"] == "assistant"]
        if len(acts) == 0:
            return ChatResponse(json.dumps({"action": "write_file", "path": "plot.py", "content": PLOT}))
        if len(acts) == 1:
            return ChatResponse(json.dumps({"action": "run", "command": "python plot.py"}))
        if "task isn't done" in last:
            return ChatResponse(json.dumps({"action": "finish", "answer": "Fixed: the peak is 1.0, see sine.png."}))
        return ChatResponse(json.dumps({"action": "finish",
                                        "answer": "The plot looks odd. Next, I'll investigate the scaling."}))


def test_answers_that_only_say_what_to_do_next_are_sent_back(tmp_path):
    llm = GivesUpLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "plot sin x", mode="code", effort="low", workspace=tmp_path / "ws")
    assert any("task isn't done" in s for s in llm.steps)
    assert res.answer.startswith("Fixed: the peak is 1.0")


def test_downloaded_repos_are_not_listed_as_written_files(tmp_path, monkeypatch):
    import io
    import zipfile
    import ponder.models_online as MO
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Bot-main/README.md", "# Bot")
        z.writestr("Bot-main/sim/robot.xml", "<mujoco/>")
    monkeypatch.setattr(MO, "_get", lambda url, *a, **k: buf.getvalue())

    class Downloader(CoderLLM):
        def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
            if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
                return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
            n = len([m for m in messages if m["role"] == "assistant"])
            acts = [{"action": "download", "url": "https://github.com/me/Bot"},
                    {"action": "write_file", "path": "plot.py", "content": PLOT},
                    {"action": "run", "command": "python plot.py"},
                    {"action": "finish", "answer": "Done."}]
            return ChatResponse(json.dumps(acts[min(n, 3)]))
    res = Assistant(Config(), llm=Downloader(), search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "download the repo and plot sin x", mode="code", effort="low", workspace=tmp_path / "ws")
    paths = [f.path for f in res.files]
    assert "plot.py" in paths and "sine.png" in paths
    assert not any(p.startswith("Bot/") or p.startswith(".shep") for p in paths)
    assert (tmp_path / "ws" / "Bot" / "sim" / "robot.xml").exists()


MJ_ERR = '''Traceback (most recent call last):
  File "{path}", line 3, in <module>
    model = load()
ValueError: XML Error: Schema violation: unrecognized attribute: 'type'
Element 'actuator', line 19
'''


def test_key_error_and_the_failing_line(tmp_path):
    from ponder.coder import key_error, where_it_failed
    ws = Workspace(tmp_path / "ws")
    ws.write("sim.py", "import mujoco\n\nmodel = load()\nprint(model)\n")
    out = MJ_ERR.format(path=str(ws.root / "sim.py"))
    assert key_error(out) == ("ValueError: XML Error: Schema violation: unrecognized attribute: 'type' / "
                              "Element 'actuator', line 19")
    assert key_error("Traceback...\nAttributeError: 'X' object has no attribute 'range'") \
        == "AttributeError: 'X' object has no attribute 'range'"
    shown = where_it_failed(ws, out)
    assert "sim.py, line 3" in shown and ">    3| model = load()" in shown


def test_edit_file_changes_one_piece_and_helps_when_it_misses(tmp_path):
    from ponder.coder import edit_in_file
    ws = Workspace(tmp_path / "ws")
    ws.write("a.py", "def f():\n    return 1\n\nx = f()\n")
    assert edit_in_file(ws, "a.py", "    return 1", "    return 2").startswith("changed a.py")
    assert ws.read("a.py") == "def f():\n    return 2\n\nx = f()\n"
    miss = edit_in_file(ws, "a.py", "\treturn 2", "\treturn 3")         # wrong indentation
    assert "closest lines" in miss and "2|     return 2" in miss
    assert "appears 2 times" in edit_in_file(ws, "a.py", "f()", "g()")


class RepeatingErrorLLM(CoderLLM):
    """Writes code that keeps failing the same way, then reads what the web lookup found."""

    def __init__(self):
        super().__init__()
        self.lookup = ""

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        last = messages[-1]["content"]
        self.steps.append(last)
        n = len([m for m in messages if m["role"] == "assistant"])
        if "searched the web" in last:
            self.lookup = last
            return ChatResponse(json.dumps({"action": "edit_file", "path": "sim.py",
                                            "old": "raise ValueError", "new": "print('fixed')  #"}))
        if "changed sim.py" in last:
            return ChatResponse(json.dumps({"action": "run", "command": "python sim.py"}))
        if "fixed" in last:
            return ChatResponse(json.dumps({"action": "finish", "answer": "Fixed it the documented way."}))
        if n == 0:
            return ChatResponse(json.dumps({"action": "write_file", "path": "sim.py", "content":
                "import numpy\nraise ValueError(\"XML Error: Schema violation: unrecognized attribute: 'type'\")\n"}))
        return ChatResponse(json.dumps({"action": "run", "command": "python sim.py"}))


def test_an_error_that_repeats_is_looked_up_on_the_web(tmp_path):
    llm = RepeatingErrorLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "run sim.py", mode="code", effort="low", workspace=tmp_path / "ws")
    assert "searched the web for: numpy ValueError: XML Error: Schema violation" in llm.lookup
    assert "The failing line (sim.py, line 2)" in llm.lookup
    assert res.answer.startswith("Fixed it the documented way.")
    assert "`python sim.py`: exit 1 (ValueError: XML Error" in res.answer


class CutOffLLM(CoderLLM):
    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        last = messages[-1]["content"]
        self.steps.append(last)
        if "cut off at the length limit" in last:
            return ChatResponse(json.dumps({"action": "finish", "answer": "OK, smaller pieces next time."}))
        return ChatResponse('{"action": "edit_file", "path": "big.py", "old": "x = 1", "new": "' + "y" * 500,
                            done_reason="length")


def test_a_cut_off_reply_is_explained(tmp_path):
    llm = CutOffLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "run a big script", mode="code", effort="low", workspace=tmp_path / "ws")
    assert any("edit_file" in s and "cut off" in s for s in llm.steps)
    assert res.answer.startswith("OK, smaller pieces")


BALL = "def fall(t, g=9.81):\n    return 0.5 * g * t * t\n\nif __name__ == '__main__':\n    print('10 s:', fall(10))\n"
BALL_TEST = "from ball import fall\n\ndef test_fall():\n    assert fall(0) == 0\n    assert abs(fall(1) - 4.905) < 1e-9\n"
VIS = ("import matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\nfrom ball import fall\n"
       "ts = [i / 10 for i in range(30)]\nplt.plot(ts, [fall(t) for t in ts])\nplt.title('fall')\n"
       "plt.savefig('fall.png')\nprint('saved fall.png')\n")


class BuilderLLM(CoderLLM):
    """Writes code, tries to finish untested, then writes tests, then a plot when asked."""

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        last = messages[-1]["content"]
        self.steps.append(last)
        if "test the code you wrote" in last:
            return ChatResponse(json.dumps({"action": "write_file", "path": "tests/test_ball.py", "content": BALL_TEST}))
        if "wrote tests/test_ball.py" in last:
            return ChatResponse(json.dumps({"action": "run", "command": "pytest -q tests"}))
        if "would be clearer as a picture" in last:
            return ChatResponse(json.dumps({"action": "write_file", "path": "visualise.py", "content": VIS}))
        if "wrote visualise.py" in last:
            return ChatResponse(json.dumps({"action": "run", "command": "python visualise.py"}))
        if "wrote ball.py" in last:
            return ChatResponse(json.dumps({"action": "run", "command": "python ball.py"}))
        if last.startswith("Result:") or "check your work" in last:
            return ChatResponse(json.dumps({"action": "finish", "answer": "Done: a ball falls 490.5 m in 10 s."}))
        return ChatResponse(json.dumps({"action": "write_file", "path": "ball.py", "content": BALL}))


def test_code_is_tested_and_visualised_before_finishing(tmp_path):
    llm = BuilderLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "write code to simulate a falling ball", mode="code", effort="medium", workspace=tmp_path / "ws")
    assert any("test the code you wrote (ball.py)" in s for s in llm.steps)
    assert any("would be clearer as a picture" in s for s in llm.steps)
    paths = [f.path for f in res.files]
    assert "fall.png" in paths and "tests/test_ball.py" in paths and "ball.py" in paths
    assert "**Tests:** 1 passed" in res.answer


def test_writing_code_in_coding_mode_goes_where_it_can_run(tmp_path):
    from ponder.agent import Researcher
    from ponder.modes import load_modes
    r = Researcher(Config(), llm=FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher(),
                   mode=load_modes().get("code"), workspace=tmp_path / "ws")
    assert r._wants_run("write a function that merges two sorted lists")
    assert r._wants_run("build a tetris game in pygame")
    assert not r._wants_run("what is a closure in python?")
    assert not r._wants_run("explain how quicksort works")


def test_big_jobs_on_high_effort_start_with_a_plan(tmp_path):
    llm = BuilderLLM()
    Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "write a simulation of a falling ball, then evolve the drop height", mode="code", effort="high",
        workspace=tmp_path / "ws")
    assert "plan it first" in llm.steps[1] and "PLAN.md" in llm.steps[1]


LONG = "".join(f"x{k} = {k}\n" for k in range(60)) + "print('total', sum([" + ", ".join(f"x{k}" for k in range(60)) + "]))\n"


class LongFileLLM(CoderLLM):
    """Writes a long file that gets cut off, then appends the rest when told what arrived."""

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        if "Reply with ONE JSON object per turn" not in messages[0]["content"]:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        last = messages[-1]["content"]
        self.steps.append(last)
        lines = LONG.splitlines(keepends=True)
        if "I kept what arrived" in last:
            n = int(re.search(r"now has (\d+) lines", last).group(1))
            return ChatResponse(json.dumps({"action": "append_file", "path": "long.py", "content": "".join(lines[n:])}))
        if last.startswith("Result:\nappended to long.py"):
            return ChatResponse(json.dumps({"action": "run", "command": "python long.py"}))
        if "total 1770" in last:
            return ChatResponse(json.dumps({"action": "finish", "answer": "Done: total 1770."}))
        full = json.dumps({"action": "write_file", "path": "long.py", "content": LONG})
        return ChatResponse(full[: len(full) // 2], done_reason="length")       # cut off half way


def test_a_cut_off_file_is_kept_and_continued(tmp_path):
    from ponder.coder import salvage_file
    import re as _re
    globals()["re"] = _re
    llm = LongFileLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "run a long script", mode="code", effort="low", workspace=tmp_path / "ws")
    assert (tmp_path / "ws" / "long.py").read_text() == LONG                  # joined back together exactly
    assert res.answer.startswith("Done: total 1770.")
    full = json.dumps({"action": "write_file", "path": "a.py", "content": "line one\nline two\nline three"})
    assert salvage_file(full[:-5]) == ("write_file", "a.py", "line one\nline two\n")   # only whole lines
    assert salvage_file('{"action": "run", "command": "python x.py"') is None


GOOD = "def area(w, h):\n    return w * h\n\nif __name__ == '__main__':\n    print('area', area(3, 4))\n"
BAD = GOOD.replace("w * h", "w + h")
AREA_TEST = "from rect import area\n\ndef test_area():\n    assert area(3, 4) == 12\n"


class GoalLLM(CoderLLM):
    """Round 1: writes buggy code and 'finishes'. SHEP's goal check says no. Round 2: fixes it."""

    def __init__(self):
        super().__init__()
        self.round_starts = []
        self.judged = 0

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        system = messages[0]["content"]
        if "Turn a coding request into its END GOALS" in system:
            return ChatResponse(json.dumps({"goals": ["rect.py computes rectangle areas correctly",
                                                      "Tests pass"]}))
        if "You check a coding job against its goals" in system:
            self.judged += 1
            ok = "PASSED" in messages[-1]["content"]
            return ChatResponse(json.dumps({"goals": [
                {"goal": "rect.py computes rectangle areas correctly", "met": ok,
                 "evidence": "tests pass" if ok else "area(3, 4) gives 7", "next": "use w * h"},
                {"goal": "Tests pass", "met": ok, "evidence": "pytest output", "next": "fix area"}]}))
        if "Reply with ONE JSON object per turn" not in system:
            return super().chat(model, messages, temperature=temperature, schema=schema, think=think)
        last = messages[-1]["content"]
        self.steps.append(last)
        if len(messages) == 2:
            self.round_starts.append(last)
        fixed = "WHERE THE JOB STANDS" in messages[1]["content"]
        acts = [m for m in messages if m["role"] == "assistant"]
        plan = [{"action": "write_file", "path": "rect.py", "content": GOOD if fixed else BAD},
                {"action": "write_file", "path": "tests/test_rect.py", "content": AREA_TEST},
                {"action": "run", "command": "pytest -q"}]
        if len(acts) < len(plan):
            return ChatResponse(json.dumps(plan[len(acts)]))
        return ChatResponse(json.dumps({"action": "finish", "answer": "Done." if fixed else "All done, works!"}))


def test_the_job_keeps_going_until_the_goals_are_met(tmp_path):
    llm = GoalLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "write rect.py with an area function, with tests", mode="code", effort="medium", workspace=tmp_path / "ws")
    assert len(llm.round_starts) >= 2                               # a second round was started
    second = llm.round_starts[1]
    assert "WHERE THE JOB STANDS (round 2" in second and "[ ] rect.py computes rectangle areas correctly" in second
    assert "area(3, 4) gives 7" in second
    assert (tmp_path / "ws" / "rect.py").read_text() == GOOD
    assert "✅ rect.py computes rectangle areas correctly" in res.answer and "✅ Tests pass" in res.answer


def test_time_runs_out_with_the_open_goals_listed(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEP_CODE_MINUTES", "0.01")
    llm = GoalLLM()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "write rect.py with an area function, with tests", mode="code", effort="medium", workspace=tmp_path / "ws")
    assert len(llm.round_starts) <= 1
    assert "Goals" in res.answer
