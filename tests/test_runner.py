"""Running code: the project folder, allowed commands, and the write-run-fix loop (real subprocesses)."""
import json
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


def test_venv_sees_shep_packages_and_is_used_after(tmp_path):
    w = Workspace(tmp_path / "ws")
    assert w.run("python -m venv .venv").ok and w.venv_python().exists()
    r = w.run('python -c "import sys, numpy; print(sys.prefix)"')
    assert r.ok and r.output.endswith(".venv")
    assert w.run("pip list").ok
    assert ".venv" not in w.listing().split("The folder")[0]          # venv files aren't listed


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
