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
