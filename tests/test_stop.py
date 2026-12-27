"""Stopping a question part-way: the pipeline, running commands, the queue, the server and its API."""
import json
import threading
import time

import pytest

from ponder import Config
from ponder.cancel import Stopped
from ponder.runner import Workspace
from ponder.service import Assistant

from test_jobs_push import call, server, SlowLLM          # noqa: F401  (server is a fixture)
from test_pipeline import FakeFetcher, FakeLLM, FakeSearch


def test_ask_raises_stopped_at_the_next_step():
    stop = threading.Event()
    seen = []

    def on_event(stage, msg, d):
        seen.append(stage)
        if len(seen) == 2:
            stop.set()
    a = Assistant(Config(), llm=FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher())
    with pytest.raises(Stopped):
        a.ask("What are widgets?", on_event=on_event, cancel=stop)
    assert len(seen) == 2                                 # nothing after the stop
    assert a.ask("What are widgets?").answer              # the slot was released


def test_a_running_command_is_killed(tmp_path):
    w = Workspace(tmp_path / "ws")
    w.write("slow.py", "import time\nprint('started', flush=True)\ntime.sleep(60)\n")
    w.cancel = threading.Event()
    threading.Timer(1.0, w.cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(Stopped):
        w.run("python slow.py")
    assert time.monotonic() - t0 < 5


def test_stopping_while_queued(monkeypatch):
    a = Assistant(Config(), llm=FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher())
    a._slots.acquire()                                     # someone else's question is running
    stop = threading.Event()
    threading.Timer(0.6, stop.set).start()
    queued = []
    try:
        with pytest.raises(Stopped):
            a.ask("hi", on_queue=queued.append, cancel=stop)
    finally:
        a._slots.release()
    assert queued == [1]


def test_stop_over_the_api(server):
    base, httpd = server
    resp = call(base + "/api/ask", {"question": "What are widgets?"})
    first = json.loads(resp.readline())
    stopped = json.loads(call(base + f"/api/jobs/{first['job_id']}/stop", {}).read())
    assert stopped == {"stopping": True, "done": False}
    events = [json.loads(x) for x in resp.read().splitlines()]
    kinds = [e["type"] for e in events]
    assert kinds[-1] == "stopped" and "result" not in kinds
    assert any(e.get("stage") == "stop" for e in events)
    chat = json.loads(call(base + f"/api/chats/{first['chat_id']}").read())
    last = chat["messages"][-1]
    assert last["role"] == "assistant" and last["stopped"] and "Stopped before finishing" in last["content"]
    again = json.loads(call(base + f"/api/jobs/{first['job_id']}/stop", {}).read())
    assert again["stopping"] is False and again["done"] is True
    import urllib.error
    with pytest.raises(urllib.error.HTTPError) as e:
        call(base + "/api/jobs/nope/stop", {})
    assert e.value.code == 404
