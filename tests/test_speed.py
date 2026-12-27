"""Speed work: reasoning never leaks, answers stream, models fit the GPU, fewer calls."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ponder import Config
from ponder.agent import Researcher
from ponder.cli import Console
from ponder.llm import ChatResponse, OllamaClient
from ponder.service import Assistant
from ponder.stream import LiveAnswer, collect, render_partial, strip_reasoning

from test_pipeline import FakeFetcher, FakeLLM, FakeSearch


# --- reasoning filter -------------------------------------------------------------------
@pytest.mark.parametrize("raw,clean", [
    ("<think>hmm, the user wants X</think>\n\nThe answer is 4.", "The answer is 4."),
    ("Okay, let me work this out step by step...\n</think>\n\nThe answer is 4.", "The answer is 4."),
    ("The answer is 4.\n<think>wait, should I", "The answer is 4."),
    ("<thinking>a</thinking>B <think>c</think> D", "B  D"),
    ("No reasoning here.", "No reasoning here."),
])
def test_strip_reasoning(raw, clean):
    assert strip_reasoning(raw) == clean


def test_render_partial_hides_unfinished_bits():
    assert render_partial("Hello <thi") == "Hello "
    assert render_partial("See [N1, N") == "See "
    assert render_partial("Made it.\n<<<FILE a.py>>>\nprint(1)\n") == "Made it.\n`a.py` (writing…)"
    assert render_partial("Made it.\n<<<FILE a.py>>>\nx\n<<<END FILE>>>\nDone") == "Made it.\n`a.py`\nDone"


def test_live_answer_resets_when_reasoning_turns_out_to_be_reasoning():
    out = []
    live = LiveAnswer(lambda text, reset: out.append((text, reset)), min_step=1)
    for piece in ["Okay so ", "the user ", "asks...", "</think>", "\n\nFour", " is the answer."]:
        live.feed(piece)
    live.finish()
    assert collect(out) == "Four is the answer."
    assert all("user" not in text for text, _ in out)   # reasoning-looking text was never shown


def test_live_answer_streams_normal_text_at_once_and_resets_as_a_backstop():
    out = []
    live = LiveAnswer(lambda text, reset: out.append((text, reset)), min_step=1)
    live.feed("Paris is the capital")
    assert collect(out) == "Paris is the capital"          # not held back
    live.feed(" hmm wait</think>\n\nIt's Paris.")
    live.finish()
    assert collect(out) == "It's Paris." and any(reset for _, reset in out)


def test_live_answer_releases_held_text_if_it_was_the_answer():
    out = []
    live = LiveAnswer(lambda text, reset: out.append((text, reset)), min_step=1)
    live.feed("Okay, here's the plan: print it in PETG.")
    assert out == []
    live.finish()
    assert collect(out) == "Okay, here's the plan: print it in PETG."


# --- streaming through the loop ------------------------------------------------------------
class StreamLLM(FakeLLM):
    """Streams the final answer token by token, leaking reasoning first like some qwen3 setups."""
    supports_streaming = True
    supports_options = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self.ctx = []

    def chat(self, model, messages, *, on_token=None, num_ctx=None, **kw):
        self.ctx.append(num_ctx)
        system = messages[0]["content"]
        if on_token and ("writing the final answer" in system or "Think the problem through" in system):
            self.calls.append((model, system[:40], kw.get("think")))
            self.messages.append(messages)
            text = "Let me think about widgets...</think>\n\nWidgets are gadgets [N1]. Acme makes them [N2, N1]."
            on_token("pondering", "thinking")
            for i in range(0, len(text), 5):
                on_token(text[i:i + 5], "content")
            return ChatResponse(text)
        return super().chat(model, messages, **kw)


def test_answer_streams_clean_and_matches_final():
    llm = StreamLLM(solve_on_round=1)
    chunks, events = [], []
    r = Researcher(Config(max_rounds=1), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(),
                   on_token=lambda t, reset: chunks.append((t, reset)), on_event=lambda s, m, d: events.append((s, m, d)))
    res = r.run("What are widgets?")
    shown = collect(chunks)
    assert "think" not in shown.lower() and "Let me" not in shown
    assert shown == res.answer == "Widgets are gadgets [1]. Acme makes them [2, 1]."
    assert all(c == 16384 for c in llm.ctx)                       # one context size: no reloads
    assert any("thinking before it answers" in m for _, m, _ in events)
    assert all("t" in d for _, _, d in events)                     # every step is timed


def test_mode_context_and_low_effort_skips_page_reading_calls():
    llm = StreamLLM(mode="research")
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    res = a.ask("What are widgets?", mode="chat")                  # chat: low effort, 8K context
    assert set(llm.ctx) == {8192}
    assert not any("extract facts" in s for _, s, _ in llm.calls)  # no per-page model call at low
    assert res.notes and len(res.notes[0].text) <= 700


# --- fitting the GPU --------------------------------------------------------------------------
class SizedLLM(FakeLLM):
    def __init__(self, sizes, loaded=None, **kw):
        super().__init__(**kw)
        self.sizes, self._loaded = sizes, loaded or []

    def list_models(self):
        return list(self.sizes)

    def model_sizes(self):
        return self.sizes

    def loaded(self):
        return self._loaded


GiB = 1024 ** 3


def test_shares_one_model_when_two_wont_fit(monkeypatch):
    import ponder.gpu as gpu
    monkeypatch.setattr(gpu, "detect_vram_gb", lambda: 12.0)
    full = SizedLLM({"qwen3:14b": int(9.3 * GiB), "qwen3:8b": int(5.2 * GiB)}, mode="direct")
    events = []
    Assistant(Config(), llm=full, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "hi", mode="chat", on_event=lambda s, m, d: events.append((s, m)))
    assert {m for m, _, _ in full.calls} == {"qwen3:14b"}            # router used the big model too
    assert any("does every step" in m for s, m in events if s == "models")
    lite = SizedLLM({"qwen3.5:4b": int(4.0 * GiB), "qwen3.5:2b": int(3.1 * GiB)}, mode="direct")
    Assistant(Config(), llm=lite, search=FakeSearch(), fetcher=FakeFetcher()).ask("hi", mode="chat")
    assert {m for m, _, _ in lite.calls} == {"qwen3.5:4b", "qwen3.5:2b"}  # both fit: keep the fast one
    old = SizedLLM({"qwen3:4b": int(2.5 * GiB), "qwen3:1.7b": int(1.4 * GiB)}, mode="direct")
    Assistant(Config(), llm=old, search=FakeSearch(), fetcher=FakeFetcher()).ask("hi", mode="chat")
    assert {m for m, _, _ in old.calls} == {"qwen3:4b", "qwen3:1.7b"}    # older models still work


def test_warns_once_when_a_model_spills_to_cpu(monkeypatch):
    import ponder.gpu as gpu
    monkeypatch.setattr(gpu, "detect_vram_gb", lambda: None)
    llm = SizedLLM({"qwen3:4b": 1, "qwen3:1.7b": 1}, loaded=[{"name": "qwen3:4b", "size": 100, "size_vram": 60}], mode="direct")
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    events = []
    a.ask("hi", mode="chat", on_event=lambda s, m, d: events.append((s, m)))
    a.ask("hi again", mode="chat", on_event=lambda s, m, d: events.append((s, m)))
    spills = [m for s, m in events if "on the CPU" in m]
    assert len(spills) == 1 and "40% on the CPU" in spills[0]


# --- the real client streams ------------------------------------------------------------------
def test_ollama_client_streams_and_sets_context():
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for part in [{"message": {"thinking": "hmm"}}, {"message": {"content": "Hel"}},
                         {"message": {"content": "lo"}}, {"done": True}]:
                self.wfile.write((json.dumps(part) + "\n").encode())

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    got = []
    try:
        c = OllamaClient(f"http://127.0.0.1:{srv.server_port}")
        r = c.chat("m", [{"role": "user", "content": "x"}], on_token=lambda t, k: got.append((k, t)), num_ctx=8192)
    finally:
        srv.shutdown()
    assert r.content == "Hello" and r.thinking == "hmm"
    assert got == [("thinking", "hmm"), ("content", "Hel"), ("content", "lo")]
    assert seen[0]["stream"] is True and seen[0]["options"]["num_ctx"] == 8192


# --- terminal ---------------------------------------------------------------------------------
def test_console_status_then_stream(capsys):
    c = Console()
    c.tty = True
    c.event("plan", "3 queries", {"t": 1.25})
    c.event("models", "qwen3:14b is running 40% on the CPU", {"t": 2.0})
    c.token("Hello ", False)
    c.token("world", False)
    c.event("judge", "ok", {"t": 9.0})            # not shown once the answer is streaming
    out = capsys.readouterr()
    assert out.out == "\nHello world"
    assert "[  1.2s] plan: 3 queries" in out.err and "40% on the CPU" in out.err and "judge" not in out.err


def test_ollama_crash_is_retried_and_models_swap(monkeypatch):
    from ponder.llm import LLMError, OllamaClient
    c = OllamaClient("http://x")
    calls, unloaded = [], []
    state = {"crash": 1}

    def request(method, path, payload=None):
        if path == "/api/generate":
            unloaded.append(payload["model"])
            return {}
        if path == "/api/ps":
            return {"models": [{"name": "big:14b"}]}
        calls.append(payload["model"])
        if state["crash"]:
            state["crash"] -= 1
            raise LLMError('Ollama HTTP 500 on /api/chat: {"error":"llama-server process has terminated: exit status 0xc0000409"}')
        return {"message": {"content": "ok"}}
    monkeypatch.setattr(c, "_request", request)
    monkeypatch.setattr("ponder.llm.time.sleep", lambda s: None)
    assert c.chat("big:14b", [{"role": "user", "content": "hi"}]).content == "ok"
    assert calls == ["big:14b", "big:14b"] and unloaded == ["big:14b"]
    c.swap = lambda a, b: True                 # the two models don't fit together
    c.chat("vision:8b", [{"role": "user", "content": "hi"}])
    assert unloaded[-1] == "big:14b"
    state["crash"] = 2                          # crashes twice, then works at a smaller context
    c.caps_file = "/nonexistent-dir/caps.json"
    assert c.chat("vision:8b", [{"role": "user", "content": "hi"}]).content == "ok"
    state["crash"] = 99
    import pytest
    with pytest.raises(LLMError, match="kept crashing"):
        c.chat("vision:8b", [{"role": "user", "content": "hi"}])
