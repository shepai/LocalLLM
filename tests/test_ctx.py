"""Context size: fitted to the GPU before loading, stepped down (and remembered) after a crash."""
import json

from ponder.llm import LLMError, OllamaClient
from ponder.service import fit_context

GiB = 1024 ** 3


def test_fit_context_picks_the_biggest_that_fits():
    sizes = {"qwen2.5-coder:14b": int(9.0 * GiB), "gemma4:12b": int(8.0 * GiB)}
    assert fit_context("qwen2.5-coder:14b", 16384, 12.0, sizes) == 8192
    assert fit_context("gemma4:12b", 16384, 12.0, sizes) == 12288
    assert fit_context("gemma4:12b", 16384, 24.0, sizes) == 16384
    assert fit_context("unknown:7b", 16384, 12.0, sizes) == 16384        # can't tell: leave it
    assert fit_context("qwen2.5-coder:14b", 16384, 6.0, sizes) == 16384  # spills anyway: leave it


class Crashy(OllamaClient):
    """Crashes whenever the context is above `limit`."""

    def __init__(self, limit, **kw):
        super().__init__(**kw)
        self.limit, self.sent, self.unloaded = limit, [], []

    def _request(self, method, path, payload=None):
        if path == "/api/ps":
            return {"models": [{"name": "m"}]}
        if path == "/api/generate":
            self.unloaded.append(payload["model"])
            return {}
        ctx = payload["options"]["num_ctx"]
        self.sent.append(ctx)
        if ctx > self.limit:
            raise LLMError("Ollama HTTP 500 on /api/chat: llama runner process has terminated: exit status "
                           "0xc0000409 CUDA error: shared object initialization failed")
        return {"message": {"content": f"ok at {ctx}"}}


def test_a_crash_steps_the_context_down_and_is_remembered(tmp_path, monkeypatch):
    import ponder.llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    caps = tmp_path / "ctx_limits.json"
    c = Crashy(8192, num_ctx=16384)
    c.caps_file = str(caps)
    notes = []
    c.on_note = notes.append
    r = c.chat("qwen2.5-coder:14b", [{"role": "user", "content": "hi"}])
    assert r.content == "ok at 8192"
    assert c.sent == [16384, 16384, 12288, 8192]           # same size once, then smaller
    assert json.loads(caps.read_text()) == {"qwen2.5-coder:14b": 8192}
    assert any("trying again with 12K" in n for n in notes) and c.unloaded
    c2 = Crashy(8192, num_ctx=16384)                         # next time (a new client, same file)
    c2.caps_file = str(caps)
    assert c2.chat("qwen2.5-coder:14b", [{"role": "user", "content": "hi"}]).content == "ok at 8192"
    assert c2.sent == [8192]
    assert c2.context_for("gemma4:12b", 16384) == 16384     # limits are per model


def test_crashing_all_the_way_down_gives_a_clear_error(tmp_path, monkeypatch):
    import pytest
    import ponder.llm as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    c = Crashy(1000, num_ctx=8192)
    c.caps_file = str(tmp_path / "caps.json")
    with pytest.raises(LLMError, match="kept crashing"):
        c.chat("m", [{"role": "user", "content": "hi"}])
    assert c.sent == [8192, 8192, 6144, 4096]
    assert not (tmp_path / "caps.json").exists()


def test_ordinary_errors_are_not_retried(tmp_path):
    import pytest

    class Bad(Crashy):
        def _request(self, method, path, payload=None):
            self.sent.append(1)
            raise LLMError("Ollama HTTP 404: model not found")
    c = Bad(0)
    c.caps_file = str(tmp_path / "c.json")
    with pytest.raises(LLMError, match="not found"):
        c.chat("m", [{"role": "user", "content": "hi"}])
    assert c.sent == [1]
