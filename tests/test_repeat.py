"""Ollama aborting a reply that's stuck repeating itself ("token repeat limit reached")."""
import json

import pytest

from ponder import Config
from ponder.llm import ChatResponse, LLMError, OllamaClient, RepetitionError
from ponder.service import Assistant

from test_pipeline import FakeFetcher, FakeSearch
from test_runner import CoderLLM, PLOT

ERR = 'Ollama HTTP 500 on /api/chat: {"error":"prediction aborted, token repeat limit reached"}'


class Loopy(OllamaClient):
    def __init__(self, fails, **kw):
        super().__init__(**kw)
        self.fails, self.sent = fails, []

    def _request(self, method, path, payload=None):
        self.sent.append(dict(payload["options"]))
        if len(self.sent) <= self.fails:
            raise LLMError(ERR)
        return {"message": {"content": "fine"}}


def test_a_repeat_abort_is_retried_with_a_repeat_penalty():
    c = Loopy(1)
    notes = []
    c.on_note = notes.append
    assert c.chat("m", [{"role": "user", "content": "hi"}], temperature=0.2).content == "fine"
    assert "repeat_penalty" not in c.sent[0] and c.sent[1]["repeat_penalty"] == 1.15
    assert c.sent[1]["temperature"] == 0.6 and notes and "repeating itself" in notes[0]


def test_it_gives_up_with_a_clear_error_after_two_retries():
    c = Loopy(9)
    with pytest.raises(RepetitionError, match="kept repeating itself"):
        c.chat("m", [{"role": "user", "content": "hi"}])
    assert [o.get("repeat_penalty") for o in c.sent] == [None, 1.15, 1.3]


class LoopsOnce(CoderLLM):
    """The first step's reply is aborted for repeating; the job carries on."""

    def __init__(self):
        super().__init__()
        self.raised = False

    def chat(self, model, messages, *, temperature=0.7, schema=None, think=None, **kw):
        if "Reply with ONE JSON object per turn" in messages[0]["content"] and not self.raised:
            self.raised = True
            raise RepetitionError(ERR)
        return super().chat(model, messages, temperature=temperature, schema=schema, think=think, **kw)


def test_the_coding_job_survives_a_repeating_reply(tmp_path):
    llm = LoopsOnce()
    res = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask(
        "plot sin(x) from 0 to 2 pi and tell me the peak", mode="code", effort="low", workspace=tmp_path / "ws")
    assert llm.raised and any("stuck repeating" in s for s in llm.steps)
    assert any(f.path == "sine.png" for f in res.files)
