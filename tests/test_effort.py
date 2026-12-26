"""Effort levels: presets, overrides, and what each level actually runs."""
import json
import urllib.error

import pytest

from ponder import Config, Researcher
from ponder.cli import _ask_parser, _config_from
from ponder.config import EFFORT_PRESETS, EFFORTS
from ponder.discord_bot import format_answer, parse_effort
from ponder.service import Assistant

from test_pipeline import FakeFetcher, FakeLLM, FakeSearch
from test_shep import _post, server  # noqa: F401  (fixture)


def stages(llm):
    """Which stage each LLM call was for, with its think flag."""
    out = []
    for model, sys40, think in llm.calls:
        if "careful analyst" in sys40 or "sceptic" in sys40 or "synthesiser" in sys40:
            out.append(("draft", think))
        elif "cross-check" in sys40:
            out.append(("judge", think))
        elif "You are SHEP" in sys40:
            out.append(("write", think))
    return out


class EndlessLLM(FakeLLM):
    """Never solved, and always has a new follow-up query, so only max_rounds stops it."""
    n = 0

    def chat(self, model, messages, **kw):
        from ponder.llm import ChatResponse
        if "plan the next round" in messages[0]["content"]:
            self.calls.append((model, messages[0]["content"][:40], kw.get("think")))
            EndlessLLM.n += 1
            return ChatResponse(json.dumps({"subquestions": [{"question": "q", "queries": [f"new query {EndlessLLM.n}"]}]}))
        return super().chat(model, messages, **kw)


def run(effort, **kw):
    llm = EndlessLLM(solve_on_round=99)
    r = Researcher(Config.from_effort(effort, **kw), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    return r.run("What are widgets?"), llm


def test_plain_config_is_medium():
    c, m = Config(), Config.from_effort("medium")
    for key in EFFORT_PRESETS["medium"]:
        assert getattr(c, key) == getattr(m, key), key
    assert c.effort == "medium"


def test_presets_scale_up():
    cfgs = [Config.from_effort(e) for e in EFFORTS]
    for a, b in zip(cfgs, cfgs[1:]):
        assert a.max_rounds <= b.max_rounds and a.pages_per_round <= b.pages_per_round
        assert len(a.drafters) <= len(b.drafters)
    assert cfgs[0].drafters == [] and not cfgs[0].use_judge and cfgs[0].think_stages == ()


def test_explicit_settings_survive_effort_changes():
    c = Config.from_effort("low", max_rounds=4, model="m")
    assert c.max_rounds == 4 and c.pages_per_round == 3
    e = c.with_effort("extra")
    assert e.max_rounds == 4 and e.pages_per_round == EFFORT_PRESETS["extra"]["pages_per_round"]
    assert e.model == "m" and e.effort == "extra"
    assert c.effort == "low"  # original untouched
    with pytest.raises(ValueError):
        c.with_effort("ludicrous")


def test_low_skips_drafts_and_judge():
    res, llm = run("low")
    s = stages(llm)
    assert [x for x, _ in s] == ["write"]
    assert s[0][1] is False                 # no thinking at low
    assert res.rounds == 1 and res.effort == "low" and res.elapsed >= 0
    assert res.sources and "[N" not in res.answer


def test_medium_does_not_think():
    res, llm = run("medium")
    s = stages(llm)
    assert s.count(("draft", False)) == 4   # 2 drafters x 2 rounds
    assert s.count(("judge", False)) == 2
    assert s[-1] == ("write", False)        # thinking is the slowest part: off at medium
    assert res.rounds == 2


def test_high_and_extra():
    res, llm = run("high")
    s = stages(llm)
    assert s.count(("draft", False)) == 9 and res.rounds == 3   # drafts don't think at high
    assert ("judge", True) in s and s[-1] == ("write", True)
    res, llm = run("extra")
    assert res.rounds == 5
    assert ("draft", True) in stages(llm)                         # extra thinks everywhere


def test_no_think_switch_beats_effort():
    _, llm = run("extra", think=False, max_rounds=1)
    assert all(t is False for _, t in stages(llm))


def test_assistant_per_question_effort():
    a = Assistant(Config.from_effort("high"), llm=FakeLLM(solve_on_round=1),
                  search=FakeSearch(), fetcher=FakeFetcher())
    assert a.ask("q", effort="low").effort == "low"
    assert a.ask("q").effort == "high"
    assert a.config.effort == "high"


def test_cli_flags():
    args = _ask_parser().parse_args(["-e", "low", "--rounds", "3", "hello"])
    cfg = _config_from(args)
    assert cfg.effort == "low" and cfg.max_rounds == 3 and cfg.pages_per_round == 3
    cfg = _config_from(_ask_parser().parse_args(["hi"]))
    assert cfg.effort == "medium"


def test_server_effort(server):  # noqa: F811
    resp = _post(server + "/api/ask", {"question": "q", "effort": "low"}, token="secret")
    final = [json.loads(l) for l in resp.read().decode().splitlines() if l.strip()][-1]
    assert final["type"] == "result" and final["effort"] == "low" and "elapsed" in final
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(server + "/api/ask", {"question": "q", "effort": "max"}, token="secret")
    assert e.value.code == 400


def test_discord_effort_prefix():
    assert parse_effort("!extra compare sensors") == ("extra", "compare sensors")
    assert parse_effort("!LOW  hi") == ("low", "hi")
    assert parse_effort("!wow hi") == (None, "!wow hi")
    assert parse_effort("no prefix") == (None, "no prefix")
    res, _ = run("low")
    assert format_answer(res).rstrip().endswith("s") and "-# low effort" in format_answer(res)
