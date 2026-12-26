"""Persona, follow-up questions, web server, queue and Discord helpers."""
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from ponder import Config, Persona, Researcher, init_persona
from ponder.agent import Result, Source, clean_history
from ponder.discord_bot import format_answer, split_message, strip_mentions
from ponder.llm import ChatResponse
from ponder.persona import trait_instruction
from ponder.server import PonderHTTPServer
from ponder.service import Assistant

from test_pipeline import FakeFetcher, FakeLLM, FakeSearch


# --- persona -------------------------------------------------------------------
def test_default_persona_is_shep_with_no_sarcasm():
    p = Persona.load()
    assert p.name == "SHEP" and p.creator == "Dexter Shepherd"
    assert p.traits["sarcasm"] == 0
    voice = p.voice()
    assert "You are SHEP" in voice and "Dexter Shepherd" in voice
    assert "Never use sarcasm." in voice and "Don't make jokes." in voice
    assert "British English" in voice
    k = p.knowledge_block()
    assert "V0.0.9" in k and "University of Sussex" in k and "<about_yourself>" in k


def test_trait_bands():
    assert trait_instruction("sarcasm", 0) == "Never use sarcasm."
    assert "heavily sarcastic" in trait_instruction("sarcasm", 10).lower()
    assert trait_instruction("formality", 5) is None          # neutral = no instruction
    assert trait_instruction("sarcasm", 99) == trait_instruction("sarcasm", 10)


def test_custom_persona(tmp_path):
    path = init_persona(tmp_path / "mine")
    text = path.read_text().replace("sarcasm = 0", "sarcasm = 8").replace('name = "SHEP"', 'name = "SHEP-X"')
    path.write_text(text)
    p = Persona.load(tmp_path / "mine")  # folder works too
    assert p.name == "SHEP-X"
    assert "sarcastic" in p.voice().lower()
    with pytest.raises(FileExistsError):
        init_persona(tmp_path / "mine")


def test_bad_trait_rejected(tmp_path):
    (tmp_path / "persona.toml").write_text('[identity]\nname="X"\n[traits]\nsnark = 3\n')
    with pytest.raises(ValueError):
        Persona.load(tmp_path / "persona.toml")


# --- persona + history in the loop ----------------------------------------------
class HistoryLLM(FakeLLM):
    def chat(self, model, messages, **kw):
        system = messages[0]["content"]
        if "decide how" in system:
            self.calls.append((model, system[:40], kw.get("think")))
            self.messages.append(messages)
            user = messages[-1]["content"]
            standalone = "What are widgets made of?" if "Conversation so far" in user else "q"
            return ChatResponse(json.dumps({"mode": self.mode, "reason": "r", "standalone_question": standalone}))
        return super().chat(model, messages, **kw)


def test_followup_is_rewritten_before_research():
    llm = HistoryLLM(solve_on_round=1)
    r = Researcher(Config(max_rounds=1), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    history = [{"role": "user", "content": "What are widgets?"}, {"role": "assistant", "content": "Gadgets."}]
    res = r.run("what are they made of?", history)
    plan_msgs = next(m for m in llm.messages if "plan web research" in m[0]["content"])
    assert "What are widgets made of?" in plan_msgs[-1]["content"]
    write_msgs = next(m for m in llm.messages if "writing the final answer" in m[0]["content"])
    assert "You are SHEP" in write_msgs[0]["content"]
    assert "Earlier conversation" in write_msgs[-1]["content"]
    assert res.question == "what are they made of?"


def test_direct_mode_gets_knowledge_and_history():
    llm = HistoryLLM(mode="direct")
    r = Researcher(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    res = r.run("who made you?", history)
    assert res.mode == "direct"
    msgs = llm.messages[-1]
    assert "<about_yourself>" in msgs[0]["content"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]


def test_clean_history_filters_junk():
    h = [{"role": "system", "content": "x"}, "junk", {"role": "user", "content": "a" * 50},
         {"role": "assistant", "content": ""}, {"role": "assistant", "content": "ok"}]
    out = clean_history(h, 10, 20)
    assert [m["role"] for m in out] == ["user", "assistant"]
    assert out[0]["content"].endswith("…")


# --- service queue ----------------------------------------------------------------
class SlowLLM(FakeLLM):
    def chat(self, *a, **kw):
        time.sleep(0.02)
        return super().chat(*a, **kw)


def test_queue_one_at_a_time():
    a = Assistant(Config(force_mode="direct"), llm=SlowLLM(mode="direct"),
                  search=FakeSearch(), fetcher=FakeFetcher())
    queued = []
    results = []
    threads = [threading.Thread(target=lambda: results.append(a.ask("hi", on_queue=queued.append)))
               for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 3 and all(r.answer == "Direct answer." for r in results)
    assert queued  # at least one had to wait
    assert a.waiting == 0


# --- web server -------------------------------------------------------------------
@pytest.fixture
def server():
    a = Assistant(Config(max_rounds=2), llm=FakeLLM(solve_on_round=1), search=FakeSearch(), fetcher=FakeFetcher())
    httpd = PonderHTTPServer(("127.0.0.1", 0), a, token="secret", quiet=True)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def _post(url, body, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    return urllib.request.urlopen(req, timeout=10)


def test_server_page_and_info(server):
    html = urllib.request.urlopen(server + "/").read().decode()
    assert "<title>SHEP</title>" in html
    info = json.loads(urllib.request.urlopen(server + "/api/info").read())
    assert info["name"] == "SHEP" and info["auth"] is True


def test_server_requires_token(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(server + "/api/ask", {"question": "hi"})
    assert e.value.code == 401
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(server + "/api/ask", {"question": "hi"}, token="wrong")
    assert e.value.code == 401


def test_server_streams_progress_then_result(server):
    resp = _post(server + "/api/ask", {"question": "What are widgets?", "history": []}, token="secret")
    assert resp.headers["Content-Type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in resp.read().decode().splitlines() if line.strip()]
    kinds = [e["type"] for e in events]
    assert "progress" in kinds and kinds[-1] == "result"
    final = events[-1]
    assert final["mode"] == "research" and final["sources"] and "[N" not in final["answer"]


def test_server_rejects_bad_input(server):
    for body in ({"question": ""}, {"question": "x" * 5000}, {"question": "q", "history": "nope"}):
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(server + "/api/ask", body, token="secret")
        assert e.value.code == 400


# --- discord helpers --------------------------------------------------------------
def test_strip_mentions():
    assert strip_mentions("<@123> what's up <@!123>", 123) == "what's up"
    assert strip_mentions("<@999> hi", 123) == "<@999> hi"


def test_split_message_respects_limit_and_fences():
    text = ("para " * 300 + "\n\n") * 3 + "```\n" + "code line\n" * 400 + "```\nend"
    parts = split_message(text, limit=1900)
    assert len(parts) > 1
    assert all(len(p) <= 1900 for p in parts)
    assert all(p.count("```") % 2 == 0 for p in parts)
    assert parts[-1].rstrip().endswith("end")


def test_format_answer_suppresses_embeds():
    r = Result("q", "Answer [1].", "research", [Source(1, "Title", "https://a.example/x")])
    out = format_answer(r)
    assert "<https://a.example/x>" in out and "**Sources**" in out


# --- personality settings ---------------------------------------------------------------
def test_clean_personality():
    from ponder.persona import clean_personality
    p = clean_personality({"traits": {"sarcasm": 12, "humour": "3.6", "bogus": 5, "warmth": "x"},
                           "user_name": "  Dex\n<b>{ter}  ", "extra": "Use robot analogies. " * 40})
    assert p["traits"] == {"sarcasm": 10, "humour": 4} and p["user_name"] == "Dex b ter"
    assert len(p["extra"]) == 500
    q = clean_personality({"traits": {"sarcasm": None, "emoji": 2}}, p)       # None = back to the persona file
    assert q["traits"] == {"humour": 4, "emoji": 2} and q["user_name"] == p["user_name"]
    assert clean_personality({"reset": True}, p) == {"traits": {}, "user_name": "", "extra": ""}


def test_persona_customised_and_described():
    base = Persona.load()
    custom = base.customised({"traits": {"sarcasm": 8}, "user_name": "Dex", "extra": "Mention robots."})
    v = custom.voice()
    assert "frequently sarcastic" in v and "called Dex" in v and "Mention robots." in v
    assert "sarcas" not in base.voice().replace("Never use sarcasm", "")      # the original is untouched
    assert "called Dex" not in base.customised({"user_name": "Dex"}, use_name=False).voice()
    assert base.customised(None) is base
    traits = {t["id"]: t for t in base.describe_traits()}
    assert traits["sarcasm"]["default"] == 0 and traits["sarcasm"]["label"] == "Sarcasm" and len(traits["sarcasm"]["bands"]) == 5


def test_settings_store_personality(tmp_path):
    from ponder.store import ChatStore
    st = ChatStore(tmp_path)
    assert st.settings()["personality"] == {"traits": {}, "user_name": "", "extra": ""}
    st.save_settings({"personality": {"traits": {"sarcasm": 6}, "user_name": "Dexter"}})
    st.save_settings({"theme": "dark"})                                     # other saves keep it
    assert st.settings()["personality"]["traits"] == {"sarcasm": 6} and st.settings()["personality"]["user_name"] == "Dexter"


class VoiceLLM(FakeLLM):
    def __init__(self):
        super().__init__(mode="direct")
        self.systems = []

    def chat(self, model, messages, **kw):
        self.systems.append(messages[0]["content"])
        return super().chat(model, messages, **kw)


def test_server_uses_saved_personality(tmp_path):
    from ponder.store import ChatStore
    llm = VoiceLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    store = ChatStore(tmp_path)
    store.save_settings({"personality": {"traits": {"sarcasm": 10}, "user_name": "Dex"}})
    httpd = PonderHTTPServer(("127.0.0.1", 0), a, token="secret", quiet=True, store=store)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_port}"
        info = json.loads(urllib.request.urlopen(url + "/api/info").read())
        assert [t["id"] for t in info["traits"]][:2] == ["sarcasm", "humour"]
        _post(url + "/api/ask", {"question": "hello"}, token="secret").read()
    finally:
        httpd.shutdown()
        httpd.server_close()
    direct = [s for s in llm.systems if "Think the problem through" in s][0]
    assert "heavily sarcastic" in direct and "called Dex" in direct
    assert a.persona.traits["sarcasm"] == 0                                 # the shared persona is unchanged


def test_settings_dialog_personality_logic():
    """The desktop Personality tab, with stand-in widgets (no display needed)."""
    from ponder.gui import SettingsDialog

    class W:
        def __init__(self, *a, **kw):
            self.kw, self.value, self.text = kw, None, ""
        def __getattr__(self, name):
            return lambda *a, **kw: None
        def set(self, v):
            self.value = v
            if "command" in self.kw:
                self.kw["command"](str(v))
        def get(self, *a):
            return self.value if not a else self.text
        def configure(self, **kw):
            self.kw.update(kw)
        def insert(self, _i, s):
            self.text += s
        def delete(self, *a):
            self.text = ""

    class Var(W):
        def __init__(self, value=None):
            super().__init__()
            self.value = value

    class TK:
        StringVar = IntVar = Var
        Text = W

    class TTK:
        Label = Entry = Frame = Scale = Button = W

    class App:
        tk, ttk, family, size = TK, TTK, "x", 10
        palette = {"bg": "#fff", "text": "#000"}
        class c:
            class assistant:
                persona = Persona.load()

    d = SettingsDialog.__new__(SettingsDialog)
    d.app = App
    d._build_personality(W(), {"traits": {"sarcasm": 7}, "user_name": "Dex", "extra": "Be nice."})
    assert "frequently sarcastic" in d.trait_say["sarcasm"].kw["text"]
    d.trait_scales["humour"].set(9.6)                                       # dragging a slider
    p = d.personality()
    assert p["traits"]["sarcasm"] == 7 and p["traits"]["humour"] == 10 and p["traits"]["warmth"] is None
    assert p["user_name"] == "Dex" and p["extra"] == "Be nice."
    d._reset()
    p = d.personality()
    assert all(v is None for v in p["traits"].values()) and p["user_name"] == "" and p["extra"] == ""
