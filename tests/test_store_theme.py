"""Saved chats, settings, themes and the web API for them."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from ponder import Config, Persona
from ponder.files import OutputFile
from ponder.server import PonderHTTPServer
from ponder.service import Assistant
from ponder.store import ChatStore, clean_settings
from ponder.theme import contrast, palette, text_on

from test_files import FileLLM
from test_pipeline import FakeFetcher, FakeLLM, FakeSearch


# --- theme -------------------------------------------------------------------------
@pytest.mark.parametrize("bg,expected", [("#ffffff", "#000000"), ("#000000", "#ffffff"),
                                         ("#ffeb3b", "#000000"), ("#1e2a38", "#ffffff"),
                                         ("#e8553e", "#000000"), ("#3f51b5", "#ffffff")])
def test_text_colour_flips(bg, expected):
    assert text_on(bg) == expected


def test_custom_palette_is_readable():
    for primary in ("#ffffff", "#000000", "#1e2a38", "#f4e8c1", "#7a1fa2", "#00ff00"):
        for secondary in ("#e8553e", "#ffffff", "#000000", "#2196f3", "#ffeb3b"):
            p = palette("custom", primary, secondary)
            assert contrast(p["text"], p["bg"]) >= 4.5
            assert contrast(p["accent_text"], p["accent"]) >= 4.5
            assert contrast(p["user_text"], p["user"]) >= 4.5
            assert contrast(p["link"], p["bg"]) >= 3


def test_builtin_palettes():
    assert palette("dark")["bg"] != palette("light")["bg"]
    assert palette("anything")["bg"] == palette("light")["bg"]
    with pytest.raises(ValueError):
        palette("custom", "not a colour", "#fff")


# --- store ---------------------------------------------------------------------------
def test_settings_validation(tmp_path):
    s = ChatStore(tmp_path)
    assert s.settings()["theme"] == "system"
    out = s.save_settings({"theme": "custom", "primary": "#ABC", "secondary": "nope", "effort": "max",
                           "write_files": 1, "junk": 5})
    assert out["theme"] == "custom" and out["primary"] == "#aabbcc"
    assert out["secondary"] == "#e8553e" and out["effort"] == "medium" and out["write_files"] is True
    assert "junk" not in out
    assert ChatStore(tmp_path).settings() == out           # persisted
    assert clean_settings({"theme": "neon"})["theme"] == "system"


def test_chats_lifecycle(tmp_path):
    s = ChatStore(tmp_path)
    c = s.create()
    s.append(c["id"], [{"role": "user", "content": "What is a TacTip sensor and how does it work in detail?"},
                       {"role": "assistant", "content": "It's optical."}])
    other = s.create("Second")
    chats = s.list_chats()
    assert [x["id"] for x in chats] == [other["id"], c["id"]]
    assert s.get(c["id"])["title"].startswith("What is a TacTip")
    assert s.model_history(s.get(c["id"])) == [{"role": "user", "content": s.get(c["id"])["messages"][0]["content"]},
                                               {"role": "assistant", "content": "It's optical."}]
    assert s.rename(c["id"], "  TacTips  ") and s.get(c["id"])["title"] == "TacTips"
    assert s.delete(other["id"]) and s.get(other["id"]) is None
    assert s.get("../../etc/passwd") is None and not s.delete("../x")


def test_outputs_persist_and_delete_with_chat(tmp_path):
    s = ChatStore(tmp_path)
    oid = s.save_outputs([OutputFile("d/a.md", "hi"), OutputFile("../bad", "x")])
    assert [f.path for f in s.load_outputs(oid)] == ["d/a.md"]
    c = s.create("x")
    s.append(c["id"], [{"role": "assistant", "content": "made", "files_id": oid}])
    s.delete(c["id"])
    assert s.load_outputs(oid) is None
    assert s.load_outputs("../../etc") is None


def test_persona_has_logo():
    p = Persona.load()
    assert p.logo_path and p.logo_path.read_bytes()[:4] == b"\x89PNG"


# --- web API ---------------------------------------------------------------------------
@pytest.fixture
def web(tmp_path):
    store = ChatStore(tmp_path / "home")
    llm = FileLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    httpd = PonderHTTPServer(("127.0.0.1", 0), a, token="tok", quiet=True, store=store)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    store.llm = llm  # handy for tests that inspect what the model was sent
    yield f"http://127.0.0.1:{httpd.server_port}", store
    httpd.shutdown()
    httpd.server_close()


def call(url, method="GET", body=None, token="tok"):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as r:
        raw = r.read()
        return json.loads(raw) if r.headers.get("Content-Type", "").startswith("application/json") else raw


def ask(base, body):
    lines = call(base + "/api/ask", "POST", body).decode().splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def test_logo_served(web):
    base, _ = web
    assert call(base + "/logo.png", token=None)[:4] == b"\x89PNG"
    info = call(base + "/api/info", token=None)
    assert info["logo"] is True


def test_settings_api(web):
    base, store = web
    with pytest.raises(urllib.error.HTTPError) as e:
        call(base + "/api/settings", token=None)
    assert e.value.code == 401
    saved = call(base + "/api/settings", "POST", {"theme": "dark", "effort": "low"})
    assert saved["theme"] == "dark" and store.settings()["effort"] == "low"
    assert call(base + "/api/settings")["theme"] == "dark"


def test_ask_saves_chat_and_continues_it(web):
    base, store = web
    events = ask(base, {"question": "What are widgets?"})
    assert events[0]["type"] == "chat"
    chat_id = events[0]["chat_id"]
    assert events[-1]["type"] == "result" and events[-1]["chat_id"] == chat_id
    chats = call(base + "/api/chats")
    assert [c["id"] for c in chats] == [chat_id] and chats[0]["title"] == "What are widgets?"
    ask(base, {"question": "and who makes them?", "chat_id": chat_id})
    chat = call(base + f"/api/chats/{chat_id}")
    assert [m["role"] for m in chat["messages"]] == ["user", "assistant", "user", "assistant"]
    assert chat["messages"][1]["effort"] == "low" and "sources" in chat["messages"][1]  # chat mode's default
    # the follow-up was sent with the saved history
    assert len(call(base + "/api/chats")) == 1
    call(base + f"/api/chats/{chat_id}", "POST", {"title": "Widgets"})
    assert call(base + "/api/chats")[0]["title"] == "Widgets"
    assert call(base + f"/api/chats/{chat_id}", "DELETE")["deleted"] is True
    assert call(base + "/api/chats") == []
    with pytest.raises(urllib.error.HTTPError) as e:
        ask(base, {"question": "q", "chat_id": chat_id})
    assert e.value.code == 404


def test_written_files_survive_restart(web, tmp_path):
    import base64
    base, store = web
    events = ask(base, {"question": "summarise", "output": True,
                        "files": [{"name": "a.md", "data": base64.b64encode(b"Widgets").decode()}]})
    fid = events[-1]["files_id"]
    chat = store.get(events[0]["chat_id"])
    assert chat["messages"][1]["files_id"] == fid and chat["messages"][0]["attachments"] == ["a.md"]
    # a brand-new store on the same folder (as after a restart) still has the files
    assert [f.path for f in ChatStore(store.home).load_outputs(fid)] == ["notes/summary.md"]
    assert call(base + f"/api/files/{fid}/notes/summary.md", token=None).startswith(b"# Summary")


def test_history_from_saved_chat_reaches_model(web):
    base, store = web
    first = ask(base, {"question": "first question"})
    chat_id = first[0]["chat_id"]
    ask(base, {"question": "second", "chat_id": chat_id, "history": [{"role": "user", "content": "IGNORED"}]})
    route_msgs = [m for m in store.llm.messages if "decide how" in m[0]["content"]][-1]
    sent = route_msgs[-1]["content"]
    assert "first question" in sent and "IGNORED" not in sent
