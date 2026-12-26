"""Answers as resumable jobs, and Web Push notifications."""
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from ponder import Config
from ponder.jobs import JobBoard
from ponder.push import Pusher, b64u, decrypt, encrypt, unb64u
from ponder.server import PonderHTTPServer
from ponder.service import Assistant
from ponder.store import ChatStore

from test_pipeline import FakeFetcher, FakeLLM, FakeSearch


def test_rfc8291_example():
    """The worked example from RFC 8291 section 5 encrypts to the RFC's own bytes."""
    def key(b):
        return ec.derive_private_key(int.from_bytes(unb64u(b), "big"), ec.SECP256R1())
    ua = key("q1dXpw3UpT5VOmu_cf_v6ih07Aems3njxI-JWgLcM94")
    server = key("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw")
    body = encrypt(b"When I grow up, I want to be a watermelon",
                   "BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4",
                   "BTBZMqHH6r4Tts7J_aSIgg", server_key=server, salt=unb64u("DGv6ra1nlYgDCS1FRnbzlw"))
    assert b64u(body) == ("DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLoc"
                          "InmYWAmS6TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNW"
                          "QexSgSxsj_Qulcy4a-fN")
    assert decrypt(body, ua, "BTBZMqHH6r4Tts7J_aSIgg") == b"When I grow up, I want to be a watermelon"


def test_job_board_replays_and_waits():
    board = JobBoard()
    job = board.create("c1", "q")
    job.add({"type": "chat"})
    job.add({"type": "progress", "message": "searching"})
    events, done = job.wait(1, 0.01)
    assert [e["type"] for e in events] == ["progress"] and not done and job.last == "searching"
    threading.Timer(0.05, lambda: (job.add({"type": "result"}), job.finish())).start()
    events, _ = job.wait(2, 2)
    assert events[0]["type"] == "result"
    assert board.list()[0]["id"] == job.id and board.list()[0]["done"] is True


class Browser:
    """A fake browser push subscription, and a fake push service that decrypts what it's sent."""

    def __init__(self):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.auth = b64u(b"0123456789abcdef")
        self.got = []

    def subscription(self):
        pub = self.key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        return {"endpoint": "https://push.example.com/send/abc", "keys": {"p256dh": b64u(pub), "auth": self.auth}}

    def opener(self, req, timeout=None):
        assert req.headers["Content-encoding"] == "aes128gcm" and req.headers["Authorization"].startswith("vapid t=")
        self.got.append(json.loads(decrypt(req.data, self.key, self.auth)))

        class R:
            status = 201
            def __enter__(s): return s
            def __exit__(s, *a): return False
        return R()


def test_pusher_subscribe_send_and_forget(tmp_path):
    b = Browser()
    p = Pusher(tmp_path, opener=b.opener)
    p.subscribe(b.subscription(), page="https://shepai.github.io/shepapp.html", icon="https://x/logo.png")
    p.subscribe(b.subscription())                           # same endpoint: replaced, not doubled
    assert len(p.subscriptions()) == 1
    assert p.send({"title": "SHEP has answered", "body": "hi", "chat_id": "c1"}) == [(True, "201")]
    assert b.got[0]["title"] == "SHEP has answered" and b.got[0]["chat_id"] == "c1"
    with pytest.raises(ValueError):
        p.subscribe({"endpoint": "http://192.168.1.2/x", "keys": {"p256dh": "a", "auth": "b"}})

    def gone(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 410, "Gone", {}, None)
    p.opener = gone
    assert p.send({"title": "x"})[0] == (False, "gone (410)") and p.subscriptions() == []
    assert (tmp_path / "vapid_private.pem").exists() and len(unb64u(Pusher(tmp_path).vapid.public)) == 65


class SlowLLM(FakeLLM):
    def chat(self, model, messages, **kw):
        time.sleep(0.15)
        return super().chat(model, messages, **kw)


@pytest.fixture
def server(tmp_path):
    a = Assistant(Config(max_rounds=2), llm=SlowLLM(solve_on_round=1), search=FakeSearch(), fetcher=FakeFetcher())
    httpd = PonderHTTPServer(("127.0.0.1", 0), a, token="k", quiet=True, store=ChatStore(tmp_path))
    httpd.ping_seconds = 0.05
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", httpd
    httpd.shutdown()
    httpd.server_close()


def call(url, body=None, method=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, method=method,
                                 headers={"Authorization": "Bearer k", "Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=20)


def test_dropped_stream_can_be_picked_up(server):
    base, httpd = server
    resp = call(base + "/api/ask", {"question": "What are widgets?"})
    first = json.loads(resp.readline())
    assert first["type"] == "chat" and first["job_id"]
    resp.close()                                             # the phone switched tabs
    jobs = json.loads(call(base + "/api/jobs").read())
    assert jobs[0]["id"] == first["job_id"] and jobs[0]["question"] == "What are widgets?"
    events = [json.loads(x) for x in call(base + f"/api/jobs/{first['job_id']}/events?from=1").read().splitlines()]
    kinds = [e["type"] for e in events]
    assert "chat" not in kinds and kinds[-1] == "result" and "progress" in kinds
    assert json.loads(call(base + "/api/jobs").read())[0]["done"] is True
    # the answer was saved even though nobody watched it finish
    chat = json.loads(call(base + f"/api/chats/{first['chat_id']}").read())
    assert chat["messages"][-1]["role"] == "assistant"
    with pytest.raises(urllib.error.HTTPError) as e:
        call(base + "/api/jobs/nope/events")
    assert e.value.code == 404


def test_answer_sends_a_push(server):
    base, httpd = server
    b = Browser()
    httpd.pusher.opener = b.opener
    assert json.loads(call(base + "/api/push/key").read())["available"] is True
    call(base + "/api/push/subscribe", {"subscription": b.subscription(), "page": "https://shepai.github.io/shepapp.html"})
    assert json.loads(call(base + "/api/push/test", {}).read())["sent"] == 1 and b.got[0]["kind"] == "test"
    call(base + "/api/ask", {"question": "What are widgets?"}).read()
    for _ in range(50):
        if len(b.got) > 1:
            break
        time.sleep(0.05)
    note = b.got[1]
    assert note["title"] == "SHEP has answered" and note["body"].startswith("What are widgets?")
    assert note["page"] == "https://shepai.github.io/shepapp.html" and note["chat_id"]


def test_service_worker_is_served(server):
    base, _ = server
    r = urllib.request.urlopen(base + "/shep-sw.js")
    assert "javascript" in r.headers["Content-Type"] and b"showNotification" in r.read()


def upload(base, name, data, token="k"):
    req = urllib.request.Request(base + "/api/uploads", data=data, method="POST", headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream",
        "X-File-Name": urllib.parse.quote(name)})
    return json.loads(urllib.request.urlopen(req, timeout=20).read())


def test_uploads_go_to_a_temp_folder_and_feed_the_question(server):
    import urllib.parse  # noqa: F401
    from test_references import png
    base, httpd = server
    pic = png(300, 200)
    up = upload(base, "photos/side view.png", pic)
    assert up["name"] == "photos/side view.png" and up["size"] == len(pic)
    saved = httpd.uploads_dir / up["id"] / "photos" / "side view.png"
    assert saved.read_bytes() == pic
    note = upload(base, "notes.txt", b"Widgets are blue." * 10)
    events = [json.loads(x) for x in call(base + "/api/ask", {"question": "What are widgets?",
                                                               "uploads": [up["id"], note["id"]]}).read().splitlines()]
    assert events[-1]["type"] == "result"
    assert set(events[-1]["inputs"]) == {"photos/side view.png", "notes.txt"} or "photos/side view.png" in json.dumps(events[-1])
    for _ in range(20):                                  # used uploads are tidied away after the answer
        if not saved.exists():
            break
        time.sleep(0.05)
    assert not saved.exists()
    with pytest.raises(urllib.error.HTTPError) as e:
        call(base + "/api/ask", {"question": "again?", "uploads": [up["id"]]})
    assert e.value.code == 400 and b"attach it again" in e.value.read()


def test_upload_limits_and_removal(server):
    import urllib.parse  # noqa: F401
    base, httpd = server
    httpd.max_upload_mb = 1
    with pytest.raises(urllib.error.HTTPError) as e:
        upload(base, "big.stl", b"x" * 1_100_000)
    assert e.value.code == 413 and b"--max-upload-mb" in e.value.read()
    up = upload(base, "../../evil.txt", b"hello")
    assert up["name"] == "evil.txt" and (httpd.uploads_dir / up["id"] / "evil.txt").exists()
    assert json.loads(call(base + f"/api/uploads/{up['id']}", method="DELETE").read())["deleted"] is True
    assert not (httpd.uploads_dir / up["id"]).exists()
    with pytest.raises(urllib.error.HTTPError) as e:
        upload(base, "a.txt", b"x", token="wrong")
    assert e.value.code == 401
    info = json.loads(urllib.request.urlopen(base + "/api/info").read())
    assert info["uploads"] is True and info["max_upload_mb"] == 1
