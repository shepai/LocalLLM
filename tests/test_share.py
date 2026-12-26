"""SHEP addresses, keys, cross-site access from shepai.github.io, pings and the Cloudflare tunnel."""
import json
import stat
import sys
import threading
import urllib.error
import urllib.request

import pytest

from ponder import Config
from ponder.server import PonderHTTPServer
from ponder.service import Assistant
from ponder.share import (Tunnel, TunnelError, address, banner, connect_link, load_key, site_origin)

from test_pipeline import FakeFetcher, FakeLLM, FakeSearch

SITE = "https://shepai.github.io"


def test_addresses_and_links():
    assert site_origin("https://ShepAI.github.io/shepapp.html") == "https://shepai.github.io"
    with pytest.raises(ValueError):
        site_origin("shepai.github.io")
    addr = address("http://localhost:8000", "k-1_x")
    assert addr == "http://localhost:8000/#key=k-1_x"
    link = connect_link(SITE, addr)
    assert link == "https://shepai.github.io/shepapp.html#connect=http%3A%2F%2Flocalhost%3A8000%2F%23key%3Dk-1_x"
    text = banner("SHEP", "http://localhost:8000", "k-1_x", SITE, lan_hint=True, tunnel_hint=True)
    assert addr in text and link in text and "--lan" in text and "--tunnel" in text
    text = banner("SHEP", "http://localhost:8000", "k", SITE, public="https://a-b.trycloudflare.com")
    assert "Paste it into" in text and "https://a-b.trycloudflare.com/#key=k" in text.splitlines()[3]


def test_key_is_made_once_and_kept(tmp_path):
    key = load_key(tmp_path)
    assert len(key) >= 20 and load_key(tmp_path) == key
    if sys.platform != "win32":
        assert stat.S_IMODE((tmp_path / "server_key").stat().st_mode) == 0o600
    assert load_key(tmp_path, new=True) != key


@pytest.fixture
def site_server():
    a = Assistant(Config(max_rounds=2), llm=FakeLLM(solve_on_round=1), search=FakeSearch(), fetcher=FakeFetcher())
    httpd = PonderHTTPServer(("127.0.0.1", 0), a, token="k3y", quiet=True, origins=[SITE])
    httpd.ping_seconds = 0.05
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def _req(url, method="GET", origin=SITE, token=None, body=None, extra=None):
    headers = {"Origin": origin} if origin else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        headers["Content-Type"] = "application/json"
    headers.update(extra or {})
    data = json.dumps(body).encode() if body is not None else None
    return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method=method), timeout=10)


def test_preflight_and_cors_headers(site_server):
    r = _req(site_server + "/api/ask", "OPTIONS", extra={
        "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type",
        "Access-Control-Request-Private-Network": "true"})
    assert r.status == 204
    assert r.headers["Access-Control-Allow-Origin"] == SITE
    assert "Authorization" in r.headers["Access-Control-Allow-Headers"]
    assert r.headers["Access-Control-Allow-Private-Network"] == "true"
    info = _req(site_server + "/api/info")
    assert info.headers["Access-Control-Allow-Origin"] == SITE and json.loads(info.read())["auth"] is True
    # other sites get nothing
    with pytest.raises(urllib.error.HTTPError) as e:
        _req(site_server + "/api/ask", "OPTIONS", origin="https://evil.example")
    assert e.value.code == 403
    assert "Access-Control-Allow-Origin" not in _req(site_server + "/api/info", origin="https://evil.example").headers


def test_site_needs_the_key(site_server):
    with pytest.raises(urllib.error.HTTPError) as e:
        _req(site_server + "/api/chats")
    assert e.value.code == 401 and e.value.headers["Access-Control-Allow-Origin"] == SITE   # so the page can read it
    assert _req(site_server + "/api/chats", token="k3y").status == 200


def test_stream_has_pings_and_cors(site_server):
    r = _req(site_server + "/api/ask", "POST", token="k3y", body={"question": "What are widgets?"})
    assert r.headers["Access-Control-Allow-Origin"] == SITE
    events = [json.loads(x) for x in r.read().decode().splitlines() if x.strip()]
    assert events[0]["type"] == "chat" and events[-1]["type"] == "result"


def test_other_sites_need_a_key():
    a = Assistant(Config(), llm=FakeLLM(), search=FakeSearch(), fetcher=FakeFetcher())
    with pytest.raises(ValueError):
        PonderHTTPServer(("127.0.0.1", 0), a, token=None, quiet=True, origins=[SITE])


def test_tunnel_reads_the_address(tmp_path):
    fake = tmp_path / "cloudflared"
    fake.write_text("#!" + sys.executable + "\nimport sys, time\n"
                    "print('INF Requesting new quick Tunnel on trycloudflare.com...', flush=True)\n"
                    "print('INF |  https://shiny-otter-42.trycloudflare.com  |', flush=True)\n"
                    "assert '--url' in sys.argv and sys.argv[-1] == 'http://localhost:8123'\n"
                    "time.sleep(30)\n")
    fake.chmod(0o755)
    t = Tunnel(8123, exe=str(fake), timeout=10)
    try:
        assert t.start() == "https://shiny-otter-42.trycloudflare.com"
    finally:
        t.stop()
    assert t.proc is not None and t.proc.poll() is not None


def test_tunnel_errors(tmp_path):
    with pytest.raises(TunnelError, match="winget install"):
        _no_exe()
    fake = tmp_path / "cloudflared"
    fake.write_text("#!" + sys.executable + "\nprint('ERR failed to request quick Tunnel', flush=True)\n")
    fake.chmod(0o755)
    with pytest.raises(TunnelError, match="failed to request"):
        Tunnel(8000, exe=str(fake), timeout=5).start()


def _no_exe():
    t = Tunnel(8000, timeout=1)
    t.exe = None
    t.start()


def test_site_page(tmp_path):
    from ponder.cli import main
    out = tmp_path / "shepapp.html"
    assert main(["site-page", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert 'window.SHEP_REMOTE = {"logo": "assets/eyeT.png", "help": "shepllm.html"};' in html
    assert html.index("SHEP_REMOTE") < html.index("const REMOTE")
    assert "<title>Try SHEP | Dexter Shepherd</title>" in html
