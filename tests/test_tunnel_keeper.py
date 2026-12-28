"""The tunnel watchdog: restarts a dropped Cloudflare tunnel and reports the new address."""
from ponder.share import Tunnel, TunnelKeeper


class FakeProc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


class FakeTunnel(Tunnel):
    made = []

    def __init__(self, port, exe=None, timeout=45.0):
        super().__init__(port, exe or "cloudflared", timeout)

    def start(self):
        FakeTunnel.made.append(self)
        self.proc = FakeProc()
        self.url = f"https://t{len(FakeTunnel.made)}.trycloudflare.com"
        return self.url

    def stop(self):
        if self.proc:
            self.proc.code = 0


def test_a_dead_cloudflared_or_a_silent_address_gets_a_new_tunnel(monkeypatch):
    import ponder.share as S
    monkeypatch.setattr(S, "Tunnel", FakeTunnel)
    FakeTunnel.made.clear()
    t = FakeTunnel(8000)
    t.start()
    up = {"ok": True}
    news = []
    k = TunnelKeeper(t, news.append, probe=lambda url: up["ok"], settle=0)
    assert k.check_once(100)                         # fine
    up["ok"] = False
    assert not k.check_once(100)                     # the address stopped answering
    assert k.check_once(10) if k.settle else True
    assert k.restart() == "https://t2.trycloudflare.com" and news == ["https://t2.trycloudflare.com"]
    assert t.proc.code == 0                           # the old cloudflared was stopped
    k.tunnel.proc.code = 1                            # cloudflared exits
    assert not k.check_once(100)


def test_a_new_tunnel_gets_time_to_settle():
    t = FakeTunnel(8000)
    t.start()
    k = TunnelKeeper(t, lambda u: None, probe=lambda url: False, settle=90)
    assert k.check_once(30) and not k.check_once(120)
