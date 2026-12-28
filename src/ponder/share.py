"""Addresses for reaching a running SHEP server: the access key, links to paste or click, the
home-network address, and an optional public https address through a Cloudflare quick tunnel.

A SHEP address is a plain URL with the key after a #, for example

    http://localhost:8000/#key=7d3kq...

Open it in a browser to get the chat page, or paste it into the SHEP page on shepai.github.io.
The part after # never leaves the browser, so the key isn't sent in requests or logged.
"""
from __future__ import annotations

import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, List, Optional

DEFAULT_SITE = "https://shepai.github.io"
APP_PAGE = "shepapp.html"
KEY_FILE = "server_key"
TUNNEL_URL = re.compile(r"https://[-a-z0-9]+\.trycloudflare\.com", re.I)


def site_origin(site: str) -> str:
    """'https://shepai.github.io/anything' -> 'https://shepai.github.io' (what browsers send as Origin)."""
    parts = urllib.parse.urlsplit(site.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"not a web address: {site!r}")
    return f"{parts.scheme}://{parts.netloc}".lower()


def load_key(home: Path, new: bool = False) -> str:
    """The server's access key, kept in ~/.shep/server_key so saved logins survive restarts."""
    path = Path(home) / KEY_FILE
    if not new:
        try:
            key = path.read_text(encoding="utf-8").strip()
            if len(key) >= 16:
                return key
        except OSError:
            pass
    key = secrets.token_urlsafe(18)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return key


def address(base: str, key: Optional[str]) -> str:
    """http://localhost:8000 + key -> http://localhost:8000/#key=..."""
    base = base.rstrip("/") + "/"
    return base + (f"#key={urllib.parse.quote(key, safe='')}" if key else "")


def connect_link(site: str, addr: str) -> str:
    """A link to the SHEP page on the website that connects to addr when clicked."""
    return f"{site.rstrip('/')}/{APP_PAGE}#connect={urllib.parse.quote(addr, safe='')}"


def lan_ip() -> Optional[str]:
    """This computer's address on the home network (no packets are sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
    except OSError:
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except OSError:
            return None
    finally:
        s.close()
    return None if ip.startswith("127.") else ip


# --- Cloudflare quick tunnel ------------------------------------------------------------------
CLOUDFLARED_PLACES = [
    r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
    r"C:\Program Files\cloudflared\cloudflared.exe",
    "/opt/homebrew/bin/cloudflared",
    "/usr/local/bin/cloudflared",
]


def find_cloudflared() -> Optional[str]:
    exe = os.environ.get("CLOUDFLARED") or shutil.which("cloudflared")
    if exe:
        return exe
    for place in CLOUDFLARED_PLACES:
        if Path(place).exists():
            return place
    return None


class TunnelError(RuntimeError):
    pass


class Tunnel:
    """Runs `cloudflared tunnel --url http://localhost:PORT` and reads the public https address it gets.

    No Cloudflare account is needed. The address changes every time the tunnel starts."""

    def __init__(self, port: int, exe: Optional[str] = None, timeout: float = 45.0):
        self.port = port
        self.exe = exe or find_cloudflared()
        self.timeout = timeout
        self.url: Optional[str] = None
        self.proc: Optional[subprocess.Popen] = None
        self.output: List[str] = []

    def start(self) -> str:
        if not self.exe:
            raise TunnelError("cloudflared isn't installed. On Windows run:  winget install --id Cloudflare.cloudflared"
                              "  then open a new terminal. Other systems: "
                              "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/")
        cmd = [self.exe, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{self.port}"]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         encoding="utf-8", errors="replace", bufsize=1)
        except OSError as e:
            raise TunnelError(f"couldn't start cloudflared: {e}") from e
        found = threading.Event()

        def read() -> None:
            assert self.proc and self.proc.stdout
            for line in self.proc.stdout:
                self.output.append(line.rstrip())
                del self.output[:-40]
                m = TUNNEL_URL.search(line)
                if m and not self.url and "api.trycloudflare.com" not in m.group(0):
                    self.url = m.group(0)
                    found.set()
            found.set()   # cloudflared exited

        threading.Thread(target=read, daemon=True).start()
        deadline = time.monotonic() + self.timeout
        while not found.wait(0.2):
            if time.monotonic() > deadline:
                break
        if not self.url:
            self.stop()
            tail = "\n    ".join(self.output[-6:]) or "(no output)"
            raise TunnelError(f"cloudflared didn't give an address. Its last words:\n    {tail}")
        return self.url

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class TunnelKeeper:
    """Keeps the public address working. Cloudflare's free quick tunnels drop now and then (cloudflared
    exits, or the address stops answering while SHEP itself is fine). Every `every` seconds this checks
    that cloudflared is running and that the public address answers /api/health; after `misses` failed
    checks in a row it starts a new tunnel and calls on_new(new_url), which prints it and pushes it to
    your phone so you can reconnect with a tap. The address changes when that happens."""

    def __init__(self, tunnel: "Tunnel", on_new: Any, every: float = 30.0, misses: int = 3,
                 settle: float = 90.0, probe: Any = None):
        self.tunnel, self.on_new = tunnel, on_new
        self.every, self.misses, self.settle = every, misses, settle
        self.probe = probe or self._probe
        self._stop = threading.Event()
        self.restarts = 0

    @staticmethod
    def _probe(url: str) -> bool:
        try:
            req = urllib.request.Request(url.rstrip("/") + "/api/health", headers={"User-Agent": "SHEP tunnel check"})
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status == 200
        except Exception:
            return False

    def start(self) -> "TunnelKeeper":
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def check_once(self, since_start: float) -> bool:
        """One check: True if the tunnel looks fine (or is too new to judge)."""
        proc = self.tunnel.proc
        if proc is not None and proc.poll() is not None:
            return False                                  # cloudflared has exited
        if since_start < self.settle or not self.tunnel.url:
            return True                                   # a new address can take a minute to work
        return bool(self.probe(self.tunnel.url))

    def restart(self) -> Optional[str]:
        old = self.tunnel.url
        self.tunnel.stop()
        fresh = Tunnel(self.tunnel.port, self.tunnel.exe, self.tunnel.timeout)
        try:
            url = fresh.start()
        except TunnelError:
            return None
        self.tunnel = fresh
        self.restarts += 1
        if url != old:
            try:
                self.on_new(url)
            except Exception:
                pass
        return url

    def _run(self) -> None:
        started, failed = time.monotonic(), 0
        while not self._stop.wait(self.every):
            if self.check_once(time.monotonic() - started):
                failed = 0
                continue
            failed += 1
            dead = self.tunnel.proc is not None and self.tunnel.proc.poll() is not None
            if dead or failed >= self.misses:
                if self.restart():
                    started, failed = time.monotonic(), 0


def site_page(logo: str = "assets/eyeT.png", help_page: str = "shepllm.html",
              title: str = "Try SHEP | Dexter Shepherd") -> str:
    """The chat page set up to live on a website: it asks for a SHEP address instead of using its own server."""
    from pathlib import Path as _P
    html = (_P(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")
    import json as _json
    cfg = _json.dumps({"logo": logo, "help": help_page})
    marker = "<script>\n(() => {"
    if marker not in html:
        raise RuntimeError("the chat page has changed shape; can't make the site copy")
    html = html.replace(marker, f"<script>window.SHEP_REMOTE = {cfg};</script>\n" + marker, 1)
    html = html.replace("<title>SHEP</title>", f"<title>{title}</title>", 1)
    # point the logo straight at the site's copy, so the browser doesn't ask for logo.png first
    head, sep, script = html.partition("<script>window.SHEP_REMOTE")
    head = head.replace('src="logo.png"', f'src="{logo}"').replace('href="logo.png"', f'href="{logo}"')
    html = head + sep + script
    return html


def banner(name: str, local: str, key: Optional[str], site: Optional[str], lan: Optional[str] = None,
           public: Optional[str] = None, lan_hint: bool = False, tunnel_hint: bool = False) -> str:
    """What `shep serve` prints: the address to paste, and links."""
    lines = [f"{name} is running  (Ctrl+C to stop)", ""]
    main = address(public or local, key)
    if site:
        lines += [f"  Your {name} address. Paste it into {site.rstrip('/')}/{APP_PAGE}",
                  f"      {main}",
                  f"  ...or click:  {connect_link(site, main)}", ""]
    lines.append(f"  Open on this PC:  {address(local, key)}")
    if lan:
        lines.append(f"  Home network:     {address(lan, key)}")
    elif lan_hint:
        lines.append("  Home network:     start with --lan")
    if public:
        lines.append(f"  From anywhere:    {address(public, key)}")
    elif tunnel_hint:
        lines.append("  From anywhere:    start with --tunnel (phone on mobile data, Firefox or Safari)")
    if key:
        lines += ["", "  Keep the address private: the key in it lets anyone who has it use this SHEP."]
    return "\n".join(lines)


__all__ = ["DEFAULT_SITE", "APP_PAGE", "site_origin", "load_key", "address", "connect_link", "lan_ip",
           "find_cloudflared", "Tunnel", "TunnelError", "banner", "site_page"]
