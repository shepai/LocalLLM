"""Web Push: phone and desktop notifications from the SHEP server, even when the page is closed.

The browser subscribes through its push service (Google's for Chrome on Android, Mozilla's for
Firefox, Apple's for Safari) and gives SHEP an address and two keys. When an answer is ready, SHEP
encrypts a short message for that browser (RFC 8291, aes128gcm) and posts it, signed with SHEP's
own key (VAPID, RFC 8292). The push service only sees encrypted bytes.

Needs the `cryptography` package (pip install cryptography). Without it, notifications only work
while the page is open.
"""
from __future__ import annotations

import base64
import json
import os
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

KEY_FILE = "vapid_private.pem"
SUBS_FILE = "push.json"
RECORD_SIZE = 4096


def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def unb64u(text: str) -> bytes:
    text = text.strip()
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def available() -> bool:
    try:
        import cryptography  # noqa: F401
        return True
    except ImportError:
        return False


# --- keys --------------------------------------------------------------------------------------
class Vapid:
    """SHEP's push signing key, made once and kept in ~/.shep/vapid_private.pem."""

    def __init__(self, private_key: Any):
        self.key = private_key

    @classmethod
    def load_or_create(cls, home: Path) -> "Vapid":
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        path = Path(home) / KEY_FILE
        if path.exists():
            key = serialization.load_pem_private_key(path.read_bytes(), password=None)
        else:
            key = ec.generate_private_key(ec.SECP256R1())
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        return cls(key)

    @property
    def public(self) -> str:
        """The key browsers subscribe with (applicationServerKey), base64url."""
        from cryptography.hazmat.primitives import serialization
        return b64u(self.key.public_key().public_bytes(serialization.Encoding.X962,
                                                       serialization.PublicFormat.UncompressedPoint))

    def header(self, endpoint: str, subject: str, ttl: int = 12 * 3600) -> str:
        """Authorization header for a push endpoint (a signed JWT, ES256)."""
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
        parts = urllib.parse.urlsplit(endpoint)
        claims = {"aud": f"{parts.scheme}://{parts.netloc}", "exp": int(time.time()) + ttl, "sub": subject}
        signing = (b64u(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode()) + "." +
                   b64u(json.dumps(claims, separators=(",", ":")).encode()))
        der = self.key.sign(signing.encode(), ec.ECDSA(hashes.SHA256()))
        r, s = decode_dss_signature(der)
        jwt = signing + "." + b64u(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
        return f"vapid t={jwt}, k={self.public}"


# --- encryption (RFC 8291) ------------------------------------------------------------------------
def _hkdf(salt: bytes, ikm: bytes, info: bytes, length: int) -> bytes:
    import hashlib
    import hmac
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    out, block, i = b"", b"", 1
    while len(out) < length:
        block = hmac.new(prk, block + info + bytes([i]), hashlib.sha256).digest()
        out += block
        i += 1
    return out[:length]


def encrypt(payload: bytes, p256dh: str, auth: str, *, server_key: Any = None, salt: Optional[bytes] = None) -> bytes:
    """Encrypt a push message for one browser subscription (aes128gcm content coding)."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    ua_public = unb64u(p256dh)
    auth_secret = unb64u(auth)
    as_key = server_key or ec.generate_private_key(ec.SECP256R1())
    as_public = as_key.public_key().public_bytes(serialization.Encoding.X962,
                                                 serialization.PublicFormat.UncompressedPoint)
    ua_key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ua_public)
    shared = as_key.exchange(ec.ECDH(), ua_key)
    ikm = _hkdf(auth_secret, shared, b"WebPush: info\x00" + ua_public + as_public, 32)
    salt = salt or os.urandom(16)
    cek = _hkdf(salt, ikm, b"Content-Encoding: aes128gcm\x00", 16)
    nonce = _hkdf(salt, ikm, b"Content-Encoding: nonce\x00", 12)
    if len(payload) > RECORD_SIZE - 17 - 86:
        raise ValueError("push message too long")
    body = AESGCM(cek).encrypt(nonce, payload + b"\x02", None)
    return salt + struct.pack(">I", RECORD_SIZE) + bytes([len(as_public)]) + as_public + body


def decrypt(body: bytes, ua_private: Any, auth: str) -> bytes:
    """The browser's side, used by the tests to check encrypt()."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, idlen = body[:16], body[20]
    as_public = body[21:21 + idlen]
    ua_public = ua_private.public_key().public_bytes(serialization.Encoding.X962,
                                                     serialization.PublicFormat.UncompressedPoint)
    shared = ua_private.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), as_public))
    ikm = _hkdf(unb64u(auth), shared, b"WebPush: info\x00" + ua_public + as_public, 32)
    cek = _hkdf(salt, ikm, b"Content-Encoding: aes128gcm\x00", 16)
    nonce = _hkdf(salt, ikm, b"Content-Encoding: nonce\x00", 12)
    plain = AESGCM(cek).decrypt(nonce, body[21 + idlen:], None)
    return plain.rstrip(b"\x00")[:-1]          # drop the padding delimiter


# --- subscriptions and sending -----------------------------------------------------------------------
class Pusher:
    """Keeps browser subscriptions (~/.shep/push.json) and sends them notifications."""

    def __init__(self, home: Path, subject: str = "https://shepai.github.io", timeout: float = 10.0,
                 opener: Any = None):
        self.home = Path(home)
        self.subject = subject
        self.timeout = timeout
        self.opener = opener or urllib.request.urlopen
        self._lock = threading.Lock()
        self._vapid: Optional[Vapid] = None

    @property
    def available(self) -> bool:
        return available()

    @property
    def vapid(self) -> Vapid:
        if self._vapid is None:
            self._vapid = Vapid.load_or_create(self.home)
        return self._vapid

    def _path(self) -> Path:
        return self.home / SUBS_FILE

    def subscriptions(self) -> List[Dict[str, Any]]:
        try:
            data = json.loads(self._path().read_text(encoding="utf-8"))
            return [s for s in data if isinstance(s, dict) and s.get("endpoint")]
        except (OSError, ValueError):
            return []

    def _save(self, subs: List[Dict[str, Any]]) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        tmp = self._path().with_suffix(".tmp")
        tmp.write_text(json.dumps(subs, indent=1), encoding="utf-8")
        tmp.replace(self._path())

    def subscribe(self, sub: Dict[str, Any], page: str = "", icon: str = "") -> Dict[str, Any]:
        from .fetch import is_safe_url
        endpoint = str(sub.get("endpoint") or "")
        keys = sub.get("keys") or {}
        if not endpoint.startswith("https://") or not is_safe_url(endpoint):
            raise ValueError("the push endpoint must be a public https address")
        if not keys.get("p256dh") or not keys.get("auth"):
            raise ValueError("the subscription is missing its keys")
        entry = {"endpoint": endpoint, "keys": {"p256dh": str(keys["p256dh"]), "auth": str(keys["auth"])},
                 "page": page[:500], "icon": icon[:500], "added": time.time()}
        with self._lock:
            subs = [s for s in self.subscriptions() if s["endpoint"] != endpoint][-19:]
            subs.append(entry)
            self._save(subs)
        return entry

    def unsubscribe(self, endpoint: str) -> bool:
        with self._lock:
            subs = self.subscriptions()
            kept = [s for s in subs if s["endpoint"] != endpoint]
            self._save(kept)
        return len(kept) != len(subs)

    def send_one(self, sub: Dict[str, Any], message: Dict[str, Any], ttl: int = 86400) -> Tuple[bool, str]:
        payload = dict(message)
        payload.setdefault("page", sub.get("page", ""))
        payload.setdefault("icon", sub.get("icon", ""))
        data = json.dumps(payload, separators=(",", ":")).encode()
        if len(data) > 3000:
            payload["body"] = str(payload.get("body", ""))[:300]
            data = json.dumps(payload, separators=(",", ":")).encode()
        body = encrypt(data, sub["keys"]["p256dh"], sub["keys"]["auth"])
        req = urllib.request.Request(sub["endpoint"], data=body, method="POST", headers={
            "Authorization": self.vapid.header(sub["endpoint"], self.subject),
            "Content-Encoding": "aes128gcm", "Content-Type": "application/octet-stream",
            "TTL": str(ttl), "Urgency": "high"})
        try:
            with self.opener(req, timeout=self.timeout) as resp:
                return True, str(getattr(resp, "status", 201))
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):          # the browser unsubscribed or the subscription expired
                self.unsubscribe(sub["endpoint"])
                return False, f"gone ({e.code})"
            return False, f"HTTP {e.code}"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"

    def send(self, message: Dict[str, Any]) -> List[Tuple[bool, str]]:
        return [self.send_one(s, message) for s in self.subscriptions()]

    def send_later(self, message: Dict[str, Any], log: Any = None) -> None:
        """Send in the background, so a slow push service never holds anything up."""
        def run() -> None:
            for ok, why in self.send(message):
                if not ok and log:
                    log(f"push notification not sent: {why}")
        threading.Thread(target=run, daemon=True).start()


__all__ = ["Pusher", "Vapid", "encrypt", "decrypt", "available", "b64u", "unb64u"]
