"""Saved chats, settings and written files, shared by the web page and the desktop app.

Everything lives in one folder (default ~/.shep, or set SHEP_HOME):

    settings.json            theme, colours, default effort, ...
    chats/<id>.json          one file per conversation
    files/<id>/...           files SHEP wrote, so download links keep working
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .config import EFFORTS
from .files import BINARY_EXT, OutputFile, safe_relpath
from .persona import clean_personality
from .theme import DEFAULT_PRIMARY, DEFAULT_SECONDARY, THEMES, parse_hex, to_hex

DEFAULT_SETTINGS: Dict[str, Any] = {
    "theme": "system",          # system | light | dark | custom
    "primary": DEFAULT_PRIMARY,  # custom theme: background
    "secondary": DEFAULT_SECONDARY,  # custom theme: accents
    "effort": "medium",
    "write_files": False,
    "output_dir": "",           # desktop app: where written files are saved ("" = ~/SHEP_outputs)
    "personality": {"traits": {}, "user_name": "", "extra": ""},   # changes to the persona's sliders
}
_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def default_home() -> Path:
    return Path(os.environ.get("SHEP_HOME") or Path.home() / ".shep").expanduser()


def _atomic_write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def clean_settings(values: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate settings; unknown keys are dropped, bad values keep the previous value."""
    out = dict(base or DEFAULT_SETTINGS)
    if not isinstance(out.get("personality"), dict):
        out["personality"] = clean_personality({})
    for key, value in (values or {}).items():
        if key == "theme" and value in THEMES:
            out[key] = value
        elif key in ("primary", "secondary"):
            try:
                out[key] = to_hex(parse_hex(str(value)))
            except ValueError:
                pass
        elif key == "effort" and value in EFFORTS:
            out[key] = value
        elif key == "write_files":
            out[key] = bool(value)
        elif key == "output_dir" and isinstance(value, str):
            out[key] = value.strip()
        elif key == "personality":
            out[key] = clean_personality(value, out.get("personality"))
    return out


def chat_title(text: str, limit: int = 60) -> str:
    title = " ".join(text.split())
    return title if len(title) <= limit else title[: limit - 1].rstrip() + "…"


class ChatStore:
    def __init__(self, home: Optional[Union[str, Path]] = None):
        self.home = Path(home).expanduser() if home else default_home()
        self.chats_dir = self.home / "chats"
        self.files_dir = self.home / "files"          # older versions kept answers' files here
        from .content import ContentStore
        self.content = ContentStore(self.home)
        if self.files_dir.is_dir():
            try:
                self.content.migrate_legacy(self.files_dir)
            except OSError:
                pass
        self._lock = threading.RLock()

    # -- settings ------------------------------------------------------------------
    def settings(self) -> Dict[str, Any]:
        try:
            data = json.loads((self.home / "settings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        return clean_settings(data)

    def save_settings(self, values: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            merged = clean_settings(values, self.settings())
            _atomic_write(self.home / "settings.json", json.dumps(merged, indent=2))
            return merged

    # -- chats ---------------------------------------------------------------------
    def _path(self, chat_id: str) -> Path:
        if not _ID.match(chat_id or ""):
            raise KeyError(chat_id)
        return self.chats_dir / f"{chat_id}.json"

    def list_chats(self) -> List[Dict[str, Any]]:
        out = []
        for p in self.chats_dir.glob("*.json"):
            try:
                c = json.loads(p.read_text(encoding="utf-8"))
                out.append({"id": c["id"], "title": c.get("title", "Chat"), "mode": c.get("mode", ""),
                            "updated": c.get("updated", 0), "count": len(c.get("messages", []))})
            except (OSError, ValueError, KeyError):
                continue
        return sorted(out, key=lambda c: c["updated"], reverse=True)

    def get(self, chat_id: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(self._path(chat_id).read_text(encoding="utf-8"))
        except (KeyError, OSError, ValueError):
            return None

    def create(self, title: str = "New chat", mode: Optional[str] = None) -> Dict[str, Any]:
        now = time.time()
        chat: Dict[str, Any] = {"id": secrets.token_urlsafe(9), "title": chat_title(title), "created": now,
                "updated": now, "mode": mode or "", "messages": []}
        with self._lock:
            _atomic_write(self._path(chat["id"]), json.dumps(chat, indent=1))
        return chat

    def append(self, chat_id: str, messages: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            chat = self.get(chat_id)
            if chat is None:
                raise KeyError(chat_id)
            if not chat["messages"] and chat.get("title") in ("", "New chat"):
                first = next((m["content"] for m in messages if m.get("role") == "user"), "")
                if first:
                    chat["title"] = chat_title(first)
            now = time.time()
            for m in messages:
                chat["messages"].append({**m, "time": m.get("time", now)})
            chat["updated"] = now
            _atomic_write(self._path(chat_id), json.dumps(chat, indent=1))
            return chat

    def rename(self, chat_id: str, title: str) -> bool:
        with self._lock:
            chat = self.get(chat_id)
            if chat is None or not title.strip():
                return False
            chat["title"] = chat_title(title)
            _atomic_write(self._path(chat_id), json.dumps(chat, indent=1))
            return True

    def set_mode(self, chat_id: str, mode: str) -> bool:
        with self._lock:
            chat = self.get(chat_id)
            if chat is None:
                return False
            chat["mode"] = mode
            _atomic_write(self._path(chat_id), json.dumps(chat, indent=1))
            return True

    def delete(self, chat_id: str) -> bool:
        with self._lock:
            chat = self.get(chat_id)
            if chat is None:
                return False
            for m in chat["messages"]:
                if m.get("files_id"):
                    self.delete_outputs(m["files_id"])
            self._path(chat_id).unlink(missing_ok=True)
            if _ID.match(chat_id):
                import shutil
                shutil.rmtree(self.home / "workspaces" / chat_id, ignore_errors=True)   # its code folder too
            return True

    @staticmethod
    def model_history(chat: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Just the role/content pairs, for the model."""
        return [{"role": m["role"], "content": m["content"]}
                for m in (chat or {}).get("messages", []) if m.get("role") in ("user", "assistant")]

    # -- written files -------------------------------------------------------------
    def save_outputs(self, files: Sequence[OutputFile], chat_id: Optional[str] = None) -> str:
        """Save an answer's files in ~/.shep/user-content/<chat>/<id>/ (plus a zip of them all when
        there's more than one) and log them in user-content/index.csv. Kept for 30 days."""
        oid = secrets.token_urlsafe(16)  # unguessable: the link itself is the permission
        root = self.content.folder_for(oid, chat_id)
        written = []
        for f in files:
            rel = safe_relpath(f.path)
            if rel:
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                data = f.as_bytes()
                target.write_bytes(data)
                written.append((rel, data))
        self.content.add(oid, chat_id, written)
        return oid

    def outputs_path(self, oid: str) -> Optional[Path]:
        """The folder an answer's files are in (None once they've been cleared out)."""
        return self.content.find(oid)

    def previous_models(self, chat: Dict[str, Any], question: str, limit: int = 3) -> List[Tuple[str, bytes]]:
        """STL files from the latest answer in this chat that has any, for a follow-up like
        "make it 20% bigger" or "cut a hole in model 2". "model N" picks that downloaded model."""
        for msg in reversed(chat.get("messages") or []):
            fid = msg.get("files_id")
            if msg.get("role") != "assistant" or not fid:
                continue
            stls = [f for f in self.load_outputs(fid) or [] if f.path.lower().endswith(".stl") and f.data]
            if not stls:
                continue
            m = re.search(r"\b(?:model|number|no\.?|#)\s*(\d+)\b", question.lower())
            if m:
                pick = [f for f in stls if f.path.startswith(f"models/{m.group(1)}_")]
                stls = pick or stls
            elif any(f.path.startswith("models/") for f in stls):
                first = stls[0].path.split("/")[1]
                stls = [f for f in stls if f.path.split("/")[1] == first]
            return [(f.path.rsplit("/", 1)[-1], f.data or b"") for f in stls[:limit]]
        return []

    def load_outputs(self, oid: str) -> Optional[List[OutputFile]]:
        if not _ID.match(oid or ""):
            return None
        root = self.content.find(oid)
        if root is None or not root.is_dir():
            return None
        out = []
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel, raw = p.relative_to(root).as_posix(), p.read_bytes()
                if p.suffix.lower() in BINARY_EXT or b"\x00" in raw[:4096]:
                    out.append(OutputFile(rel, data=raw))
                else:
                    out.append(OutputFile(rel, raw.decode("utf-8", errors="replace")))
        return out

    def delete_outputs(self, oid: str) -> None:
        if _ID.match(oid or ""):
            self.content.remove(oid, "deleted with its chat")
