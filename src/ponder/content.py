"""Where the files SHEP writes are kept, and how long for.

    ~/.shep/user-content/
        index.csv                       one row per saved answer: what, where, when, size, status
        <chat id>/<files id>/...        the files of one answer, in their folders
        <chat id>/<files id>.zip        everything in one zip (answers with more than one file)

Anything older than 30 days (shep serve --keep-days N, or SHEP_KEEP_DAYS) is deleted, and its row
in index.csv is marked "deleted" with the date, so the CSV doubles as a log of what was kept.
"""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

KEEP_DAYS = 30
FIELDS = ["files_id", "chat_id", "created", "expires", "files", "size_bytes", "zip", "folder", "status", "deleted"]
_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def keep_days() -> int:
    try:
        return max(1, int(os.environ.get("SHEP_KEEP_DAYS", KEEP_DAYS)))
    except ValueError:
        return KEEP_DAYS


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(s: str) -> float:
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (ValueError, TypeError):
        return 0.0


class ContentStore:
    def __init__(self, home: Path, days: Optional[int] = None):
        self.root = Path(home) / "user-content"
        self.index_path = self.root / "index.csv"
        self.days = days or keep_days()
        self._lock = threading.RLock()
        self._last_clean = 0.0

    # -- the index -------------------------------------------------------------------------
    def rows(self) -> List[Dict[str, str]]:
        try:
            with open(self.index_path, newline="", encoding="utf-8") as f:
                return [dict(r) for r in csv.DictReader(f)]
        except OSError:
            return []

    def _write(self, rows: List[Dict[str, str]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(buf.getvalue(), encoding="utf-8")
        tmp.replace(self.index_path)

    def row(self, files_id: str) -> Optional[Dict[str, str]]:
        return next((r for r in self.rows() if r.get("files_id") == files_id), None)

    # -- saving ------------------------------------------------------------------------------
    def add(self, files_id: str, chat_id: Optional[str], written: Sequence[tuple]) -> Dict[str, str]:
        """Record one answer's files (already written to folder_for()), zipping them if there's
        more than one. `written` is [(relative path, bytes)]."""
        folder = self.folder_for(files_id, chat_id)
        zip_rel = ""
        if len(written) > 1:
            zpath = folder.parent / f"{files_id}.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
                for rel, data in written:
                    z.writestr(rel, data)
            zip_rel = zpath.relative_to(self.root).as_posix()
        now = time.time()
        row = {"files_id": files_id, "chat_id": chat_id or "", "created": _iso(now),
               "expires": _iso(now + self.days * 86400), "files": str(len(written)),
               "size_bytes": str(sum(len(d) for _, d in written)), "zip": zip_rel,
               "folder": folder.relative_to(self.root).as_posix(), "status": "active", "deleted": ""}
        with self._lock:
            rows = [r for r in self.rows() if r.get("files_id") != files_id] + [row]
            self._write(rows)
        self.clean_soon()
        return row

    def folder_for(self, files_id: str, chat_id: Optional[str]) -> Path:
        chat = chat_id if chat_id and _ID.match(chat_id) else "no-chat"
        return self.root / chat / files_id

    def find(self, files_id: str) -> Optional[Path]:
        """The folder holding an answer's files (also finds ones from before the index existed)."""
        if not _ID.match(files_id or ""):
            return None
        r = self.row(files_id)
        if r and r.get("status") == "deleted":
            return None
        if r and (self.root / r["folder"]).is_dir():
            return self.root / r["folder"]
        if self.root.is_dir():
            for chat in self.root.iterdir():
                if chat.is_dir() and (chat / files_id).is_dir():
                    return chat / files_id
        return None

    def zip_for(self, files_id: str) -> Optional[Path]:
        r = self.row(files_id)
        if r and r.get("zip") and r.get("status") != "deleted":
            p = self.root / r["zip"]
            return p if p.is_file() else None
        return None

    def expired(self, files_id: str) -> Optional[Dict[str, str]]:
        r = self.row(files_id)
        return r if r and r.get("status") == "deleted" else None

    def expires(self, files_id: str) -> str:
        r = self.row(files_id)
        return r.get("expires", "") if r else ""

    def remove(self, files_id: str, why: str = "removed") -> None:
        with self._lock:
            rows = self.rows()
            for r in rows:
                if r.get("files_id") == files_id and r.get("status") != "deleted":
                    self._delete_files(r)
                    r["status"], r["deleted"] = why, _iso(time.time())
            self._write(rows)

    # -- clearing out old content -----------------------------------------------------------------
    def _delete_files(self, r: Dict[str, str]) -> None:
        if r.get("folder"):
            shutil.rmtree(self.root / r["folder"], ignore_errors=True)
        if r.get("zip"):
            try:
                (self.root / r["zip"]).unlink()
            except OSError:
                pass
        chat_dir = (self.root / r["folder"]).parent if r.get("folder") else None
        if chat_dir and chat_dir != self.root and chat_dir.is_dir() and not any(chat_dir.iterdir()):
            chat_dir.rmdir()

    def clean(self, now: Optional[float] = None) -> List[str]:
        """Delete answers' files older than the keep period. Returns the files ids removed."""
        now = now or time.time()
        removed: List[str] = []
        with self._lock:
            rows = self.rows()
            known = {r.get("files_id") for r in rows}
            # folders from before the index existed (or copied in by hand): start tracking them
            if self.root.is_dir():
                for chat in self.root.iterdir():
                    if not chat.is_dir():
                        continue
                    for d in chat.iterdir():
                        if d.is_dir() and d.name not in known and _ID.match(d.name):
                            made = d.stat().st_mtime
                            files = [p for p in d.rglob("*") if p.is_file()]
                            zpath = chat / f"{d.name}.zip"
                            rows.append({"files_id": d.name, "chat_id": "" if chat.name == "no-chat" else chat.name,
                                         "created": _iso(made), "expires": _iso(made + self.days * 86400),
                                         "files": str(len(files)), "size_bytes": str(sum(p.stat().st_size for p in files)),
                                         "zip": zpath.relative_to(self.root).as_posix() if zpath.exists() else "",
                                         "folder": d.relative_to(self.root).as_posix(), "status": "active",
                                         "deleted": ""})
            for r in rows:
                if r.get("status") == "active" and _parse(r.get("created", "")) + self.days * 86400 < now:
                    self._delete_files(r)
                    r["status"], r["deleted"] = "deleted", _iso(now)
                    removed.append(r.get("files_id", ""))
            if rows or self.index_path.exists():
                self._write(rows)
            self._last_clean = time.time()
        return removed

    def clean_soon(self) -> None:
        """Clean at most once an hour, off the main thread."""
        if time.time() - self._last_clean > 3600:
            self._last_clean = time.time()
            threading.Thread(target=self.clean, daemon=True).start()

    def migrate_legacy(self, legacy: Path) -> int:
        """Move answers saved by older SHEP versions (~/.shep/files/<id>) into user-content."""
        if not legacy.is_dir():
            return 0
        moved = 0
        for d in list(legacy.iterdir()):
            if d.is_dir() and _ID.match(d.name):
                target = self.root / "no-chat" / d.name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(d), str(target))
                    moved += 1
        try:
            legacy.rmdir()
        except OSError:
            pass
        if moved:
            self.clean()      # starts tracking them, dated by when they were written
        return moved

    def expiry_text(self, files_id: str) -> str:
        e = _parse(self.expires(files_id))
        return datetime.fromtimestamp(e, timezone.utc).strftime("%d %b %Y") if e else ""


__all__ = ["ContentStore", "KEEP_DAYS", "keep_days"]
