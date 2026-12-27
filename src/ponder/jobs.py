"""Running answers as jobs, so a page can drop off and pick up again.

Each question becomes a Job that keeps every event it produces (progress steps, answer tokens,
the result). The page that asked streams them live; if it disconnects (a phone switching tabs,
a refresh), it can ask for the events again from where it stopped:

    GET /api/jobs                       running and recent jobs
    GET /api/jobs/<id>/events?from=N    events N onwards, then live until the job ends
    POST /api/jobs/<id>/stop            stop it early (it ends with a "stopped" event)
"""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

KEEP_FINISHED = 30 * 60      # seconds a finished job's events stay available
MAX_JOBS = 50


@dataclass
class Job:
    chat_id: str
    question: str
    mode: str = ""
    attachments: List[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: secrets.token_urlsafe(9))
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    last: str = ""                  # latest progress message
    error: Optional[str] = None

    def __post_init__(self) -> None:
        self._cond = threading.Condition()
        self.cancel = threading.Event()      # set by stop(); the pipeline raises Stopped at its next step

    def stop(self) -> bool:
        """Ask the job to stop. False if it had already finished."""
        if self.done:
            return False
        if not self.cancel.is_set():
            self.cancel.set()
            self.add({"type": "progress", "stage": "stop", "message": "stopping…"})
        return True

    @property
    def done(self) -> bool:
        return self.finished is not None

    def add(self, event: Dict[str, Any]) -> None:
        with self._cond:
            self.events.append(event)
            if event.get("type") == "progress":
                self.last = str(event.get("message", ""))[:200]
            elif event.get("type") == "error":
                self.error = str(event.get("message", ""))
            self._cond.notify_all()

    def finish(self) -> None:
        with self._cond:
            self.finished = time.time()
            self._cond.notify_all()

    def wait(self, start: int, timeout: float) -> Tuple[List[Dict[str, Any]], bool]:
        """Events from index `start` (waiting up to `timeout` for new ones), and whether the job is done."""
        with self._cond:
            if start >= len(self.events) and not self.done:
                self._cond.wait(timeout)
            return list(self.events[start:]), self.done

    def summary(self) -> Dict[str, Any]:
        return {"id": self.id, "chat_id": self.chat_id, "question": self.question, "mode": self.mode,
                "attachments": self.attachments, "started": self.started, "finished": self.finished,
                "done": self.done, "last": self.last, "events": len(self.events), "error": self.error,
                "stopping": self.cancel.is_set() and not self.done}


class JobBoard:
    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, chat_id: str, question: str, mode: str = "", attachments: Optional[List[str]] = None) -> Job:
        job = Job(chat_id, question, mode, list(attachments or []))
        with self._lock:
            self._prune()
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            self._prune()
            jobs = sorted(self._jobs.values(), key=lambda j: j.started, reverse=True)
        return [j.summary() for j in jobs]

    def _prune(self) -> None:
        now = time.time()
        for jid, j in list(self._jobs.items()):
            if j.finished and now - j.finished > KEEP_FINISHED:
                del self._jobs[jid]
        if len(self._jobs) > MAX_JOBS:
            for j in sorted(self._jobs.values(), key=lambda j: j.started)[: len(self._jobs) - MAX_JOBS]:
                if j.done:
                    del self._jobs[j.id]


__all__ = ["Job", "JobBoard"]
