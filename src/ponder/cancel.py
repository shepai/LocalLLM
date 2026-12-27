"""Stopping a question part-way ("Stop" on the page, !stop on Discord).

A Stopped exception is raised at the next checkpoint: every progress step, every streamed word,
while waiting in the queue, and every half second while a command runs (which is then killed).
It's a BaseException, so the many `except Exception` fallbacks in the pipeline don't swallow it.
A model call that isn't streamed finishes its current step first, so stopping takes a moment then.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Optional


class Stopped(BaseException):
    """The person asked to stop this question."""


def check(cancel: Optional[threading.Event]) -> None:
    if cancel is not None and cancel.is_set():
        raise Stopped()


def guarded(fn: Optional[Callable[..., Any]], cancel: Optional[threading.Event]) -> Optional[Callable[..., Any]]:
    """fn, but checking for a stop first. Without fn, a callback that only checks."""
    if cancel is None:
        return fn

    def wrapped(*args: Any, **kw: Any) -> Any:
        check(cancel)
        return fn(*args, **kw) if fn else None
    return wrapped


__all__ = ["Stopped", "check", "guarded"]
