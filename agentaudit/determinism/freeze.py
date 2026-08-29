"""Opt-in record/replay for non-HTTP tool calls (local functions: shell-outs,
file reads that hit a live filesystem, calls into another process, etc).

Usage, inside a benchmark harness that's driven in-process::

    from agentaudit.determinism import get_active_cassette, freeze_tool

    @freeze_tool
    def run_shell_tool(cmd: str) -> str:
        return subprocess.check_output(cmd, shell=True, text=True)

``freeze_tool`` looks up the cassette active for the current run (set by
:class:`agentaudit.determinism.harness.DeterminismHarness`) and keys the
recording on the function's qualified name plus a hash of its (repr'd,
sorted-if-dict) arguments.
"""
from __future__ import annotations

import functools
import json
from typing import Any, Callable, Optional

from .cassette import Cassette

_active_cassette: Optional[Cassette] = None


def set_active_cassette(cassette: Optional[Cassette]) -> None:
    global _active_cassette
    _active_cassette = cassette


def get_active_cassette() -> Optional[Cassette]:
    return _active_cassette


def _args_key(func: Callable, args: tuple, kwargs: dict) -> str:
    try:
        payload = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True, default=repr)
    except TypeError:
        payload = repr((args, kwargs))
    import hashlib

    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{func.__module__}.{func.__qualname__}#{digest}"


def freeze_tool(func: Callable) -> Callable:
    """Decorator: records the return value on first call, replays it thereafter."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        cassette = get_active_cassette()
        if cassette is None:
            return func(*args, **kwargs)

        key = _args_key(func, args, kwargs)
        if cassette.mode == "replay":
            hit, value = cassette.replay("tool", key)
            if hit:
                return value
            # Fall through to a real call and let the leak get logged.
        result = func(*args, **kwargs)
        if cassette.mode == "record":
            cassette.record("tool", key, result)
        return result

    wrapper.__wrapped__ = func
    return wrapper
