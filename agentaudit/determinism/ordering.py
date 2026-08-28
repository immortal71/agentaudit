"""Kills iteration-order nondeterminism from the filesystem and from ad-hoc
dict/set-to-JSON serialization -- the two places it actually reaches an agent's
prompts or behavior in practice (CPython dicts have been insertion-ordered
since 3.7; the real leaks are `os.listdir`, `glob.glob`, and `set(...)` values
dropped into an f-string or `json.dumps` without `sort_keys=True`).
"""
from __future__ import annotations

import glob as _glob_mod
import json as _json_mod
import os as _os_mod
from typing import List


class OrderingPatcher:
    def __init__(self) -> None:
        self._patches: List[tuple] = []

    def _patch(self, target, attr, replacement) -> None:
        original = getattr(target, attr)
        self._patches.append((target, attr, original))
        setattr(target, attr, replacement)

    def apply(self) -> None:
        orig_listdir = _os_mod.listdir
        self._patch(_os_mod, "listdir", lambda path=".": sorted(orig_listdir(path)))

        orig_scandir = _os_mod.scandir

        def _sorted_scandir(path="."):
            return iter(sorted(orig_scandir(path), key=lambda e: e.name))

        self._patch(_os_mod, "scandir", _sorted_scandir)

        orig_glob = _glob_mod.glob
        self._patch(_glob_mod, "glob", lambda *a, **k: sorted(orig_glob(*a, **k)))

        orig_iglob = _glob_mod.iglob
        self._patch(_glob_mod, "iglob", lambda *a, **k: iter(sorted(orig_iglob(*a, **k))))

        orig_dumps = _json_mod.dumps

        def _sorted_dumps(obj, **kwargs):
            kwargs.setdefault("sort_keys", True)
            return orig_dumps(obj, **kwargs)

        self._patch(_json_mod, "dumps", _sorted_dumps)

    def restore(self) -> None:
        for target, attr, original in reversed(self._patches):
            setattr(target, attr, original)
        self._patches.clear()

    def __enter__(self) -> "OrderingPatcher":
        self.apply()
        return self

    def __exit__(self, *exc) -> None:
        self.restore()


def canonical_set(values) -> list:
    """Deterministically order a set for anywhere it needs to hit a prompt or a diff."""
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=repr)
