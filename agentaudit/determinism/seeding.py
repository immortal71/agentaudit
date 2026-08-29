"""Pins every source of randomness / wall-clock time we can reach from pure Python."""
from __future__ import annotations

import itertools
import os
import random
import time as _time_mod
import uuid as _uuid_mod
from datetime import datetime, timezone
from typing import Callable, List


class _Restorable:
    """Tracks (target, attr, original) triples so patches can be undone."""

    def __init__(self) -> None:
        self._patches: List[tuple] = []

    def patch(self, target, attr: str, replacement) -> None:
        original = getattr(target, attr)
        self._patches.append((target, attr, original))
        setattr(target, attr, replacement)

    def restore(self) -> None:
        for target, attr, original in reversed(self._patches):
            setattr(target, attr, original)
        self._patches.clear()


class DeterminismPatcher(_Restorable):
    """Applies and reverts all determinism patches for one process/thread lifetime.

    Freezes: PRNGs (random, numpy.random if present), wall clock (time.time,
    time.monotonic, datetime.now/utcnow), uuid.uuid4, and os.urandom. Wall clock
    calls advance by a small fixed increment rather than staying frozen solid,
    so code that measures elapsed time (e.g. timeouts, retry backoff) doesn't
    spin forever seeing zero elapsed time.
    """

    def __init__(self, seed: int = 1234, epoch: float = 1_700_000_000.0, tick: float = 0.001):
        super().__init__()
        self.seed = seed
        self._epoch = epoch
        self._tick = tick
        self._clock = itertools.count(0)
        self._uuid_counter = itertools.count(1)

    def _next_time(self) -> float:
        return self._epoch + next(self._clock) * self._tick

    def apply(self) -> None:
        random.seed(self.seed)

        try:
            import numpy as np  # type: ignore

            np.random.seed(self.seed)
        except ImportError:
            pass

        self.patch(_time_mod, "time", lambda: self._next_time())
        self.patch(_time_mod, "monotonic", lambda: self._next_time())
        self.patch(_time_mod, "perf_counter", lambda: self._next_time())

        fixed_now = datetime.fromtimestamp(self._epoch, tz=timezone.utc)

        class _FrozenDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed_now.astimezone(tz) if tz else fixed_now.replace(tzinfo=None)

            @classmethod
            def utcnow(cls):
                return fixed_now.replace(tzinfo=None)

        import datetime as _datetime_mod

        self.patch(_datetime_mod, "datetime", _FrozenDateTime)

        seed = self.seed
        counter = self._uuid_counter

        def _fixed_uuid4():
            n = next(counter)
            return _uuid_mod.UUID(int=(seed << 64) ^ n)

        self.patch(_uuid_mod, "uuid4", _fixed_uuid4)

        rng = random.Random(self.seed)
        self.patch(os, "urandom", lambda n: bytes(rng.getrandbits(8) for _ in range(n)))

    def __enter__(self) -> "DeterminismPatcher":
        self.apply()
        return self

    def __exit__(self, *exc) -> None:
        self.restore()


def pin_hash_seed(seed: int, reexec: Callable[[], None] | None = None) -> bool:
    """Checks PYTHONHASHSEED is fixed; CPython only honors it before interpreter start.

    Returns True if already fixed to the expected value. If not, and a
    ``reexec`` callback is given, sets the env var and calls it (expected to
    os.execv the current process). Otherwise returns False so the caller can
    warn that set/dict-of-object iteration order may not be reproducible.
    """
    current = os.environ.get("PYTHONHASHSEED")
    if current == str(seed):
        return True
    os.environ["PYTHONHASHSEED"] = str(seed)
    if reexec is not None:
        reexec()
    return False
