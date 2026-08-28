"""Generic record/replay cassette used for both HTTP traffic and frozen tool calls.

A cassette is a JSONL file. Each line is one recorded call:

    {"seq": 0, "kind": "http", "key": "GET example.com/foo?x=1|<body-hash>",
     "value": {...json-safe payload...}}

Calls are matched by ``(kind, key)`` and returned in the order they were
recorded for that key, so repeated identical calls (e.g. the same GET made
three times) replay in sequence rather than all returning the first result.
"""
from __future__ import annotations

import json
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple


@dataclass
class LeakEvent:
    """A signal that replay didn't match the recording -- a nondeterminism leak."""

    kind: str
    key: str
    detail: str

    def to_dict(self) -> Dict[str, str]:
        return {"kind": self.kind, "key": self.key, "detail": self.detail}


class Cassette:
    """Records calls to a JSONL file, or replays them back in recorded order."""

    def __init__(self, path: str | Path, mode: str):
        if mode not in ("record", "replay"):
            raise ValueError(f"mode must be 'record' or 'replay', got {mode!r}")
        self.path = Path(path)
        self.mode = mode
        self._lock = threading.Lock()
        self._seq = 0
        self._write_fh = None
        self._queues: Dict[Tuple[str, str], Deque[Any]] = defaultdict(deque)
        self.leaks: List[LeakEvent] = []

        if mode == "record":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write_fh = open(self.path, "w", encoding="utf-8")
        else:
            if not self.path.exists():
                raise FileNotFoundError(
                    f"no cassette to replay at {self.path} -- run in record mode first"
                )
            with open(self.path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    self._queues[(row["kind"], row["key"])].append(row["value"])

    def record(self, kind: str, key: str, value: Any) -> None:
        with self._lock:
            row = {"seq": self._seq, "kind": kind, "key": key, "value": value}
            self._seq += 1
            assert self._write_fh is not None
            self._write_fh.write(json.dumps(row, sort_keys=True) + "\n")
            self._write_fh.flush()

    def replay(self, kind: str, key: str) -> Tuple[bool, Any]:
        """Returns (hit, value). On miss, records a LeakEvent and returns (False, None)."""
        with self._lock:
            q = self._queues.get((kind, key))
            if q:
                return True, q.popleft()
            self.leaks.append(
                LeakEvent(
                    kind=kind,
                    key=key,
                    detail=(
                        f"no recorded {kind} call matches key={key!r}; this run made a "
                        "call the recording run didn't make (or made in a different order/"
                        "shape) -- that divergence is itself a nondeterminism leak"
                    ),
                )
            )
            return False, None

    def close(self) -> None:
        if self._write_fh is not None:
            self._write_fh.close()
            self._write_fh = None

    def __enter__(self) -> "Cassette":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
