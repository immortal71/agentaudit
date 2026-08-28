"""In-process determinism harness: use this when the benchmark you're auditing
is drivable as a Python callable in the current process (import it, call it).

For benchmarks that only run as an external command (most agent benchmarks:
`python run_eval.py ...`), use the CLI (`agentaudit determinism run -- <cmd>`)
in :mod:`agentaudit.determinism.runner` instead -- it applies the same patches
to the *subprocess* via a ``sitecustomize.py`` shim and diffs stdout/score
files across runs rather than in-process return values.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable, Optional

from .cassette import Cassette
from .freeze import set_active_cassette
from .http_patch import HTTPRecorder
from .ordering import OrderingPatcher
from .report import DeterminismReport, RunResult
from .seeding import DeterminismPatcher


class DeterminismHarness:
    """Runs a scoring function N times: run 0 records, runs 1..N-1 replay the
    same HTTP/tool cassette under the same pinned seed/clock/ordering, and any
    difference in the returned score is by definition a nondeterminism leak
    not explained by "the LLM API is stochastic" (since the API responses
    were literally byte-identical across replay runs).
    """

    def __init__(
        self,
        benchmark: str,
        seed: int = 1234,
        cassette_dir: Optional[str] = None,
    ):
        self.benchmark = benchmark
        self.seed = seed
        self.cassette_dir = Path(cassette_dir) if cassette_dir else Path(tempfile.mkdtemp(prefix="agentaudit-"))
        self.cassette_dir.mkdir(parents=True, exist_ok=True)

    def run(self, fn: Callable[[], float], *, runs: int = 5) -> DeterminismReport:
        if runs < 2:
            raise ValueError("need at least 2 runs to measure variance")

        results = []
        cassette_path = self.cassette_dir / f"{self.benchmark}.jsonl"

        for i in range(runs):
            mode = "record" if i == 0 else "replay"
            with Cassette(cassette_path, mode=mode) as cassette:
                set_active_cassette(cassette)
                try:
                    with DeterminismPatcher(seed=self.seed), OrderingPatcher(), HTTPRecorder(cassette):
                        score = fn()
                finally:
                    set_active_cassette(None)
                results.append(
                    RunResult(run_index=i, mode=mode, score=float(score), leaks=[l.to_dict() for l in cassette.leaks])
                )

        return DeterminismReport(benchmark=self.benchmark, seed=self.seed, runs=results)
