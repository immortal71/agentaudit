"""Subprocess-based determinism wrapper: "wraps any agent benchmark run" in
the literal sense -- point it at whatever shell command your benchmark's own
docs tell you to run, no code changes to the benchmark required.

It runs the command N times (run 0 records, the rest replay) with:

- ``PYTHONHASHSEED`` fixed (set *before* the subprocess starts, which is the
  only time CPython honors it -- this is why record/replay happens across
  subprocesses rather than in one long-lived process)
- a ``sitecustomize.py`` shim on ``PYTHONPATH`` that pins random/time/uuid,
  sorts filesystem iteration, and records/replays HTTP traffic for the
  lifetime of that one subprocess (see :mod:`agentaudit.determinism.autopatch`)
- the benchmark's own score extracted from stdout (regex) or a score file it
  writes, after each run

and reports the variance across runs plus every nondeterminism leak logged
along the way.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

from .report import DeterminismReport, RunResult

_SHIM_DIR = str(Path(__file__).parent / "_sitecustomize_shim")


class BenchmarkRunError(RuntimeError):
    pass


class SubprocessDeterminismRunner:
    def __init__(self, benchmark: str, seed: int = 1234, cassette_dir: Optional[str] = None):
        self.benchmark = benchmark
        self.seed = seed
        self.cassette_dir = Path(cassette_dir) if cassette_dir else Path(tempfile.mkdtemp(prefix="agentaudit-"))
        self.cassette_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        command: Sequence[str],
        *,
        runs: int = 5,
        score_regex: Optional[str] = None,
        score_file: Optional[str] = None,
        cwd: Optional[str] = None,
        extra_env: Optional[dict] = None,
        timeout: Optional[float] = None,
    ) -> DeterminismReport:
        if runs < 2:
            raise ValueError("need at least 2 runs to measure variance")
        if not score_regex and not score_file:
            raise ValueError("must supply score_regex (matched against stdout+stderr) or score_file")

        cassette_path = self.cassette_dir / f"{self.benchmark}.jsonl"
        results: List[RunResult] = []

        for i in range(runs):
            mode = "record" if i == 0 else "replay"
            leaklog_path = self.cassette_dir / f"{self.benchmark}.leaks.run{i}.json"

            env = dict(os.environ)
            env["PYTHONHASHSEED"] = str(self.seed)
            env["TZ"] = "UTC"
            env["AGENTAUDIT_ACTIVE"] = "1"
            env["AGENTAUDIT_CASSETTE"] = str(cassette_path)
            env["AGENTAUDIT_MODE"] = mode
            env["AGENTAUDIT_SEED"] = str(self.seed)
            env["AGENTAUDIT_LEAKLOG"] = str(leaklog_path)
            env["PYTHONPATH"] = _SHIM_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            if extra_env:
                env.update(extra_env)

            if score_file and os.path.exists(score_file):
                os.remove(score_file)

            proc = subprocess.run(
                list(command),
                env=env,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            combined_output = proc.stdout + "\n" + proc.stderr

            score = self._extract_score(
                combined_output, score_regex=score_regex, score_file=score_file, run_index=i, proc=proc
            )

            leaks = []
            if leaklog_path.exists():
                import json

                leaks = json.loads(leaklog_path.read_text())

            results.append(
                RunResult(
                    run_index=i,
                    mode=mode,
                    score=score,
                    leaks=leaks,
                    extra={"returncode": proc.returncode},
                )
            )

        return DeterminismReport(benchmark=self.benchmark, seed=self.seed, runs=results)

    @staticmethod
    def _extract_score(output: str, *, score_regex, score_file, run_index, proc) -> float:
        if score_file:
            if not os.path.exists(score_file):
                raise BenchmarkRunError(
                    f"run {run_index}: expected score file {score_file!r} was not written "
                    f"(command exited {proc.returncode}); stderr tail:\n{proc.stderr[-2000:]}"
                )
            return float(Path(score_file).read_text().strip())

        match = re.search(score_regex, output)
        if not match:
            raise BenchmarkRunError(
                f"run {run_index}: score_regex {score_regex!r} did not match command output "
                f"(command exited {proc.returncode}); output tail:\n{output[-2000:]}"
            )
        return float(match.group(1))
