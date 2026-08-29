"""Turns a list of per-run scores + leak events into a variance report."""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class RunResult:
    run_index: int
    mode: str  # "record" | "replay"
    score: float
    leaks: List[Dict[str, str]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DeterminismReport:
    benchmark: str
    seed: int
    runs: List[RunResult]

    @property
    def scores(self) -> List[float]:
        return [r.score for r in self.runs]

    @property
    def mean(self) -> float:
        return statistics.mean(self.scores)

    @property
    def stdev(self) -> float:
        return statistics.pstdev(self.scores) if len(self.scores) > 1 else 0.0

    @property
    def score_range(self) -> float:
        return max(self.scores) - min(self.scores)

    @property
    def all_leaks(self) -> List[Dict[str, str]]:
        out = []
        for r in self.runs:
            for leak in r.leaks:
                out.append({"run_index": r.run_index, **leak})
        return out

    @property
    def is_deterministic(self) -> bool:
        return self.score_range == 0.0 and not self.all_leaks

    def to_dict(self) -> Dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "seed": self.seed,
            "n_runs": len(self.runs),
            "scores": self.scores,
            "mean": self.mean,
            "stdev": self.stdev,
            "range": self.score_range,
            "is_deterministic": self.is_deterministic,
            "leaks": self.all_leaks,
            "runs": [
                {
                    "run_index": r.run_index,
                    "mode": r.mode,
                    "score": r.score,
                    "n_leaks": len(r.leaks),
                    "extra": r.extra,
                }
                for r in self.runs
            ],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        d = self.to_dict()
        lines = [
            f"# Determinism report: {d['benchmark']}",
            "",
            f"- seed: `{d['seed']}`",
            f"- runs: {d['n_runs']}",
            f"- scores: {d['scores']}",
            f"- mean: {d['mean']:.6g}",
            f"- stdev: {d['stdev']:.3g}",
            f"- range (max-min): {d['range']:.3g}",
            f"- deterministic under replay: {'yes' if d['is_deterministic'] else 'NO'}",
            "",
        ]
        if d["leaks"]:
            lines.append(f"## Nondeterminism leaks ({len(d['leaks'])})")
            lines.append("")
            lines.append("| run | kind | key | detail |")
            lines.append("|---|---|---|---|")
            for leak in d["leaks"]:
                lines.append(
                    f"| {leak['run_index']} | {leak['kind']} | `{leak['key'][:80]}` | {leak['detail']} |"
                )
            lines.append("")
        else:
            lines.append("No leaks detected: every HTTP/tool call made during replay runs "
                          "matched something recorded during the baseline run.")
            lines.append("")
        return "\n".join(lines)
