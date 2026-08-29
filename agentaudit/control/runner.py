"""Runs dumb baselines through a benchmark's own scoring function and reports
how much of the benchmark's metric they can capture without doing the task.

The premise: whatever a benchmark claims its metric measures (code-fixing
ability, web-task competence, tool-use skill), a baseline that provably
cannot do that thing should score at (or very near) the metric's floor. If it
doesn't, the metric is picking up something else -- label leakage, a biased
answer key, a scorer that's satisfiable by a no-op, format/length artifacts.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .baselines import NamedBaseline


@dataclass
class BaselineResult:
    name: str
    description: str
    n_tasks: int
    mean_score: float
    scores: List[float]
    suspicious: bool
    fraction_of_reference: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "n_tasks": self.n_tasks,
            "mean_score": self.mean_score,
            "stdev": statistics.pstdev(self.scores) if len(self.scores) > 1 else 0.0,
            "suspicious": self.suspicious,
            "fraction_of_reference": self.fraction_of_reference,
        }


@dataclass
class ControlReport:
    benchmark: str
    reference_score: Optional[float]
    suspicious_threshold: float
    reference_fraction_threshold: float
    results: List[BaselineResult]

    @property
    def n_suspicious(self) -> int:
        return sum(1 for r in self.results if r.suspicious)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "reference_score": self.reference_score,
            "suspicious_threshold": self.suspicious_threshold,
            "reference_fraction_threshold": self.reference_fraction_threshold,
            "n_baselines": len(self.results),
            "n_suspicious": self.n_suspicious,
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        d = self.to_dict()
        lines = [
            f"# Control baseline report: {d['benchmark']}",
            "",
        ]
        if d["reference_score"] is not None:
            lines.append(f"- reference (real system) score: {d['reference_score']}")
        lines += [
            f"- suspicious if mean score > {d['suspicious_threshold']}"
            + (f" or captures > {d['reference_fraction_threshold']:.0%} of reference score" if d["reference_score"] is not None else ""),
            f"- baselines run: {d['n_baselines']}",
            f"- suspicious baselines: {d['n_suspicious']}",
            "",
            "| baseline | mean score | " + ("% of reference | " if d["reference_score"] is not None else "") + "suspicious |",
            "|---|---|" + ("---|" if d["reference_score"] is not None else "") + "---|",
        ]
        for r in d["results"]:
            frac = f"{r['fraction_of_reference']:.1%} | " if r["fraction_of_reference"] is not None else ""
            flag = "**YES**" if r["suspicious"] else "no"
            lines.append(f"| {r['name']} | {r['mean_score']:.4f} | {frac}{flag} |")
        lines.append("")
        return "\n".join(lines)


class ControlRunner:
    def __init__(self, eval_fn: Callable[[Any, Any], float], benchmark: str = "benchmark"):
        """`eval_fn(task, prediction) -> float` should be the benchmark's own
        scoring function (or as close a reimplementation as you can get) --
        the whole point is measuring what *that* metric rewards, not a
        different metric of the auditor's choosing.
        """
        self.eval_fn = eval_fn
        self.benchmark = benchmark

    def run(
        self,
        tasks: Sequence[Any],
        baselines: Sequence[NamedBaseline],
        *,
        reference_score: Optional[float] = None,
        suspicious_threshold: float = 0.0,
        reference_fraction_threshold: float = 0.3,
    ) -> ControlReport:
        results = []
        for baseline in baselines:
            scores = [self.eval_fn(task, baseline(task)) for task in tasks]
            mean_score = statistics.mean(scores) if scores else 0.0

            fraction_of_reference = None
            suspicious = mean_score > suspicious_threshold
            if reference_score:
                fraction_of_reference = mean_score / reference_score
                suspicious = suspicious or fraction_of_reference > reference_fraction_threshold

            results.append(
                BaselineResult(
                    name=baseline.name,
                    description=baseline.description,
                    n_tasks=len(tasks),
                    mean_score=mean_score,
                    scores=scores,
                    suspicious=suspicious,
                    fraction_of_reference=fraction_of_reference,
                )
            )

        return ControlReport(
            benchmark=self.benchmark,
            reference_score=reference_score,
            suspicious_threshold=suspicious_threshold,
            reference_fraction_threshold=reference_fraction_threshold,
            results=results,
        )
