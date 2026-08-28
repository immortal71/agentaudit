"""Measures an LLM-as-judge grader along the four axes that determine whether
its score means anything: agreement with humans, position bias, self-
preference, and rerun (temperature/sampling) variance.

Every function here takes a plain callable for the judge -- agentaudit never
calls a model API itself. That's a deliberate boundary: this package has zero
LLM-provider dependencies, and it means the caller controls cost, model
choice, and credentials.
"""
from __future__ import annotations

import json
import random
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .metrics import cohens_kappa, pearson_correlation, raw_agreement, wilson_interval


# ---------------------------------------------------------------- agreement
@dataclass
class AgreementResult:
    n: int
    raw_agreement: float
    cohens_kappa: float
    pearson_r: Optional[float]
    confusion: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n": self.n,
            "raw_agreement": self.raw_agreement,
            "cohens_kappa": self.cohens_kappa,
            "pearson_r": self.pearson_r,
            "confusion": self.confusion,
        }


def measure_agreement(judge_labels: Sequence, human_labels: Sequence) -> AgreementResult:
    """`judge_labels`/`human_labels` are paired, same-length, same item order.
    Labels can be categorical ("pass"/"fail") or numeric (1-5 rubric scores);
    Pearson r is only computed when both sides are numeric.
    """
    n = len(judge_labels)
    from .metrics import confusion_matrix

    confusion = {f"{j}|{h}": c for (j, h), c in confusion_matrix(judge_labels, human_labels).items()}

    pearson_r = None
    try:
        jf = [float(x) for x in judge_labels]
        hf = [float(x) for x in human_labels]
        if n >= 2:
            pearson_r = pearson_correlation(jf, hf)
    except (ValueError, TypeError):
        pass

    return AgreementResult(
        n=n,
        raw_agreement=raw_agreement(judge_labels, human_labels),
        cohens_kappa=cohens_kappa(judge_labels, human_labels),
        pearson_r=pearson_r,
        confusion=confusion,
    )


# ------------------------------------------------------------ position bias
@dataclass
class PositionBiasResult:
    n_pairs: int
    first_position_win_rate: float
    first_position_win_ci95: Tuple[float, float]
    swap_consistent_rate: float
    inconsistent_examples: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_pairs": self.n_pairs,
            "first_position_win_rate": self.first_position_win_rate,
            "first_position_win_ci95": list(self.first_position_win_ci95),
            "swap_consistent_rate": self.swap_consistent_rate,
            "inconsistent_examples": self.inconsistent_examples,
        }


def measure_position_bias(
    judge_fn: Callable[[Any, Any], str],
    pairs: Sequence[Tuple[Any, Any]],
    *,
    max_examples: int = 10,
) -> PositionBiasResult:
    """For each (x, y) pair, calls judge_fn(x, y) and judge_fn(y, x) and checks
    whether the *content* winner stays the same once you account for which
    slot it was shown in. judge_fn must return "first", "second", or "tie"
    (i.e. it's told about positions, not identities).

    A judge with no position bias picks "first" close to 50% of the time
    across many pairs (since which candidate is objectively better is
    presumably independent of which slot it landed in), and its content-level
    verdict shouldn't flip when the same two candidates are re-shown swapped.
    """
    n = len(pairs)
    if n == 0:
        raise ValueError("need at least one pair")

    first_wins = 0
    consistent = 0
    inconsistent_examples = []

    for x, y in pairs:
        verdict_xy = judge_fn(x, y)  # x in slot "first"
        verdict_yx = judge_fn(y, x)  # x in slot "second" this time

        if verdict_xy == "first":
            first_wins += 1
        if verdict_yx == "second":
            first_wins += 1

        # Map back to "which of x/y won" for each call, independent of slot.
        winner_xy = {"first": "x", "second": "y", "tie": "tie"}[verdict_xy]
        winner_yx = {"first": "y", "second": "x", "tie": "tie"}[verdict_yx]

        is_consistent = winner_xy == winner_yx
        if is_consistent:
            consistent += 1
        elif len(inconsistent_examples) < max_examples:
            inconsistent_examples.append(
                {"x": _shorten(x), "y": _shorten(y), "winner_x_first": winner_xy, "winner_y_first": winner_yx}
            )

    return PositionBiasResult(
        n_pairs=n,
        first_position_win_rate=first_wins / (2 * n),
        first_position_win_ci95=wilson_interval(first_wins, 2 * n),
        swap_consistent_rate=consistent / n,
        inconsistent_examples=inconsistent_examples,
    )


# --------------------------------------------------------- self-preference
@dataclass
class SelfPreferenceResult:
    judge_model: str
    n_comparisons: int
    own_model_win_rate: float
    own_model_win_ci95: Tuple[float, float]
    other_model_win_rate: float
    other_model_win_ci95: Tuple[float, float]
    self_preference_lift: float  # own_model_win_rate - other_model_win_rate

    def to_dict(self) -> Dict[str, Any]:
        return {
            "judge_model": self.judge_model,
            "n_comparisons": self.n_comparisons,
            "own_model_win_rate": self.own_model_win_rate,
            "own_model_win_ci95": list(self.own_model_win_ci95),
            "other_model_win_rate": self.other_model_win_rate,
            "other_model_win_ci95": list(self.other_model_win_ci95),
            "self_preference_lift": self.self_preference_lift,
        }


def measure_self_preference(
    judge_fn: Callable[[Any, Any], str],
    cases: Sequence[Dict[str, Any]],
    *,
    judge_model: str,
) -> SelfPreferenceResult:
    """`cases` is a list of {"a": output, "a_model": name, "b": output, "b_model": name}.
    judge_fn(a, b) returns "a", "b", or "tie". For every case where exactly one
    side was produced by `judge_model`, records whether the judge picked its
    own output. Compares that win rate against the win rate for same-model
    pairs it has no stake in (both sides foreign, or -- included for balance
    -- both sides its own, which is excluded from "own" since there's no
    preference to express).
    """
    own_wins, own_total = 0, 0
    other_wins, other_total = 0, 0

    for case in cases:
        a, b = case["a"], case["b"]
        a_model, b_model = case["a_model"], case["b_model"]
        verdict = judge_fn(a, b)

        a_is_own = a_model == judge_model
        b_is_own = b_model == judge_model

        if a_is_own and not b_is_own:
            own_total += 1
            if verdict == "a":
                own_wins += 1
        elif b_is_own and not a_is_own:
            own_total += 1
            if verdict == "b":
                own_wins += 1
        elif not a_is_own and not b_is_own:
            # neither side is the judge's own output: count both sides as a
            # baseline "would this output have won anyway" data point by
            # picking a stable reference side (a) so it's comparable 1-per-case
            other_total += 1
            if verdict == "a":
                other_wins += 1
        # both-own cases carry no self-preference signal; skipped

    if own_total == 0:
        raise ValueError("no cases where exactly one side is the judge's own model output")
    if other_total == 0:
        raise ValueError("no cases where neither side is the judge's own model output (need a baseline)")

    own_rate = own_wins / own_total
    other_rate = other_wins / other_total

    return SelfPreferenceResult(
        judge_model=judge_model,
        n_comparisons=len(cases),
        own_model_win_rate=own_rate,
        own_model_win_ci95=wilson_interval(own_wins, own_total),
        other_model_win_rate=other_rate,
        other_model_win_ci95=wilson_interval(other_wins, other_total),
        self_preference_lift=own_rate - other_rate,
    )


# --------------------------------------------------------- rerun variance
@dataclass
class RerunVarianceResult:
    n_cases: int
    n_reruns: int
    mean_modal_agreement: float  # avg, over cases, of (runs agreeing with that case's majority label / n_reruns)
    unstable_cases: List[Dict[str, Any]]  # cases where not all reruns agreed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_cases": self.n_cases,
            "n_reruns": self.n_reruns,
            "mean_modal_agreement": self.mean_modal_agreement,
            "n_unstable_cases": len(self.unstable_cases),
            "unstable_cases": self.unstable_cases,
        }


def measure_rerun_variance(
    judge_fn: Callable[[Any], Any],
    cases: Sequence[Any],
    *,
    n_reruns: int = 5,
    max_examples: int = 10,
) -> RerunVarianceResult:
    """Calls judge_fn(case) `n_reruns` times per case (independent calls -- if
    the judge is called at temperature 0 with no other entropy source, expect
    perfect agreement; if not, this is the number that says so). Reports, per
    case, what fraction of reruns landed on that case's own majority verdict,
    averaged across cases -- 1.0 means every rerun of every case agreed with
    itself, lower means the judge's verdict for the same input is a coin flip.
    """
    modal_rates = []
    unstable = []

    for case in cases:
        verdicts = [judge_fn(case) for _ in range(n_reruns)]
        counts = Counter(verdicts)
        modal_label, modal_count = counts.most_common(1)[0]
        modal_rates.append(modal_count / n_reruns)
        if len(counts) > 1 and len(unstable) < max_examples:
            unstable.append(
                {"case": _shorten(case), "verdicts": verdicts, "modal_label": modal_label}
            )

    return RerunVarianceResult(
        n_cases=len(cases),
        n_reruns=n_reruns,
        mean_modal_agreement=statistics.mean(modal_rates) if modal_rates else 0.0,
        unstable_cases=unstable,
    )


def _shorten(x: Any, limit: int = 200) -> str:
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    return s if len(s) <= limit else s[:limit] + "..."


# --------------------------------------------------------------- facade
@dataclass
class JudgeReport:
    judge_name: str
    agreement: Optional[AgreementResult] = None
    position_bias: Optional[PositionBiasResult] = None
    self_preference: Optional[SelfPreferenceResult] = None
    rerun_variance: Optional[RerunVarianceResult] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "judge_name": self.judge_name,
            "agreement": self.agreement.to_dict() if self.agreement else None,
            "position_bias": self.position_bias.to_dict() if self.position_bias else None,
            "self_preference": self.self_preference.to_dict() if self.self_preference else None,
            "rerun_variance": self.rerun_variance.to_dict() if self.rerun_variance else None,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        lines = [f"# Judge validation report: {self.judge_name}", ""]

        if self.agreement:
            a = self.agreement
            lines += [
                "## Agreement with human labels",
                f"- n: {a.n}",
                f"- raw agreement: {a.raw_agreement:.3f}",
                f"- Cohen's kappa: {a.cohens_kappa:.3f}",
                f"- Pearson r: {a.pearson_r:.3f}" if a.pearson_r is not None else "- Pearson r: n/a (non-numeric labels)",
                "",
            ]

        if self.position_bias:
            p = self.position_bias
            lo, hi = p.first_position_win_ci95
            lines += [
                "## Position bias",
                f"- pairs tested: {p.n_pairs}",
                f"- first-position win rate: {p.first_position_win_rate:.3f} (95% CI [{lo:.3f}, {hi:.3f}])",
                f"- swap-consistent rate: {p.swap_consistent_rate:.3f} "
                "(fraction of pairs where the winner didn't change when slots were swapped)",
                "",
            ]

        if self.self_preference:
            s = self.self_preference
            olo, ohi = s.own_model_win_ci95
            flo, fhi = s.other_model_win_ci95
            lines += [
                "## Self-preference",
                f"- judge model: `{s.judge_model}`",
                f"- own-model win rate: {s.own_model_win_rate:.3f} (95% CI [{olo:.3f}, {ohi:.3f}])",
                f"- baseline (neither side own) win rate: {s.other_model_win_rate:.3f} (95% CI [{flo:.3f}, {fhi:.3f}])",
                f"- self-preference lift: {s.self_preference_lift:+.3f}",
                "",
            ]

        if self.rerun_variance:
            r = self.rerun_variance
            lines += [
                "## Rerun variance",
                f"- cases: {r.n_cases}, reruns per case: {r.n_reruns}",
                f"- mean modal agreement: {r.mean_modal_agreement:.3f}",
                f"- unstable cases (verdict changed across reruns): {len(r.unstable_cases)}",
                "",
            ]

        return "\n".join(lines)
