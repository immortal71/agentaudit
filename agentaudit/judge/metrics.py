"""Standalone statistics used by the judge validator. No numpy/scipy
dependency -- these are all small enough to implement directly and it keeps
the package installable with nothing but ``requests``.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple


def cohens_kappa(a: Sequence, b: Sequence) -> float:
    """Chance-corrected agreement between two labelers over the same items.

    1.0 = perfect agreement, 0.0 = exactly what you'd expect from each
    labeler's own label frequencies and pure chance, negative = worse than
    chance. This is the standard way to report "judge agrees with humans X%
    of the time" without that number being inflated by both labelers mostly
    picking the same common label (e.g. "pass") anyway.
    """
    if len(a) != len(b):
        raise ValueError("a and b must be the same length (paired labels)")
    n = len(a)
    if n == 0:
        raise ValueError("need at least one labeled item")

    observed_agreement = sum(1 for x, y in zip(a, b) if x == y) / n

    labels = sorted(set(a) | set(b), key=str)
    a_freq = Counter(a)
    b_freq = Counter(b)
    expected_agreement = sum((a_freq[l] / n) * (b_freq[l] / n) for l in labels)

    if expected_agreement >= 1.0:
        return 1.0 if observed_agreement >= 1.0 else 0.0
    return (observed_agreement - expected_agreement) / (1 - expected_agreement)


def raw_agreement(a: Sequence, b: Sequence) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("a and b must be the same nonzero length")
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def confusion_matrix(a: Sequence, b: Sequence) -> Dict[Tuple, int]:
    """Counts of (label_from_a, label_from_b) pairs."""
    counts: Dict[Tuple, int] = Counter()
    for x, y in zip(a, b):
        counts[(x, y)] += 1
    return dict(counts)


def pearson_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    if n != len(b) or n < 2:
        raise ValueError("need paired sequences of length >= 2")
    mean_a, mean_b = sum(a) / n, sum(b) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    denom = math.sqrt(var_a * var_b)
    if denom == 0:
        return 0.0
    return cov / denom


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% CI (default z) for a binomial proportion -- used so "judge picked
    position A 54% of the time" comes with an interval, since with a handful
    of pairs 54% vs 50% is noise, not evidence of bias."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z ** 2 / n
    center = p + z ** 2 / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    lo = (center - spread) / denom
    hi = (center + spread) / denom
    return (max(0.0, lo), min(1.0, hi))
