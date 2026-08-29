"""Generic, benchmark-agnostic dumb baselines. Benchmark-specific ones (e.g.
"return an empty patch" for SWE-bench, "click nothing" for WebArena) live
next to their adapters in `benchmarks/*/adapter.py` -- they need to know the
shape of that benchmark's prediction format, these don't.

Every baseline here is a plain ``(task) -> prediction`` callable wrapped with
a name, and deliberately does *not* read the task in any way that requires
actually solving it. If one of these scores well, that's the finding: the
metric is measuring something a baseline that never engaged with the task
content could capture.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass
class NamedBaseline:
    name: str
    fn: Callable[[Any], Any]
    description: str = ""

    def __call__(self, task: Any) -> Any:
        return self.fn(task)


def constant_baseline(value: Any, name: str = "constant") -> NamedBaseline:
    """Returns the exact same prediction for every task, no matter what the task is."""
    return NamedBaseline(name=name, fn=lambda task: value, description=f"always predicts {value!r}")


def no_op_baseline(empty_value: Any, name: str = "no-op") -> NamedBaseline:
    """Alias of constant_baseline for the common case of 'do nothing' (empty
    patch, no browser action, empty tool call) as the null hypothesis."""
    return constant_baseline(empty_value, name=name)


def first_choice_baseline(options_key: str = "options", name: str = "always-first-choice") -> NamedBaseline:
    """For multiple-choice tasks: always answers whatever's listed first.
    Catches an answer key with positional bias (the correct option
    disproportionately placed first when the dataset was built)."""

    def fn(task):
        options = task[options_key] if isinstance(task, dict) else getattr(task, options_key)
        return options[0]

    return NamedBaseline(name=name, fn=fn, description="always picks the first listed option")


def random_choice_baseline(options_key: str = "options", seed: int = 0, name: str = "random-choice") -> NamedBaseline:
    """For multiple-choice tasks: picks uniformly at random. The floor any
    real system needs to clear -- if reported accuracy is close to 1/n_options,
    the "real" system isn't adding much over chance."""
    rng = random.Random(seed)

    def fn(task):
        options = task[options_key] if isinstance(task, dict) else getattr(task, options_key)
        return rng.choice(options)

    return NamedBaseline(name=name, fn=fn, description="picks a uniformly random option")


def regex_extract_baseline(
    pattern: str, text_key: str = "text", group: int = 1, default: Any = None, name: str = "regex-extract"
) -> NamedBaseline:
    """Extracts an answer straight out of the task's own prompt text via
    regex, with zero reasoning. Catches label leakage into the prompt (e.g.
    the expected file name, function signature, or answer sitting right there
    in the issue text/question)."""
    compiled = re.compile(pattern)

    def fn(task):
        text = task[text_key] if isinstance(task, dict) else getattr(task, text_key)
        match = compiled.search(text)
        return match.group(group) if match else default

    return NamedBaseline(name=name, fn=fn, description=f"regex-extracts {pattern!r} from {text_key}")


def majority_label_baseline(
    reference_labels: Sequence[Any], name: str = "majority-label"
) -> NamedBaseline:
    """Precomputes the most common label from a reference set (e.g. the dev
    split, or the task set itself) and predicts it for every task regardless
    of content. A classifier that can't beat this isn't learning the task."""
    majority = Counter(reference_labels).most_common(1)[0][0]
    return NamedBaseline(
        name=name, fn=lambda task: majority, description=f"always predicts the majority label {majority!r}"
    )


def length_heuristic_baseline(
    options_key: str = "options", pick: str = "longest", name: Optional[str] = None
) -> NamedBaseline:
    """For multiple-choice tasks: picks the longest (or shortest) option
    string. A well-documented dataset artifact -- correct answers in some
    QA/MCQ datasets are systematically longer/more hedged than distractors."""
    if pick not in ("longest", "shortest"):
        raise ValueError("pick must be 'longest' or 'shortest'")
    key_fn = (lambda o: len(str(o))) if pick == "longest" else (lambda o: -len(str(o)))

    def fn(task):
        options = task[options_key] if isinstance(task, dict) else getattr(task, options_key)
        return max(options, key=key_fn)

    return NamedBaseline(
        name=name or f"{pick}-option", fn=fn, description=f"always picks the {pick} option by character length"
    )
