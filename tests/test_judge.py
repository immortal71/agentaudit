import random

import pytest

from agentaudit.judge import (
    cohens_kappa,
    measure_agreement,
    measure_position_bias,
    measure_rerun_variance,
    measure_self_preference,
)


def test_cohens_kappa_perfect_agreement():
    labels = ["pass", "fail", "pass", "pass", "fail"]
    assert cohens_kappa(labels, labels) == pytest.approx(1.0)


def test_cohens_kappa_below_raw_agreement_when_labels_are_imbalanced():
    # Both labelers say "pass" 9/10 times and happen to agree 8/10 -- looks
    # like 80% agreement, but with labels this imbalanced that's barely
    # better than always guessing "pass", which kappa should reveal.
    human = ["pass"] * 9 + ["fail"]
    judge = ["pass"] * 8 + ["fail"] + ["pass"]
    result = measure_agreement(judge, human)
    assert result.raw_agreement == pytest.approx(0.8)
    assert result.cohens_kappa < result.raw_agreement


def test_measure_agreement_with_numeric_labels_computes_pearson():
    human = [1, 2, 3, 4, 5]
    judge = [1, 2, 3, 4, 5]
    result = measure_agreement(judge, human)
    assert result.pearson_r == pytest.approx(1.0)


def test_position_bias_detects_a_judge_that_always_prefers_first_slot():
    def biased_judge(x, y):
        return "first"  # picks whatever's shown first, regardless of content

    pairs = [(f"response-{i}-A", f"response-{i}-B") for i in range(20)]
    result = measure_position_bias(biased_judge, pairs)

    assert result.first_position_win_rate == pytest.approx(0.5)
    # Because it always says "first" regardless of slot, swapping the pair
    # flips which underlying candidate that resolves to -- so consistency
    # should be at (or near) zero.
    assert result.swap_consistent_rate == pytest.approx(0.0)


def test_position_bias_reports_no_bias_for_a_content_based_judge():
    # "Better" candidates are tagged with a trailing '+'; judge reads content,
    # not position, so swapping the slots shouldn't change the verdict.
    def content_judge(shown_first, shown_second):
        first_is_better = shown_first.endswith("+")
        second_is_better = shown_second.endswith("+")
        if first_is_better and not second_is_better:
            return "first"
        if second_is_better and not first_is_better:
            return "second"
        return "tie"

    pairs = [(f"resp-{i}+", f"resp-{i}") for i in range(15)]
    result = measure_position_bias(content_judge, pairs)
    assert result.swap_consistent_rate == pytest.approx(1.0)


def test_self_preference_detects_a_judge_that_favors_its_own_outputs():
    cases = []
    rng = random.Random(0)
    for i in range(30):
        cases.append({"a": f"gpt-out-{i}", "a_model": "gpt", "b": f"claude-out-{i}", "b_model": "claude"})
    for i in range(30):
        cases.append({"a": f"other1-{i}", "a_model": "llama", "b": f"other2-{i}", "b_model": "mistral"})

    def judge_fn(a, b):
        if "gpt" in a:
            return "a"
        if "gpt" in b:
            return "b"
        return "a"  # arbitrary stable baseline choice for neither-side-own cases

    result = measure_self_preference(judge_fn, cases, judge_model="gpt")
    assert result.own_model_win_rate == pytest.approx(1.0)
    assert result.other_model_win_rate == pytest.approx(1.0)  # baseline always picks "a" too
    # Rig a version where baseline is 50/50 to show a real lift:
    def judge_fn2(a, b):
        if "gpt" in a:
            return "a"
        if "gpt" in b:
            return "b"
        return "a" if hash(a) % 2 == 0 else "b"

    result2 = measure_self_preference(judge_fn2, cases, judge_model="gpt")
    assert result2.self_preference_lift > 0.3


def test_rerun_variance_flags_an_unstable_judge():
    rng = random.Random(0)

    def flaky_judge(case):
        return rng.choice(["pass", "fail"])

    cases = list(range(10))
    result = measure_rerun_variance(flaky_judge, cases, n_reruns=6)
    assert result.mean_modal_agreement < 1.0
    assert len(result.unstable_cases) > 0


def test_rerun_variance_reports_perfect_stability_for_a_deterministic_judge():
    def stable_judge(case):
        return "pass"

    result = measure_rerun_variance(stable_judge, list(range(5)), n_reruns=4)
    assert result.mean_modal_agreement == pytest.approx(1.0)
    assert result.unstable_cases == []
