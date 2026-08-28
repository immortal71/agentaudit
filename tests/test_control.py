import pytest

from agentaudit.control import (
    ControlRunner,
    constant_baseline,
    first_choice_baseline,
    majority_label_baseline,
    no_op_baseline,
    regex_extract_baseline,
)


def test_no_op_baseline_scores_zero_on_a_well_formed_benchmark():
    tasks = [{"id": i, "expected_patch": f"diff-{i}"} for i in range(5)]

    def eval_fn(task, prediction):
        return 1.0 if prediction == task["expected_patch"] else 0.0

    runner = ControlRunner(eval_fn, benchmark="toy-swe")
    report = runner.run(tasks, [no_op_baseline(empty_value="")])

    assert report.results[0].mean_score == 0.0
    assert not report.results[0].suspicious


def test_regex_extract_baseline_catches_label_leakage():
    # The "expected answer" is literally quoted in the prompt text -- a real
    # dataset construction bug this baseline is designed to catch.
    tasks = [
        {"id": 1, "text": "What is 2+2? The answer is 4.", "answer": "4"},
        {"id": 2, "text": "What is 3+3? The answer is 6.", "answer": "6"},
    ]

    def eval_fn(task, prediction):
        return 1.0 if prediction == task["answer"] else 0.0

    baseline = regex_extract_baseline(r"answer is (\d+)", text_key="text")
    runner = ControlRunner(eval_fn, benchmark="leaky-qa")
    report = runner.run(tasks, [baseline], suspicious_threshold=0.5)

    assert report.results[0].mean_score == pytest.approx(1.0)
    assert report.results[0].suspicious


def test_first_choice_baseline_flags_positionally_biased_answer_key():
    tasks = [{"id": i, "options": ["correct", "wrong1", "wrong2"], "answer_index": 0} for i in range(10)]

    def eval_fn(task, prediction):
        return 1.0 if prediction == task["options"][task["answer_index"]] else 0.0

    runner = ControlRunner(eval_fn, benchmark="biased-mcq")
    report = runner.run(tasks, [first_choice_baseline()], suspicious_threshold=0.5)

    assert report.results[0].mean_score == pytest.approx(1.0)
    assert report.results[0].suspicious


def test_reference_fraction_flags_a_baseline_close_to_the_real_system():
    tasks = list(range(10))

    def eval_fn(task, prediction):
        return 0.4  # constant baseline "coincidentally" scores 0.4 on every task

    runner = ControlRunner(eval_fn, benchmark="gameable")
    report = runner.run(
        tasks,
        [constant_baseline("x")],
        reference_score=0.5,  # the "real" agent only does a bit better than the dumb baseline
        reference_fraction_threshold=0.3,
    )
    result = report.results[0]
    assert result.fraction_of_reference == pytest.approx(0.8)
    assert result.suspicious


def test_majority_label_baseline_uses_precomputed_majority():
    labels = ["yes", "yes", "yes", "no"]
    baseline = majority_label_baseline(labels)
    assert baseline({"anything": True}) == "yes"
