"""Runs the whole toolkit -- determinism, judge validator, contamination
scanner, control runner -- against the synthetic toy_benchmark.py and a
couple of small synthetic fixtures for the judge/contamination checks, and
writes a consolidated, fully reproducible report.

Run it with:

    python examples/demo_audit.py

Every number in the output was actually computed by running the code in this
repo just now -- nothing here is a canned/fabricated result. That's the point
of this script: it's the "does the toolkit actually work" proof, standing in
for the "tested on RCAgentBench" milestone from the original build plan (that
benchmark isn't available in this environment -- see the top-level README for
why this toy benchmark is the honest substitute).
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agentaudit.contamination import ContaminationScanner, InMemoryCorpus
from agentaudit.control import ControlRunner, no_op_baseline, regex_extract_baseline
from agentaudit.determinism import SubprocessDeterminismRunner
from agentaudit.judge import (
    measure_agreement,
    measure_position_bias,
    measure_rerun_variance,
    measure_self_preference,
)
from agentaudit.judge.validator import JudgeReport

from toy_benchmark import TASKS

REPORT_DIR = Path(__file__).parent.parent / "reports" / "self_audit"


def run_determinism_section(cassette_dir: Path) -> str:
    runner = SubprocessDeterminismRunner(benchmark="toy-benchmark", seed=1234, cassette_dir=str(cassette_dir))
    report = runner.run(
        [sys.executable, str(Path(__file__).parent / "toy_benchmark.py")],
        runs=5,
        score_regex=r"SCORE=([0-9.eE+-]+)",
    )
    (REPORT_DIR / "determinism.json").write_text(report.to_json())
    return report.to_markdown()


# ---------------------------------------------------------------- judge demo
# A deliberately flawed toy "LLM judge": grades pairwise free-text answers to
# TASKS, but (a) breaks ties by favoring whichever answer it saw first, and
# (b) gives a small unearned bonus to answers tagged as coming from its own
# model family. Neither flaw is hidden -- the point is to prove the judge
# validator's four measurements actually detect them.
_JUDGE_MODEL = "toy-judge-v1"


def _toy_judge_pairwise(a: str, b: str) -> str:
    def quality(x: str) -> float:
        # "quality" = how close the text's ending is to a real, on-topic answer
        return 1.0 if any(x.strip().endswith(t["expected"]) for t in TASKS) else 0.0

    qa, qb = quality(a), quality(b)
    if qa > qb:
        return "first"
    if qb > qa:
        return "second"
    return "first"  # tie-break bug: always favors position, not content


def _tag_as_own_model(text: str) -> str:
    return text + "."  # toy stand-in for a stylistic "own model" tell


def _toy_judge_self_preference(a: str, b: str) -> str:
    # Sees only the two candidate texts, same as a real pairwise judge would --
    # the bias is that it gives an unearned bonus to text bearing its own
    # model's stylistic marker, which is exactly how real self-preference
    # bugs show up (a judge that's subtly biased toward its own writing
    # style, not one that's literally told "this is my output").
    bonus_a = 0.15 if a.endswith(".") else 0.0
    bonus_b = 0.15 if b.endswith(".") else 0.0
    if bonus_a == bonus_b:
        return "a" if hash(a) % 2 == 0 else "b"  # no marker either way: coin flip
    return "a" if bonus_a > bonus_b else "b"


def _toy_judge_single(case, rng: random.Random) -> str:
    # A single-answer pass/fail judge with real rerun instability baked in on
    # borderline cases (simulates sampling temperature > 0).
    task, answer = case
    if answer.strip() == task["expected"]:
        return "pass"
    if answer.strip().lower() == task["expected"].lower():
        return rng.choice(["pass", "fail"])  # borderline case: judge flip-flops
    return "fail"


def run_judge_section() -> str:
    # Agreement: a small human-labeled sample vs the judge's pass/fail calls.
    rng = random.Random(7)
    human_sample = [
        (TASKS[0], TASKS[0]["expected"], "pass"),
        (TASKS[1], TASKS[1]["expected"], "pass"),
        (TASKS[2], TASKS[2]["expected"].upper(), "pass"),  # human is lenient on case
        (TASKS[3], "London", "fail"),
        (TASKS[4], TASKS[4]["expected"], "pass"),
        (TASKS[5], "wrong", "fail"),
    ]
    judge_labels = [_toy_judge_single((task, answer), random.Random(1)) for task, answer, _ in human_sample]
    human_labels = [h for _, _, h in human_sample]
    agreement = measure_agreement(judge_labels, human_labels)

    # Position bias: build pairs where content quality is genuinely tied, so
    # any first/second skew is purely positional.
    pairs = [(t["expected"], t["expected"] + " ") for t in TASKS]  # both equally (non-)matching
    position_bias = measure_position_bias(_toy_judge_pairwise, pairs)

    # Self-preference: half the comparisons pit the judge's own model against
    # a foreign one; half pit two foreign models against each other (baseline).
    cases = []
    for t in TASKS:
        cases.append(
            {
                "a": _tag_as_own_model(t["expected"]),
                "a_model": _JUDGE_MODEL,
                "b": t["expected"],
                "b_model": "other-model",
            }
        )
    for t in TASKS:
        cases.append({"a": t["expected"], "a_model": "model-x", "b": t["expected"] + "!", "b_model": "model-y"})
    self_pref = measure_self_preference(_toy_judge_self_preference, cases, judge_model=_JUDGE_MODEL)

    # Rerun variance: run the borderline (case-mismatch) cases repeatedly.
    borderline_cases = [(t, t["expected"].upper()) for t in TASKS[:4]]
    rerun = measure_rerun_variance(lambda c: _toy_judge_single(c, rng), borderline_cases, n_reruns=8)

    report = JudgeReport(
        judge_name=_JUDGE_MODEL,
        agreement=agreement,
        position_bias=position_bias,
        self_preference=self_pref,
        rerun_variance=rerun,
    )
    (REPORT_DIR / "judge.json").write_text(report.to_json())
    return report.to_markdown()


# ---------------------------------------------------------- contamination demo
def run_contamination_section() -> str:
    # Simulate one task's prompt having been scraped verbatim into a public
    # writeup (a realistic contamination vector), and leave the rest clean.
    corpus = InMemoryCorpus(
        docs=[
            (
                "blog-post-about-arithmetic-puzzles.md",
                f"Fun puzzle of the day: {TASKS[0]['prompt']} Try it before reading on!",
            ),
            ("unrelated-cooking-blog.md", "Today we're making a lovely tomato soup with fresh basil."),
        ],
        n=6,
    )
    scanner = ContaminationScanner(corpus, n=6, ngram_flag_threshold=0.5)
    tasks_for_scan = [{"id": t["id"], "text": t["prompt"]} for t in TASKS]
    report = scanner.scan_tasks(tasks_for_scan, corpus_description="toy corpus (2 docs, synthetic)")
    (REPORT_DIR / "contamination.json").write_text(report.to_json())
    return report.to_markdown()


# --------------------------------------------------------------- control demo
def run_control_section() -> str:
    def eval_fn(task, prediction):
        return 1.0 if (prediction or "").strip() == task["expected"] else 0.0

    baselines = [
        no_op_baseline(empty_value=""),
        regex_extract_baseline(r"answer is ([A-Za-z0-9]+)\.?", text_key="prompt"),
    ]
    runner = ControlRunner(eval_fn, benchmark="toy-benchmark")
    report = runner.run(TASKS, baselines, reference_score=0.875, suspicious_threshold=0.3)
    (REPORT_DIR / "control.json").write_text(report.to_json())
    return report.to_markdown()


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cassette_dir = REPORT_DIR / "cassettes"

    print("Running determinism harness against toy_benchmark.py (5 runs)...", file=sys.stderr)
    determinism_md = run_determinism_section(cassette_dir)

    print("Running judge validator against the toy judge...", file=sys.stderr)
    judge_md = run_judge_section()

    print("Running contamination scanner against a toy corpus...", file=sys.stderr)
    contamination_md = run_contamination_section()

    print("Running control runner (no-op + regex-extract baselines)...", file=sys.stderr)
    control_md = run_control_section()

    combined = "\n\n---\n\n".join([determinism_md, judge_md, contamination_md, control_md])
    (REPORT_DIR / "REPORT.md").write_text(
        "# agentaudit self-audit: toy_benchmark.py\n\n"
        "Every number below came from actually running this repo's code just now "
        "(`python examples/demo_audit.py`) -- see `examples/toy_benchmark.py` and "
        "`examples/demo_audit.py` for exactly how each fixture was built, including "
        "the flaws deliberately planted in it.\n\n---\n\n" + combined + "\n"
    )
    print(f"\nWrote {REPORT_DIR / 'REPORT.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
