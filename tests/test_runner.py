import subprocess
import sys
from pathlib import Path

from agentaudit.determinism import SubprocessDeterminismRunner

FIXTURE = str(Path(__file__).parent / "fixtures" / "flaky_script.py")


def test_unwrapped_script_is_actually_flaky():
    """Sanity check: without agentaudit, this fixture script's score changes
    run to run (that's the whole point of it -- proves the harness below is
    doing something, not just measuring an already-deterministic script)."""
    scores = set()
    for _ in range(3):
        out = subprocess.run([sys.executable, FIXTURE], capture_output=True, text=True).stdout
        scores.add(out.strip())
    assert len(scores) > 1


def test_subprocess_runner_neutralizes_the_flakiness(tmp_path):
    runner = SubprocessDeterminismRunner(benchmark="flaky-script", seed=99, cassette_dir=str(tmp_path))
    report = runner.run(
        [sys.executable, FIXTURE],
        runs=4,
        score_regex=r"SCORE=([0-9.eE+-]+)",
    )

    assert report.stdev == 0.0, f"expected zero variance under replay, got scores={report.scores}"
    assert report.is_deterministic
    assert report.all_leaks == []
