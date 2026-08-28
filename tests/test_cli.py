import json
import sys
from pathlib import Path

from agentaudit.cli import main

FIXTURE = str(Path(__file__).parent / "fixtures" / "flaky_script.py")


def test_determinism_run_cli_end_to_end(tmp_path, capsys):
    exit_code = main(
        [
            "determinism",
            "run",
            "--benchmark",
            "cli-test",
            "--seed",
            "7",
            "--runs",
            "3",
            "--score-regex",
            r"SCORE=([0-9.eE+-]+)",
            "--cassette-dir",
            str(tmp_path),
            "--format",
            "json",
            "--",
            sys.executable,
            FIXTURE,
        ]
    )
    out = capsys.readouterr().out
    report = json.loads(out)
    assert exit_code == 0
    assert report["stdev"] == 0.0
    assert report["is_deterministic"] is True


def test_contamination_scan_cli_end_to_end(tmp_path, capsys):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc.py").write_text("def solve(x):\n    return x * 2 + 1\n")

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(json.dumps({"id": "t1", "text": "def solve(x):\n    return x * 2 + 1\n"}) + "\n")

    exit_code = main(
        [
            "contamination",
            "scan",
            "--tasks",
            str(tasks_file),
            "--corpus-dir",
            str(corpus_dir),
            "--n",
            "3",
            "--format",
            "json",
        ]
    )
    out = capsys.readouterr().out
    report = json.loads(out)
    assert exit_code == 1  # nonzero exit signals "flagged tasks found"
    assert report["n_flagged"] == 1


def test_judge_agreement_cli_end_to_end(tmp_path, capsys):
    labels_file = tmp_path / "labels.jsonl"
    labels_file.write_text(
        "\n".join(json.dumps({"judge": j, "human": h}) for j, h in [("pass", "pass"), ("fail", "fail")]) + "\n"
    )
    exit_code = main(["judge", "agreement", "--labels", str(labels_file)])
    out = capsys.readouterr().out
    result = json.loads(out)
    assert exit_code == 0
    assert result["raw_agreement"] == 1.0
    assert result["cohens_kappa"] == 1.0
