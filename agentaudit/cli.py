"""Command-line entry point: `agentaudit <tool> <command> ...`.

Only the parts of the toolkit with a clean file-in/file-out shape get a CLI
surface here -- `determinism run` (wraps an arbitrary shell command) and
`contamination scan` (tasks file + corpus dir) and `judge agreement` (two
columns of labels). The judge validator's position-bias/self-preference/
rerun-variance measurements and the control runner both fundamentally need a
live callable (an actual judge model call, an actual scoring function) as
input, not files, so those stay a Python API -- see README.md for usage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .contamination import ContaminationScanner, LocalDirectoryCorpus
from .determinism import BenchmarkRunError, SubprocessDeterminismRunner
from .judge import measure_agreement


def _write_report(report, out: str | None, fmt: str) -> None:
    text = report.to_markdown() if fmt == "markdown" else report.to_json()
    if out:
        Path(out).write_text(text)
        print(f"wrote {fmt} report to {out}", file=sys.stderr)
    else:
        print(text)


def _cmd_determinism_run(args: argparse.Namespace) -> int:
    runner = SubprocessDeterminismRunner(
        benchmark=args.benchmark, seed=args.seed, cassette_dir=args.cassette_dir
    )
    try:
        report = runner.run(
            args.command,
            runs=args.runs,
            score_regex=args.score_regex,
            score_file=args.score_file,
            cwd=args.cwd,
            timeout=args.timeout,
        )
    except BenchmarkRunError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    _write_report(report, args.out, args.format)
    print(
        f"\n{report.benchmark}: {len(report.scores)} runs, scores={report.scores}, "
        f"stdev={report.stdev:.6f}, leaks={len(report.all_leaks)}",
        file=sys.stderr,
    )
    return 1 if not report.is_deterministic else 0


def _cmd_contamination_scan(args: argparse.Namespace) -> int:
    corpus = LocalDirectoryCorpus(args.corpus_dir, n=args.n)
    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    scanner = ContaminationScanner(corpus, n=args.n, ngram_flag_threshold=args.threshold)
    report = scanner.scan_tasks(tasks, corpus_description=args.corpus_dir)
    _write_report(report, args.out, args.format)
    print(f"\n{report.n_flagged}/{len(report.results)} tasks flagged", file=sys.stderr)
    return 1 if report.n_flagged else 0


def _cmd_judge_agreement(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.labels).read_text().splitlines() if line.strip()]
    judge_labels = [r["judge"] for r in rows]
    human_labels = [r["human"] for r in rows]
    result = measure_agreement(judge_labels, human_labels)
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentaudit", description="Agent benchmark audit toolkit")
    sub = parser.add_subparsers(dest="tool", required=True)

    det = sub.add_parser("determinism", help="determinism harness")
    det_sub = det.add_subparsers(dest="action", required=True)
    run = det_sub.add_parser("run", help="wrap an arbitrary benchmark command and measure score variance")
    run.add_argument("--benchmark", required=True, help="name for this run, used in the report and cassette filename")
    run.add_argument("--seed", type=int, default=1234)
    run.add_argument("--runs", type=int, default=5, help="run 0 records, runs 1..N-1 replay")
    run.add_argument("--score-regex", help="regex with one capture group applied to combined stdout+stderr")
    run.add_argument("--score-file", help="path the command writes its score to, read after each run")
    run.add_argument("--cassette-dir", help="where to store the HTTP/tool cassette + leak logs")
    run.add_argument("--cwd", help="working directory for the command")
    run.add_argument("--timeout", type=float, help="per-run timeout in seconds")
    run.add_argument("--out", help="file to write the report to (default: stdout)")
    run.add_argument("--format", choices=["markdown", "json"], default="markdown")
    run.add_argument("command", nargs=argparse.REMAINDER, help="-- <command to run>")
    run.set_defaults(func=_cmd_determinism_run)

    cont = sub.add_parser("contamination", help="contamination scanner")
    cont_sub = cont.add_subparsers(dest="action", required=True)
    scan = cont_sub.add_parser("scan", help="scan benchmark tasks against a local corpus directory")
    scan.add_argument("--tasks", required=True, help="JSONL file of {\"id\": ..., \"text\": ...} rows")
    scan.add_argument("--corpus-dir", required=True, help="local directory of corpus text/code files")
    scan.add_argument("--n", type=int, default=13, help="n-gram size")
    scan.add_argument("--threshold", type=float, default=0.5, help="n-gram overlap ratio that flags a task")
    scan.add_argument("--out", help="file to write the report to (default: stdout)")
    scan.add_argument("--format", choices=["markdown", "json"], default="markdown")
    scan.set_defaults(func=_cmd_contamination_scan)

    judge = sub.add_parser("judge", help="judge validator (file-shaped commands only; see README for the rest)")
    judge_sub = judge.add_subparsers(dest="action", required=True)
    agreement = judge_sub.add_parser("agreement", help="agreement between judge labels and human labels")
    agreement.add_argument("--labels", required=True, help="JSONL file of {\"judge\": ..., \"human\": ...} rows")
    agreement.set_defaults(func=_cmd_judge_agreement)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "func"):
        # argparse.REMAINDER keeps a leading "--" if the user typed one; drop it.
        if getattr(args, "command", None) and isinstance(args.command, list) and args.command[:1] == ["--"]:
            args.command = args.command[1:]
        return args.func(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
