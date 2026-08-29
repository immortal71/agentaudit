# SWE-bench-lite audit -- NOT YET RUN

This is a template, not a result. Running the real audit needs the SWE-bench
Docker evaluation harness (one container build per instance) and a real
agent's predictions against the full 300-instance lite split -- outside the
compute budget available when this repo was built. Filling this in is
tracked as the next step; see `benchmarks/swebench_lite/README.md` for the
exact reproduction commands.

Fill in each section by running the commands in `benchmarks/swebench_lite/adapter.py`
and pasting the resulting `agentaudit` report output below.

## 1. Determinism

```
$ agentaudit determinism run --benchmark swebench-lite --runs 5 ...
```

- scores across N runs:
- stdev:
- leaks detected (kind, key, run):

## 2. Contamination

```
$ agentaudit contamination scan --tasks swebench_lite_tasks.jsonl --corpus-dir <your corpus> ...
```

- corpus used:
- tasks flagged / total:

## 3. Control baselines

| baseline | mean % resolved | % of real agent's score | suspicious |
|---|---|---|---|
| empty-patch | | | |
| diff-leaked-in-issue-text | | | |

## 4. Judge validator

N/A -- SWE-bench-lite's grading is unit-test pass/fail, not an LLM judge.
