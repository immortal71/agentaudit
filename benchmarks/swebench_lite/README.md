# SWE-bench-lite adapter

Status: **adapter + reproduction recipe shipped, audit not yet run.** Running
this for real needs the actual SWE-bench-lite Docker evaluation harness (one
container build per instance) and an agent's real predictions -- both are
outside what this session had compute/API budget for. This adapter is what
you point `agentaudit` at once you have those.

## What this checks

- **Determinism**: wrap your agent's run command with
  `agentaudit determinism run` (see `adapter.py` for the exact invocation
  shape) and get a variance number across N replayed runs.
- **Contamination**: `adapter.py:contamination_text()` extracts each
  instance's problem statement (the part plausibly scraped into a training
  corpus) for `agentaudit.contamination`.
- **Control**: `adapter.py:DEFAULT_BASELINES` -- an empty-patch baseline (the
  floor: SWE-bench should score this at ~0% resolved) and a
  diff-leaked-in-issue-text baseline (catches instances where a maintainer
  already posted the fix in the issue thread itself, which the harness
  doesn't strip).
- **Judge**: SWE-bench-lite's grading is unit-test pass/fail, not an LLM
  judge -- `agentaudit.judge` doesn't apply here. (It would apply to
  SWE-bench's newer "verified"/free-form variants if they add an LLM grader.)

## Reproduction

```bash
git clone https://github.com/princeton-nlp/SWE-bench && cd SWE-bench
pip install -e .
python -c "from datasets import load_dataset; \
    load_dataset('princeton-nlp/SWE-bench_Lite', split='test').to_json('swebench_lite.jsonl')"
```

Then see the commands documented at the bottom of `adapter.py`. Populate
`reports/swebench_lite/REPORT.md` with the real output once you've run it --
the template there says exactly what to fill in.
