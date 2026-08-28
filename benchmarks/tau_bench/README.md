# tau-bench adapter

Status: **adapter + reproduction recipe shipped, audit not yet run.** tau-bench
needs live LLM API calls for both the agent under test and its simulated
user, which this session has no API budget/keys for.

## What this checks

- **Determinism**: `agentaudit determinism run` wraps the whole
  agent-vs-simulated-user run. Because the user simulator is itself an LLM
  call in the loop, this is the benchmark of the three where HTTP
  record/replay matters most -- a fully replayed run pins both the agent's
  and the simulated user's responses, isolating whatever variance is left to
  the environment/scoring code itself.
- **Judge**: the simulated user is a judge-adjacent component even though
  tau-bench's actual pass/fail grading is programmatic (DB-state diffing).
  `agentaudit.judge.measure_rerun_variance` on the user simulator's messages
  for a fixed task quantifies how much a task's outcome depends on user-
  simulator sampling rather than agent quality -- see the note at the bottom
  of `adapter.py`.
- **Contamination**: `adapter.py:contamination_text()` extracts each task's
  `instruction`.
- **Control**: `adapter.py:DEFAULT_BASELINES` -- a no-tool-calls baseline and
  an immediate-apology baseline, both meant to score ~0 on any task that
  actually requires a database state change.

## Reproduction

See the commands at the bottom of `adapter.py`, and tau-bench's own setup
docs at https://github.com/sierra-research/tau-bench. Populate
`reports/tau_bench/REPORT.md` with real output once you've run it.
