# WebArena adapter

Status: **adapter + reproduction recipe shipped, audit not yet run.** WebArena
needs its own hosted web app instances (self-hosted or the maintainers' AMIs)
and a real browser-driving agent -- neither is available in this environment.

## What this checks

- **Determinism**: same `agentaudit determinism run` wrapper as the other
  adapters, with one important caveat documented in `adapter.py`: the hosted
  site state itself (a GitLab/Reddit instance accumulating posts across
  replay runs) can drift independent of anything agentaudit patches. Expect
  and report that as leftover variance, don't expect a clean zero.
- **Contamination**: `adapter.py:contamination_text()` extracts each task's
  `intent` string.
- **Control**: `adapter.py:DEFAULT_BASELINES` -- a zero-actions baseline and
  an immediate-refusal baseline, both meant to score ~0%. WebArena's public
  eval configs have had known issues with `eval` blocks that are trivially
  satisfiable (an empty `must_include`, a `program_html` check that passes on
  the site's default state) -- these baselines are how you'd catch that in a
  given config snapshot.
- **Judge**: WebArena's default eval is programmatic (string/URL/DOM match),
  not an LLM judge, so `agentaudit.judge` doesn't apply to the stock harness.
  It would apply if you're using an LLM-graded variant.

## Reproduction

See the commands at the bottom of `adapter.py`, and WebArena's own
environment setup docs at https://github.com/web-arena-x/webarena for hosting
the task sites. Populate `reports/webarena/REPORT.md` with real output once
you've run it.
