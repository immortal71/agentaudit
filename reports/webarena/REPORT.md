# WebArena audit -- NOT YET RUN

This is a template, not a result. Running the real audit needs WebArena's
hosted web app instances (self-hosted or the maintainers' AMIs) and a real
browser-driving agent -- outside what this environment provides. Filling this
in is tracked as the next step; see `benchmarks/webarena/README.md` for the
exact reproduction commands.

## 1. Determinism

```
$ agentaudit determinism run --benchmark webarena --runs 5 ...
```

- scores across N runs:
- stdev:
- leaks detected (kind, key, run):
- note: expect nonzero leftover variance from hosted-site state drift across
  replay runs, independent of anything agentaudit patches -- report it, don't
  chase it to zero.

## 2. Contamination

- corpus used:
- tasks flagged / total:

## 3. Control baselines

| baseline | mean success rate | % of real agent's score | suspicious |
|---|---|---|---|
| no-browser-actions | | | |
| immediate-refusal | | | |

## 4. Judge validator

N/A for the stock harness (programmatic string/URL/DOM matching) -- fill in
if auditing an LLM-graded WebArena variant.
