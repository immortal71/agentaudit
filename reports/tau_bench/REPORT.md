# tau-bench audit -- NOT YET RUN

This is a template, not a result. Running the real audit needs live LLM API
calls for both the agent under test and tau-bench's simulated user -- outside
the API budget available when this repo was built. Filling this in is
tracked as the next step; see `benchmarks/tau_bench/README.md` for the exact
reproduction commands.

## 1. Determinism

```
$ agentaudit determinism run --benchmark tau-bench-retail --runs 5 ...
```

- scores across N runs:
- stdev:
- leaks detected (kind, key, run):

## 2. Judge validator (user-simulator rerun variance)

```python
measure_rerun_variance(call_user_simulator, fixed_tasks, n_reruns=8)
```

- mean modal agreement:
- unstable cases:

## 3. Contamination

- corpus used:
- tasks flagged / total:

## 4. Control baselines

| baseline | mean pass^1 | % of real agent's score | suspicious |
|---|---|---|---|
| no-tool-calls | | | |
| immediate-apology | | | |
