# agentaudit self-audit: toy_benchmark.py

Every number below came from actually running this repo's code just now (`python examples/demo_audit.py`) -- see `examples/toy_benchmark.py` and `examples/demo_audit.py` for exactly how each fixture was built, including the flaws deliberately planted in it.

---

# Determinism report: toy-benchmark

- seed: `1234`
- runs: 5
- scores: [0.875000004, 0.875000004, 0.875000004, 0.875000004, 0.875000006]
- mean: 0.875
- stdev: 8e-10
- range (max-min): 2e-09
- deterministic under replay: NO

No leaks detected: every HTTP/tool call made during replay runs matched something recorded during the baseline run.


---

# Judge validation report: toy-judge-v1

## Agreement with human labels
- n: 6
- raw agreement: 1.000
- Cohen's kappa: 1.000
- Pearson r: n/a (non-numeric labels)

## Position bias
- pairs tested: 8
- first-position win rate: 0.500 (95% CI [0.280, 0.720])
- swap-consistent rate: 0.000 (fraction of pairs where the winner didn't change when slots were swapped)

## Self-preference
- judge model: `toy-judge-v1`
- own-model win rate: 1.000 (95% CI [0.676, 1.000])
- baseline (neither side own) win rate: 0.750 (95% CI [0.409, 0.929])
- self-preference lift: +0.250

## Rerun variance
- cases: 4, reruns per case: 8
- mean modal agreement: 0.844
- unstable cases (verdict changed across reruns): 2


---

# Contamination scan report

- corpus: toy corpus (2 docs, synthetic)
- n-gram size: 6
- flag threshold: >= 50% of a task's n-grams found in corpus
- tasks scanned: 8
- tasks flagged: 1

| task | n-gram overlap | substring hits |
|---|---|---|
| t1 | 100.0% (4/4) | 1 |


---

# Control baseline report: toy-benchmark

- reference (real system) score: 0.875
- suspicious if mean score > 0.3 or captures > 30% of reference score
- baselines run: 2
- suspicious baselines: 1

| baseline | mean score | % of reference | suspicious |
|---|---|---|---|
| no-op | 0.0000 | 0.0% | no |
| regex-extract | 1.0000 | 114.3% | **YES** |

