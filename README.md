# agentaudit

A toolkit for auditing agent benchmarks, plus the audits themselves.

Benchmark numbers for LLM agents get reported and cited constantly with
almost no scrutiny of whether the number means what it claims to mean. This
repo is two things in one:

1. **A tool** that answers four questions about any agent benchmark, useful
   to anyone who doesn't care about the audits below:
   - **Determinism harness** -- wrap any benchmark run, pin every seed/clock/
     ordering source we can reach, record and replay HTTP traffic, and report
     how much the score moves across N nominally-identical runs, plus exactly
     where the leftover nondeterminism is coming from.
   - **Judge validator** -- if the benchmark uses an LLM grader, measure its
     agreement with human labels, position bias, self-preference, and rerun
     variance.
   - **Contamination scanner** -- substring and n-gram overlap between
     benchmark tasks and a corpus you point it at.
   - **Control runner** -- run the dumb baseline that shouldn't be able to
     solve the task, through the benchmark's own scoring function. If it
     scores well, the metric is measuring something other than what it
     claims to.
2. **An audit** of three real agent benchmarks (SWE-bench-lite, WebArena, and
   tau-bench) using the tool above, useful to anyone who won't install the
   tool but wants to know how much to trust those numbers.

MIT licensed, public from day one.

## Status

The toolkit (all four tools) is built, tested, and self-validated end to end
against a synthetic benchmark -- see [Self-audit demo](#self-audit-demo)
below for a report where every number is real and reproducible.

The three benchmark audits are **adapters + reproduction recipes only, not
yet run**: `benchmarks/{swebench_lite,webarena,tau_bench}/` and
`reports/{swebench_lite,webarena,tau_bench}/REPORT.md`. Actually running them
needs things this build didn't have on hand -- SWE-bench's per-instance
Docker containers, WebArena's hosted web app instances, and live LLM API
budget for both tau-bench's agent and its simulated user. The recipes are
exact; running them is the next step. See
[Why the three audits aren't run yet](#why-the-three-audits-arent-run-yet).

## Install

```bash
pip install -e ".[dev]"
```

Requires Python >= 3.9. Only hard dependency is `requests`; `httpx` and
`numpy` support activate automatically if those packages happen to be
installed in the environment you're auditing.

## Quickstart

### Determinism harness

Wraps an arbitrary shell command -- no code changes to the benchmark
required. Run 0 records; every run after that replays the same HTTP/tool
cassette under the same pinned seed, clock, and filesystem-ordering, so any
score difference across runs is a real nondeterminism leak, not "the LLM API
is stochastic" (the API responses were byte-identical across replay runs).

```bash
agentaudit determinism run \
  --benchmark my-benchmark --seed 1234 --runs 5 \
  --score-regex 'SCORE=([0-9.eE+-]+)' \
  -- python run_my_benchmark.py
```

Exits 0 if deterministic, 1 with a leak table otherwise. `--score-file
path/to/score.txt` works instead of `--score-regex` if your benchmark writes
its score to a file.

### Judge validator

Takes a live callable, not files -- there's no way around actually calling
the judge. Python API:

```python
from agentaudit.judge import measure_agreement, measure_position_bias, measure_self_preference, measure_rerun_variance

measure_agreement(judge_labels, human_labels)                 # Cohen's kappa, raw agreement, Pearson r
measure_position_bias(judge_fn, pairs)                        # judge_fn(x, y) -> "first"|"second"|"tie"
measure_self_preference(judge_fn, cases, judge_model="gpt-4o") # judge_fn(a, b) -> "a"|"b"|"tie"
measure_rerun_variance(judge_fn, cases, n_reruns=8)            # judge_fn(case) -> label
```

`agentaudit judge agreement --labels labels.jsonl` covers the file-shaped
agreement case from the CLI (JSONL rows of `{"judge": ..., "human": ...}`).

### Contamination scanner

```bash
agentaudit contamination scan \
  --tasks tasks.jsonl --corpus-dir ./my_corpus_sample \
  --n 13 --threshold 0.5
```

`tasks.jsonl`: one `{"id": ..., "text": ...}` row per task.
`--corpus-dir`: a local directory of text/code you suspect the benchmark
leaked into (there's no universal "the training corpus" to ship or download
here -- see `agentaudit/contamination/corpus.py` for how to point this at a
real search index instead of a local directory, if you have access to one).

### Control runner

Also a live-callable API, since it needs the benchmark's own scoring
function:

```python
from agentaudit.control import ControlRunner, no_op_baseline, regex_extract_baseline

runner = ControlRunner(eval_fn=my_benchmarks_scoring_function, benchmark="my-benchmark")
report = runner.run(
    tasks,
    baselines=[no_op_baseline(""), regex_extract_baseline(r"answer: (\w+)")],
    reference_score=0.62,  # your real agent's score, for comparison
)
print(report.to_markdown())
```

`agentaudit/control/baselines.py` ships generic ones (constant, no-op,
first-choice, random-choice, regex-extract, majority-label, length-heuristic);
`benchmarks/*/adapter.py` show benchmark-specific ones.

## Self-audit demo

```bash
python examples/demo_audit.py
```

Runs the whole toolkit against `examples/toy_benchmark.py`, a small synthetic
benchmark with two flaws deliberately built in (its prompts leak their own
answers; its scoring harness has a real, unpatchable thread-scheduling race),
and writes `reports/self_audit/REPORT.md` -- every number in it came from
that run, including the recorded HTTP cassette (`reports/self_audit/cassettes/`).
It's the "tested on a benchmark we know the answers to" proof, standing in
for the RCAgentBench milestone from the original build plan (not available in
this environment). What it actually found, last run:

- **Determinism**: zero HTTP-cassette leaks across 5 replayed runs, but the
  score still wasn't bit-identical (~1e-9 range) -- correctly attributed to
  the thread-race side channel, not the mock LLM calls.
- **Judge**: caught the planted position bias (winner flips on ~100% of
  swapped pairs, even though the raw first-position rate looks like an
  unbiased 50%) and the planted self-preference bias (+0.25 lift).
- **Contamination**: flagged exactly the one task whose prompt was planted
  into the toy corpus, and nothing else.
- **Control**: the no-op baseline scored 0 (not suspicious); the
  regex-extract baseline scored 100% (flagged), correctly catching that the
  toy benchmark's own prompts leak their answers.

## Architecture

```
agentaudit/
  determinism/   seeding, ordering, HTTP+tool record/replay cassette,
                 in-process harness, subprocess CLI wrapper
  judge/         agreement / position-bias / self-preference / rerun-variance
  contamination/ n-gram + substring scanner, pluggable corpus backends
  control/       baseline library + runner
  cli.py         `agentaudit determinism|contamination|judge ...`
benchmarks/      SWE-bench-lite / WebArena / tau-bench adapters
reports/         per-benchmark audit reports (+ the self-audit demo)
examples/        toy_benchmark.py + demo_audit.py
tests/           pytest suite -- 29 tests, all passing, no mocks-all-the-way-down
```

Design choices worth knowing about before you rely on this:

- **HTTP recording patches `requests.adapters.HTTPAdapter.send` and
  `httpx.Client.send`/`AsyncClient.send`**, not a raw socket layer. That
  covers `requests` directly and `httpx` underneath the OpenAI/Anthropic SDKs
  and most async agent frameworks, at a fraction of the code a fully general
  recorder (vcrpy-style) needs -- but it means a library on some other HTTP
  stack won't be captured. See `agentaudit/determinism/http_patch.py`.
- **A cassette miss doesn't crash the run.** If a replay run makes an HTTP or
  tool call that wasn't recorded, agentaudit logs a leak event and falls
  through to a real call so the run finishes and the leak still shows up in
  the report, instead of the whole audit dying on run 3 of 5.
- **`PYTHONHASHSEED` can only be fixed before interpreter start.** That's why
  the subprocess runner (the primary, "wraps any command" interface) spawns a
  fresh interpreter per run instead of doing everything in one long-lived
  process -- the in-process `DeterminismHarness` API exists for when your
  benchmark is a Python callable you can drive directly, but hash-seed
  pinning only works there if you set `PYTHONHASHSEED` before your own
  process started.
- **The contamination scanner is an exact, in-memory index** (see
  `agentaudit/contamination/corpus.py`), suited to a local corpus sample you
  point it at -- not a substitute for a real internet-scale n-gram index
  (infini-gram, the RedPajama/Dolma dedup tooling). Implement the
  `CorpusIndex` protocol against one of those if you have access.

## Why the three audits aren't run yet

Being straight about this rather than presenting placeholder numbers as
findings: SWE-bench-lite needs a Docker container built and run per instance
(300 instances in the lite split); WebArena needs its own hosted web app
instances (self-hosted or the maintainers' AMIs) driven by a real browser
agent; tau-bench needs live LLM API calls for both the agent under test and
its simulated user. None of that was available to build this repo. What *is*
here: working adapters with real dataset-schema parsing
(`benchmarks/*/adapter.py`), benchmark-specific control baselines, and exact
reproduction commands, plus report templates
(`reports/*/REPORT.md`) that say precisely what to fill in. Running them is
the natural next PR.

## Tests

```bash
pytest
```

29 tests, all currently passing. They're not mocked-to-uselessness: the
determinism tests spin up a real local HTTP server and a real subprocess and
check that a script that's *provably* flaky unwrapped comes out with zero
variance wrapped; the judge tests run measurement functions against
deliberately biased fake judges and check the bias gets caught; the
contamination tests scan a real (tiny) corpus; the control tests run baseline
predictions through a real scoring function.

## License

MIT -- see [LICENSE](LICENSE).
