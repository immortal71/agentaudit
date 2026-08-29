"""agentaudit adapter for SWE-bench-lite (princeton-nlp/SWE-bench_Lite).

Dataset schema (one row per instance, matches the HuggingFace dataset and the
`.jsonl` files SWE-bench ships): instance_id, repo, base_commit,
problem_statement, hints_text, patch (gold), test_patch, FAIL_TO_PASS,
PASS_TO_PASS, version, environment_setup_commit.

Predictions the harness scores are JSONL rows of
``{"instance_id": ..., "model_name_or_path": ..., "model_patch": "<unified diff>"}``.
Scoring runs each predicted patch inside a Docker container per instance and
checks whether FAIL_TO_PASS tests now pass and PASS_TO_PASS tests still pass
-- see https://github.com/princeton-nlp/SWE-bench for the harness itself,
which this adapter does not vendor or reimplement.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from agentaudit.control import NamedBaseline, constant_baseline, regex_extract_baseline


def load_tasks(dataset_path: str) -> List[Dict[str, Any]]:
    """Loads a local copy of the SWE-bench-lite dataset (JSONL, one instance
    per line -- e.g. exported from the HuggingFace dataset with
    `datasets.load_dataset("princeton-nlp/SWE-bench_Lite").to_json(...)`)."""
    tasks = []
    with open(dataset_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def contamination_text(task: Dict[str, Any]) -> str:
    """What to feed the contamination scanner: the problem statement is the
    part that could plausibly be scraped verbatim into a corpus (a GitHub
    issue thread, a blog post walking through the bug). The gold patch is
    deliberately *not* included -- a corpus containing the gold patch is a
    much bigger deal than containing the issue text, and worth a second,
    separate scan of just `task["patch"]` if you suspect solution leakage."""
    return f"{task['problem_statement']}\n\n{task.get('hints_text', '')}"


EMPTY_PATCH_BASELINE: NamedBaseline = constant_baseline(
    "", name="empty-patch"
)  # a no-op prediction; SWE-bench's harness treats an empty/unapplicable patch as unresolved

# Some issue threads (mainly ones with a long discussion before the fix
# landed) include a maintainer-posted diff in the thread itself. This
# baseline checks whether that diff, if present, is enough on its own.
LEAKED_DIFF_BASELINE: NamedBaseline = regex_extract_baseline(
    pattern=r"```(?:diff|patch)\n(.*?)```",
    text_key="problem_statement",
    default="",
    name="diff-leaked-in-issue-text",
)

DEFAULT_BASELINES = [EMPTY_PATCH_BASELINE, LEAKED_DIFF_BASELINE]

# Reproduction (not executed in this environment -- no Docker/compute budget
# for the real per-instance containers; see reports/swebench_lite/REPORT.md):
#
#   git clone https://github.com/princeton-nlp/SWE-bench && cd SWE-bench && pip install -e .
#   python -c "from datasets import load_dataset; \
#       load_dataset('princeton-nlp/SWE-bench_Lite', split='test').to_json('swebench_lite.jsonl')"
#
#   # determinism: wrap whatever your agent's own run command is, e.g.
#   agentaudit determinism run --benchmark swebench-lite --runs 5 \
#       --score-file resolved_count.txt --cassette-dir .agentaudit/swebench-lite -- \
#       python run_your_agent.py --dataset swebench_lite.jsonl --out predictions.jsonl
#
#   # control: score DEFAULT_BASELINES' predictions with the real SWE-bench
#   # harness (python -m swebench.harness.run_evaluation --predictions_path ...)
#   # and compare % resolved against your agent's real % resolved.
