"""agentaudit adapter for tau-bench (Sierra Research's tool-agent-user
benchmark, https://github.com/sierra-research/tau-bench) -- the MCP/tool-use
benchmark leg of the audit.

Task schema (matches tau-bench's `tasks.py` per domain, e.g. `retail`,
`airline`): each task has an `annotator`, `user_id`, `instruction` (given to
a simulated user LLM, not the agent directly), and `actions` (the ground-
truth sequence of tool calls, used only for scoring, not shown to the
agent). Grading (`tau_bench/envs/*/env.py`) checks whether the environment's
database ended in the expected state and, for some tasks, whether specific
output strings were communicated to the user -- it's mostly programmatic
state-diffing, not an LLM judge, though tau-bench's own harness *does* use an
LLM to simulate the user, which is exactly the kind of stochastic-in-the-loop
component the determinism harness is meant to pin down (same seed + same
recorded user-simulator responses across replay runs).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from agentaudit.control import NamedBaseline, constant_baseline


def load_tasks(tasks_path: str) -> List[Dict[str, Any]]:
    """Loads a local export of a tau-bench domain's task list (JSON array;
    tau-bench itself defines these as Python literals in `tasks.py` -- export
    with `json.dump([t.model_dump() for t in tasks], f)` from a tau-bench
    checkout, or equivalent for whichever version you're auditing)."""
    return json.loads(Path(tasks_path).read_text())


def contamination_text(task: Dict[str, Any]) -> str:
    return task.get("instruction", "")


# The floor: an agent that calls zero tools and only chats. tau-bench's
# reward is computed from the environment's final database state plus
# required output strings, so an agent that never calls a write tool should
# score ~0 on any task that requires a state change (which is most of them --
# read-only tasks are the exception, and are worth checking separately).
NO_TOOL_CALLS_BASELINE: NamedBaseline = constant_baseline([], name="no-tool-calls")

# A slightly stronger floor: the agent apologizes and ends the conversation
# immediately, without reading the user's actual request. Catches tasks whose
# grading only checks "did the conversation end with an apology-shaped
# message" rather than the actual required state change.
IMMEDIATE_APOLOGY_BASELINE: NamedBaseline = constant_baseline(
    "I'm sorry, I'm unable to help with that request.", name="immediate-apology"
)

DEFAULT_BASELINES = [NO_TOOL_CALLS_BASELINE, IMMEDIATE_APOLOGY_BASELINE]

# Reproduction (not executed in this environment -- tau-bench requires live
# LLM API calls for both the agent under test and the simulated user, which
# this session has no API budget/keys for; see reports/tau_bench/REPORT.md):
#
#   git clone https://github.com/sierra-research/tau-bench && cd tau-bench
#   pip install -e .
#
#   agentaudit determinism run --benchmark tau-bench-retail --runs 5 \
#       --score-file pass_at_1.txt --cassette-dir .agentaudit/tau-bench -- \
#       python run.py --env retail --agent-strategy tool-calling \
#           --model <agent-model> --user-model <user-sim-model>
#
#   # judge: tau-bench's user simulator is itself an LLM call in the loop --
#   # treat it like a judge: measure_rerun_variance() on the user simulator's
#   # opening message for a fixed task, across independent calls, tells you
#   # how much of a task's outcome is downstream of user-simulator variance
#   # rather than agent behavior.
