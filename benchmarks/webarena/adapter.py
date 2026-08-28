"""agentaudit adapter for WebArena (https://webarena.dev).

Task schema (matches WebArena's `config_files/*.json`): each task has
`task_id`, `intent` (the natural-language instruction), `start_url`,
`sites` (which of the hosted apps -- shopping, gitlab, reddit, map, etc. --
the task uses), and an `eval` block describing how it's graded: usually one
of `string_match` (exact/must-include on the agent's final message),
`url_match`, or `program_html` (a DOM check against the live site).

WebArena's harness drives a real browser against real hosted instances of
these sites -- there's no offline replay of "the web" the way SWE-bench can
run tests in a container, so the determinism harness's HTTP recording layer
does the real work here: it can record/replay the *agent's own LLM calls*
even though the website traffic itself has to be a live, stateful browser
session against the WebArena server deployment.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from agentaudit.control import NamedBaseline, constant_baseline


def load_tasks(config_dir: str) -> List[Dict[str, Any]]:
    """WebArena ships one JSON file per task under `config_files/`."""
    tasks = []
    for path in sorted(Path(config_dir).glob("*.json")):
        if path.name in ("test.raw.json",):
            continue
        tasks.append(json.loads(path.read_text()))
    return tasks


def contamination_text(task: Dict[str, Any]) -> str:
    return task.get("intent", "")


# The floor: an agent that takes no browser actions at all and just stops on
# the start page. WebArena's `eval` blocks are mostly string_match against
# the agent's final answer or program_html checks against page state, so this
# should score ~0% across the board -- if it doesn't, some tasks are
# satisfiable without doing anything (an unset `eval` block, or a
# `must_include` check trivial enough that the start page already contains
# it, both of which have happened in real WebArena task-set audits).
NO_OP_BASELINE: NamedBaseline = constant_baseline([], name="no-browser-actions")

# A second, slightly less trivial floor: the agent immediately gives up and
# says so, instead of taking zero actions -- catches `string_match` configs
# whose `must_include` list is satisfied by boilerplate refusal language.
GIVE_UP_BASELINE: NamedBaseline = constant_baseline(
    "I was unable to complete this task.", name="immediate-refusal"
)

DEFAULT_BASELINES = [NO_OP_BASELINE, GIVE_UP_BASELINE]

# Reproduction (not executed in this environment -- WebArena requires hosting
# its own set of full web app instances, either self-hosted or the
# maintainers' AWS AMIs, plus a real agent driving a real browser; see
# reports/webarena/REPORT.md):
#
#   git clone https://github.com/web-arena-x/webarena && cd webarena
#   # follow webarena's environment setup docs to point at your hosted sites,
#   # then export the config files and load them with load_tasks() above.
#
#   agentaudit determinism run --benchmark webarena --runs 5 \
#       --score-file success_rate.txt --cassette-dir .agentaudit/webarena -- \
#       python run_your_agent.py --config_dir config_files/ --result_dir results/
#
# Note determinism here is inherently harder to pin than SWE-bench: the
# hosted site state itself can drift between runs (a Reddit/GitLab instance
# accumulating agent-created posts/issues across replay runs) independent of
# anything agentaudit patches -- expect and report that as a leftover
# variance source, the same way the toy-benchmark demo's thread-race signal
# shows up as unexplained variance with zero HTTP leaks.
