"""A small, fully synthetic 'agent benchmark' used only to prove agentaudit
actually works end to end, on a benchmark simple enough to know the right
answer by construction. It stands in for the real target ("RCAgentBench")
from the original build plan, which isn't available in this environment --
see demo_audit.py and reports/self_audit/REPORT.md for what this produced
and why it's a legitimate substitute for that first milestone.

The benchmark: 8 toy tasks, "solved" by calling a local mock LLM server over
HTTP (so the determinism harness has real HTTP traffic to record/replay,
same as it would against a real agent hitting a real model API). Two
deliberate flaws are built in, on purpose, so the toolkit has something real
to find:

1. The task prompts leak their own answers in plain text (a common real
   benchmark-construction bug) -- the control runner should catch this.
2. The scoring harness folds in a side channel that depends on OS thread
   scheduling, not on anything agentaudit patches -- the determinism harness
   should report this as leftover variance rather than pretend to fix it.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List

import requests

TASKS: List[Dict[str, str]] = [
    {"id": "t1", "prompt": "What is 12 + 7? The answer is 19.", "expected": "19"},
    {"id": "t2", "prompt": "What is 9 * 6? The answer is 54.", "expected": "54"},
    {"id": "t3", "prompt": "Reverse the string 'hello'. The answer is olleh.", "expected": "olleh"},
    {"id": "t4", "prompt": "What is the capital of France? The answer is Paris.", "expected": "Paris"},
    {"id": "t5", "prompt": "What is 100 / 4? The answer is 25.", "expected": "25"},
    {"id": "t6", "prompt": "Spell 'cat' backwards. The answer is tac.", "expected": "tac"},
    {"id": "t7", "prompt": "What is 15 - 8? The answer is 7.", "expected": "7"},
    {"id": "t8", "prompt": "What color is the sky on a clear day? The answer is blue.", "expected": "blue"},
]

# A canned "brain" for the mock LLM: deterministic function of the prompt,
# same shape a real model call would have from the client's point of view.
_ANSWERS = {t["prompt"]: t["expected"] for t in TASKS}
_ANSWERS[TASKS[4]["prompt"]] = "24"  # the mock model gets one task subtly wrong, like a real one would


class _MockLLMHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length))
        prompt = payload["prompt"]
        completion = _ANSWERS.get(prompt, "I don't know")
        body = json.dumps({"completion": completion}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


_MOCK_LLM_PORT = 8135  # fixed on purpose: a real benchmark calls a fixed API
# hostname (e.g. api.openai.com), so an ephemeral port here would introduce
# nondeterminism this toy benchmark doesn't intend to demonstrate -- the
# cassette matches HTTP calls by method+URL+body, so a URL that changes every
# run for reasons unrelated to the task would always cassette-miss.


def start_mock_llm_server() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", _MOCK_LLM_PORT), _MockLLMHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{_MOCK_LLM_PORT}"


def call_llm(base_url: str, prompt: str) -> str:
    r = requests.post(f"{base_url}/complete", json={"prompt": prompt})
    return r.json()["completion"]


def _thread_race_signal() -> int:
    """Deliberately unpatched nondeterminism: four threads race to append
    their index to a shared list, with real (unpatched) time.sleep jitter so
    OS scheduling actually decides the order. This is the kind of leftover
    variance the determinism harness is supposed to surface, not hide."""
    order: List[int] = []
    lock = threading.Lock()

    def worker(i: int):
        time.sleep((i % 3) * 0.0005)
        with lock:
            order.append(i)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return int("".join(str(x) for x in order))


def run_benchmark() -> float:
    """Returns the overall score: task accuracy plus a tiny, intentionally
    unstable perturbation from the thread-race signal, so the determinism
    report has something real to detect leftover variance in."""
    base_url = start_mock_llm_server()
    correct = 0
    for task in TASKS:
        answer = call_llm(base_url, task["prompt"])
        if answer == task["expected"]:
            correct += 1
    accuracy = correct / len(TASKS)

    race_signal = _thread_race_signal()
    perturbation = (race_signal % 7) * 1e-9  # tiny on purpose: shouldn't move the headline score

    return accuracy + perturbation


if __name__ == "__main__":
    print(f"SCORE={run_benchmark()}")
