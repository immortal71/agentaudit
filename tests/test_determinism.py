import os
import random
import time

import pytest
import requests

from agentaudit.determinism import DeterminismHarness
from agentaudit.determinism.ordering import OrderingPatcher
from agentaudit.determinism.seeding import DeterminismPatcher


def test_fully_deterministic_function_reports_zero_variance():
    def score_fn():
        return 0.75

    harness = DeterminismHarness(benchmark="const")
    report = harness.run(score_fn, runs=4)

    assert report.scores == [0.75, 0.75, 0.75, 0.75]
    assert report.stdev == 0.0
    assert report.is_deterministic
    assert report.all_leaks == []


def test_seed_pinning_makes_random_reproducible():
    results = []
    for _ in range(3):
        with DeterminismPatcher(seed=42):
            results.append(random.random())
    assert results[0] == results[1] == results[2]


def test_time_is_frozen_and_monotonic():
    with DeterminismPatcher(seed=1):
        t0 = time.time()
        t1 = time.time()
        assert t1 > t0  # advances deterministically, never stalls callers waiting for progress
        assert t1 - t0 == pytest.approx(0.001, abs=1e-6)


def test_ordering_patcher_sorts_listdir(tmp_path):
    for name in ["zeta", "alpha", "mu"]:
        (tmp_path / name).write_text("x")

    with OrderingPatcher():
        listed = os.listdir(tmp_path)
    assert listed == sorted(listed)


def test_harness_replays_http_traffic_without_hitting_server_again(counting_http_server):
    base_url, call_count = counting_http_server

    def score_fn():
        r = requests.get(f"{base_url}/task")
        body = r.json()
        return 1.0 if body["call_number"] == 1 else 0.0

    harness = DeterminismHarness(benchmark="http-replay")
    report = harness.run(score_fn, runs=3)

    # Run 0 recorded the real call (call_number == 1 -> score 1.0). Runs 1-2
    # replay the *same* recorded response instead of hitting the server again,
    # so they should also see call_number == 1 and score 1.0, and the server
    # should have been hit exactly once.
    assert report.scores == [1.0, 1.0, 1.0]
    assert call_count.get("/task") == 1
    assert report.all_leaks == []


def test_harness_flags_leak_when_replay_makes_an_unrecorded_call(counting_http_server):
    base_url, call_count = counting_http_server
    run_state = {"i": 0}

    def score_fn():
        # Deliberately nondeterministic: hits a *different* URL on the replay
        # run than it did on the record run, simulating e.g. a cache-busting
        # query param or a URL built from unpinned state.
        path = "/task" if run_state["i"] == 0 else "/task-different"
        run_state["i"] += 1
        r = requests.get(f"{base_url}{path}")
        return float(r.json()["call_number"])

    harness = DeterminismHarness(benchmark="http-leak")
    report = harness.run(score_fn, runs=2)

    assert len(report.all_leaks) == 1
    assert "/task-different" in report.all_leaks[0]["key"]
    assert not report.is_deterministic
