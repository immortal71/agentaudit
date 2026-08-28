"""A tiny 'benchmark' used by test_runner.py: prints a score derived from
random/time/uuid/set-iteration, all of which agentaudit's subprocess patching
should pin, so this script's score should come out identical across replay
runs when run through SubprocessDeterminismRunner."""
import random
import time
import uuid

s = {"charlie", "alpha", "bravo"}  # set iteration order depends on PYTHONHASHSEED
order_signal = hash("".join(s)) % 1000  # varies with PYTHONHASHSEED unless pinned
score = random.random() + (time.time() % 1) + (uuid.uuid4().int % 100) / 100.0 + order_signal
print(f"SCORE={score}")
