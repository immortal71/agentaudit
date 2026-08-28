"""Process-lifetime activation used by the subprocess `sitecustomize.py` shim
(see :mod:`agentaudit.determinism.runner`). Not meant to be imported directly
in-process code that wants the harness -- use
:class:`agentaudit.determinism.harness.DeterminismHarness` for that.

Controlled entirely by environment variables so it can be turned on for a
subprocess without touching that subprocess's own code:

- ``AGENTAUDIT_ACTIVE=1`` -- turn patching on at all
- ``AGENTAUDIT_CASSETTE=<path>`` -- cassette file to record to / replay from
- ``AGENTAUDIT_MODE=record|replay``
- ``AGENTAUDIT_SEED=<int>`` -- default 1234
- ``AGENTAUDIT_LEAKLOG=<path>`` -- where to dump leak events (JSON) at exit
"""
from __future__ import annotations

import atexit
import json
import os

from .cassette import Cassette
from .freeze import set_active_cassette
from .http_patch import HTTPRecorder
from .ordering import OrderingPatcher
from .seeding import DeterminismPatcher

_state = {}


def activate() -> None:
    if os.environ.get("AGENTAUDIT_ACTIVE") != "1":
        return
    if _state.get("active"):
        return  # idempotent; sitecustomize can be imported more than once

    cassette_path = os.environ["AGENTAUDIT_CASSETTE"]
    mode = os.environ["AGENTAUDIT_MODE"]
    seed = int(os.environ.get("AGENTAUDIT_SEED", "1234"))
    leaklog = os.environ.get("AGENTAUDIT_LEAKLOG")

    cassette = Cassette(cassette_path, mode=mode)
    set_active_cassette(cassette)

    det = DeterminismPatcher(seed=seed)
    det.apply()
    order = OrderingPatcher()
    order.apply()
    http = HTTPRecorder(cassette)
    http.apply()

    _state.update(active=True, cassette=cassette, det=det, order=order, http=http)

    def _shutdown():
        cassette.close()
        if leaklog:
            with open(leaklog, "w", encoding="utf-8") as fh:
                json.dump([l.to_dict() for l in cassette.leaks], fh, indent=2, sort_keys=True)

    atexit.register(_shutdown)
