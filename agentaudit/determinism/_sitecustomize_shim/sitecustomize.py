"""Auto-imported by CPython at interpreter startup if this directory is on
sys.path (see `site` module docs). agentaudit's subprocess runner prepends
this directory to PYTHONPATH so patching is active before the target
benchmark script's own imports run.
"""
import os

if os.environ.get("AGENTAUDIT_ACTIVE") == "1":
    from agentaudit.determinism.autopatch import activate

    activate()
