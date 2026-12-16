"""Spot is retired: new spot launches are refused unless a stack turns them back on.

The definitive billing rules remove spot and preemption: once a run starts, no
host and no other customer can take its GPU away. The switch stays only so a
test stack can still exercise the old path until the spot code is deleted.
"""

from __future__ import annotations

import os


def _env_bool(name: str, default: str) -> bool:
    return os.environ.get(name, default).lower() in ("1", "true", "yes")


def spot_global_enabled() -> bool:
    """Whether a new spot launch is accepted. Off unless a stack sets it."""
    return _env_bool("XCELSIOR_SPOT_ENABLED", "false")


def spot_feature_status() -> dict:
    """Public status for UI and API callers."""
    enabled = spot_global_enabled()
    return {
        "enabled": enabled,
        "global_enabled": enabled,
        "message": (
            None
            if enabled
            else "Spot is retired. Launch on-demand: once a run starts, no host and no other customer can take its GPU away."
        ),
    }
