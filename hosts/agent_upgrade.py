"""Sending a host the worker release this deployment serves.

One path for every sender: the admin rollout (``POST /api/admin/agent/rollout``),
the host panel's "Update the worker" button and Xcel AI's ``update_host_agent``.
Each sends the same ``upgrade_agent`` command, built from the signed manifest
the deployment serves (``routes.static.served_release``), and records the
rollout so the watchdog (``agent_rollout_watchdog``) checks the host took it
and asks for a rollback when it did not.
"""

from __future__ import annotations

import logging
import os
from typing import Any

log = logging.getLogger("xcelsior.agent_upgrade")

COMMAND = "upgrade_agent"


def release_args(release: dict | None = None) -> dict[str, Any]:
    """The ``upgrade_agent`` arguments for the served release."""
    if release is None:
        from routes.static import served_release

        release = served_release()
    version = str(release["version"])
    sha256 = str(release["files"]["worker_agent.py"])
    modules = {name: sha for name, sha in release["files"].items() if name != "worker_agent.py"}
    # Agents older than 2.6.0 install what the command names, so until none is
    # left the command still carries the release's own url and hashes for them.
    base = os.environ.get("XCELSIOR_BASE_URL", "https://xcelsior.ca").rstrip("/")
    return {
        "version": version,
        "url": f"{base}/static/worker_agent.py",
        "sha256": sha256,
        "min_version": version,
        "modules": modules,
    }


def update_pending(host_id: str) -> bool:
    """Whether the host already has an update waiting to be picked up."""
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        row = conn.execute(
            """SELECT 1 FROM agent_commands
                WHERE host_id = %s AND command = %s AND status IN ('pending', 'claimed')
                  AND expires_at > EXTRACT(EPOCH FROM NOW()) LIMIT 1""",
            (host_id, COMMAND),
        ).fetchone()
    return row is not None


def send(
    host_id: str,
    *,
    from_sha: str | None,
    created_by: str,
    args: dict[str, Any] | None = None,
) -> int:
    """Queue the upgrade for one host and record the rollout. Returns the command id.

    The rollout record is what lets the watchdog roll a bad update back; a
    failure to write it is logged and does not stop the update itself.
    """
    from routes.agent import enqueue_agent_command

    args = args or release_args()
    command_id = enqueue_agent_command(host_id, COMMAND, args=args, created_by=created_by)
    try:
        from db import pg_transaction

        with pg_transaction() as conn:
            conn.execute(
                "INSERT INTO agent_rollouts (host_id, from_sha, target_sha) VALUES (%s, %s, %s)",
                (host_id, from_sha or None, args["sha256"]),
            )
    except Exception as exc:
        log.warning("rollout: tracking insert failed host=%s: %s", host_id, exc)
    return command_id
