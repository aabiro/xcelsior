"""People, machines and jobs for the pod rack tests.

Accounts, hosts and their GPUs are written straight to the database, each
with a unique id, and removed with everything they own. A host is fresh (its
worker reported just now) and, unless asked otherwise, verified with all seven
checks passing and a re-check scheduled a day out, so its GPUs read as idle
until a test changes one fact.
"""

from __future__ import annotations

import json
import os
import time
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from db import UserStore, _get_pg_pool  # noqa: E402
from tests.native_jobs import admit_fixture_job, insert_schedulable_host  # noqa: E402

CHECKS = (
    "gpu_identity",
    "cuda_readiness",
    "pcie_bandwidth",
    "thermal_stability",
    "network_quality",
    "allocatable_vram",
    "security_posture",
)


def pool():
    return _get_pg_pool()


class World:
    """Everything one test made, removed in :meth:`clean`."""

    def __init__(self) -> None:
        self.users: list[str] = []
        self.hosts: list[str] = []
        self.jobs: list[str] = []
        #: GPU models this world named; a spot recompute records a price for
        #: each, so cleanup removes those rows too.
        self.models: set[str] = set()

    def person(self, *, public: bool | None = True, handle: bool = True) -> dict:
        tag = uuid.uuid4().hex[:12]
        user_id = f"user-pod-{tag}"
        email = f"pod-{tag}@example.com"
        username = f"pod-{tag}" if handle else None
        with pool().connection() as conn:
            conn.execute(
                "INSERT INTO users (email, user_id, created_at, username) VALUES (%s, %s, %s, %s)",
                (email, user_id, time.time(), username),
            )
            if public is not None:
                conn.execute(
                    "INSERT INTO user_profiles (user_id, is_public) VALUES (%s, %s)",
                    (user_id, public),
                )
            conn.commit()
        self.users.append(user_id)
        token = f"sess-pod-{uuid.uuid4().hex}"
        UserStore.create_session(
            {"token": token, "user_id": user_id, "expires_at": time.time() + 3600}
        )
        return {
            "user_id": user_id,
            "email": email,
            "handle": username,
            "headers": {"Authorization": f"Bearer {token}"},
        }

    def host(
        self,
        owner: dict,
        *,
        gpus: int = 2,
        model: str | None = None,
        verified: bool = True,
        observed: bool = True,
        payload: dict | None = None,
        checks_passing: int = 7,
    ) -> tuple[str, list[str]]:
        host_id = f"h-pod-{uuid.uuid4().hex[:10]}"
        model = model or f"NVIDIA GeForce RTX 4090 pod-{uuid.uuid4().hex[:6]}"
        self.models.add(model)
        now = time.time()
        with pool().connection() as conn:
            insert_schedulable_host(
                conn,
                host_id,
                model=model,
                gpus=gpus,
                payload={
                    "owner": owner["user_id"],
                    "hostname": f"rig-{host_id[-4:]}",
                    **(payload or {}),
                },
                observed=observed,
            )
            # The host names its owner in one column (migration 185); the
            # fixture writes the test-wide owner, so this host is the person's.
            conn.execute(
                "UPDATE hosts SET owner_user_id=%s WHERE host_id=%s",
                (owner["user_id"], host_id),
            )
            checks = [
                {
                    "check_name": name,
                    "passed": i < checks_passing,
                    "status": "pass" if i < checks_passing else "fail",
                }
                for i, name in enumerate(CHECKS)
            ]
            conn.execute(
                """INSERT INTO host_verifications
                       (host_id, verification_id, state, verified_at, last_check_at,
                        next_check_at, checks)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (
                    host_id,
                    uuid.uuid4().hex[:12],
                    "verified" if verified else "unverified",
                    now if verified else None,
                    now,
                    now + 86400,
                    json.dumps(checks),
                ),
            )
            devices = [
                str(r[0])
                for r in conn.execute(
                    "SELECT gpu_device_id FROM host_gpu_devices WHERE host_id=%s ORDER BY gpu_uuid",
                    (host_id,),
                ).fetchall()
            ]
            conn.commit()
        self.hosts.append(host_id)
        return host_id, devices

    def rack(self, owner: dict, bays: dict[int, str]) -> None:
        with pool().connection() as conn:
            for bay, gpu in bays.items():
                conn.execute(
                    "INSERT INTO gpu_rack_bays (gpu_device_id, user_id, bay) VALUES (%s::uuid, %s, %s)",
                    (gpu, owner["user_id"], bay),
                )
            conn.commit()

    def busy(self, gpu: str, *, renter: str, model_tag: str) -> str:
        """Put a running job on exactly this GPU, through the scheduler."""
        from control_plane.scheduler.config import SchedulerConfig, SchedulerMode
        from control_plane.scheduler.service import SchedulerService

        with pool().connection() as conn:
            host_id = str(
                conn.execute(
                    "SELECT host_id FROM host_gpu_devices WHERE gpu_device_id=%s::uuid", (gpu,)
                ).fetchone()[0]
            )
        job_id = f"j-pod-{uuid.uuid4().hex[:10]}"
        payload = {
            "name": job_id,
            "gpu_model": model_tag.lower(),
            "preferred_host_id": host_id,
            "pinned_gpu_device_id": gpu,
        }
        with pool().connection() as conn:
            conn.execute(
                """INSERT INTO jobs (job_id, status, priority, submitted_at, payload, owner_id,
                                     phase, desired_state, queued_at, effective_priority)
                   VALUES (%s, 'queued', 0, %s, %s, %s, 'pending', 'running', now(), 0)""",
                (job_id, time.time(), json.dumps(payload), renter),
            )
            admit_fixture_job(conn, job_id)
            conn.commit()
        self.jobs.append(job_id)
        cfg = SchedulerConfig(
            mode=SchedulerMode.CANARY,
            replica_id=f"pod-{uuid.uuid4().hex[:8]}",
            canary_gpu_models=frozenset({model_tag.lower()}),
            canary_host_ids=frozenset({host_id.lower()}),
        )
        report = SchedulerService(cfg).tick()
        assert [r.job_id for r in report.placements] == [job_id], report
        with pool().connection() as conn:
            conn.execute(
                """UPDATE job_attempts SET started_at = now()
                    WHERE attempt_id = (SELECT active_attempt_id FROM jobs WHERE job_id=%s)""",
                (job_id,),
            )
            conn.commit()
        return job_id

    def clean(self) -> None:
        with pool().connection() as conn:
            for job_id in self.jobs:
                conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (job_id,))
                conn.execute("DELETE FROM agent_commands WHERE job_id=%s", (job_id,))
                conn.execute("DELETE FROM jobs WHERE job_id=%s", (job_id,))
            for table in (
                "host_verifications",
                "verification_history",
                "benchmarks",
                "sla_downtime",
                "telemetry_latest",
            ):
                conn.execute(f"DELETE FROM {table} WHERE host_id = ANY(%s)", (self.hosts,))
            conn.execute("DELETE FROM hosts WHERE host_id = ANY(%s)", (self.hosts,))
            # A price recorded while this world's host was listed outlives it,
            # and /spot-prices then quotes a model with no host at two rates.
            from spot_pricing import _canonical_gpu_model

            names = sorted(self.models | {_canonical_gpu_model(m) for m in self.models})
            conn.execute("DELETE FROM spot_price_history WHERE gpu_model = ANY(%s)", (names,))
            conn.execute("DELETE FROM users WHERE user_id = ANY(%s)", (self.users,))
            conn.commit()


def as_viewer(person: dict | None) -> dict | None:
    """The principal dict a route hands the pod functions for this person."""
    if person is None:
        return None
    return {"user_id": person["user_id"], "email": person["email"]}
