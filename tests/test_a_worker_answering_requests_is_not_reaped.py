"""A worker answering proxied requests is not reaped, and an idle one is.

Managed workers do not run the agent heartbeat. A proxied request has to
count as activity: five minutes of requests leave the worker in place, and
a worker with no request in that time is reaped.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from unittest.mock import patch

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

from serverless.autoscaler import workers_to_mark_draining  # noqa: E402
from serverless.openai_proxy import async_proxy_chat_completions  # noqa: E402
from serverless.reaper import reap_all  # noqa: E402
from serverless.repo import EndpointCreate, ServerlessRepo, WORKER_STATE_READY  # noqa: E402
from serverless.service import ServerlessService  # noqa: E402


@pytest.fixture
def endpoint(fake_vllm_port):
    repo = ServerlessRepo()
    ep = repo.create_endpoint(
        EndpointCreate(
            owner_id=f"cust-{uuid.uuid4().hex[:12]}",
            name="served",
            mode="preset",
            model_ref="Qwen/Qwen3-8B",
            min_workers=1,
            max_workers=2,
            idle_timeout_sec=120,
        )
    )
    yield repo, ep, fake_vllm_port
    with repo._conn() as conn:
        conn.execute("DELETE FROM serverless_workers WHERE endpoint_id = %s", (ep["endpoint_id"],))
        conn.execute(
            "DELETE FROM serverless_endpoints WHERE endpoint_id = %s", (ep["endpoint_id"],)
        )


def _ready(repo: ServerlessRepo, endpoint_id: str, *, heartbeat_at: float) -> str:
    worker = repo.create_worker(endpoint_id, scheduler_job_id=f"sched-{uuid.uuid4().hex[:8]}")
    repo.update_worker(
        str(worker["worker_id"]),
        state=WORKER_STATE_READY,
        last_heartbeat_at=heartbeat_at,
    )
    return str(worker["worker_id"])


def test_a_worker_that_keeps_answering_is_not_reaped_and_an_idle_one_is(endpoint, monkeypatch):
    repo, ep, port = endpoint
    now = time.time()
    busy = _ready(repo, ep["endpoint_id"], heartbeat_at=now - 400)
    idle = _ready(repo, ep["endpoint_id"], heartbeat_at=now - 400)
    clock = {"t": now - 240}

    monkeypatch.setattr("serverless.repo.time.time", lambda: clock["t"])
    worker_row = {
        "worker_id": busy,
        "host_ip": "127.0.0.1",
        "job_payload": {"http_ports": {"8080": port}},
    }
    for step in range(5):
        clock["t"] = now - 240 + step * 60
        asyncio.run(
            async_proxy_chat_completions(
                worker_row,
                ep,
                {"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "hi"}]},
            )
        )

    busy_row = repo.get_worker(busy)
    idle_row = repo.get_worker(idle)
    assert float(busy_row["last_heartbeat_at"]) >= now - 5
    assert int(busy_row["current_concurrency"]) == 0
    assert float(idle_row["last_heartbeat_at"]) <= now - 400

    marked = workers_to_mark_draining(
        repo.list_workers(ep["endpoint_id"]),
        desired=1,
        idle_timeout_sec=120,
        now=now,
    )
    assert busy not in marked
    assert idle in marked

    svc = ServerlessService(repo)
    with patch.object(svc, "deprovision_worker") as deprovision:
        reap_all(svc)
    reaped = {call.args[0] for call in deprovision.call_args_list}
    assert busy not in reaped
    assert idle in reaped
