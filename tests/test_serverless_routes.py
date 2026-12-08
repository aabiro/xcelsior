"""Smoke coverage for routes/serverless.py management + queue API."""

import os
import time
import uuid

import pytest
from fastapi.testclient import TestClient

os.environ["XCELSIOR_ENV"] = "test"
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from api import app
from db import UserStore
from serverless.repo import ServerlessRepo, WORKER_STATE_READY

client = TestClient(app)


def _register_and_fund() -> dict:
    email = f"slvr-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Slvr Cov"},
    )
    assert reg.status_code == 200, reg.text[:300]
    reg_body = reg.json()
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:200]
    body = login.json()
    user = reg_body.get("user") or body.get("user") or {}
    customer_id = user["customer_id"]
    assert UserStore.get_user(email) is not None
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    deposit = client.post(
        f"/api/billing/wallet/{customer_id}/deposit",
        json={"amount_cad": 50.0, "description": "serverless route test credits"},
        headers=headers,
    )
    assert deposit.status_code == 200, deposit.text[:200]
    return headers


@pytest.fixture(scope="module")
def user_headers():
    return _register_and_fund()


@pytest.fixture(scope="module")
def endpoint_id(user_headers):
    r = client.post(
        "/api/v2/serverless/endpoints",
        headers=user_headers,
        json={
            "name": "test-llama",
            "mode": "preset",
            "model_name": "meta-llama/Llama-3.1-8B-Instruct",
            "gpu_type": "RTX 4090",
            "min_workers": 0,
            "max_workers": 1,
            "queue_timeout_sec": 1,
            "request_timeout_sec": 10,
        },
    )
    assert r.status_code == 200, r.text[:300]
    return r.json()["endpoint"]["endpoint_id"]


def test_serverless_list_without_session_token():
    """In test env anonymous access is allowed when AUTH_REQUIRED=false."""
    r = client.get("/api/v2/serverless/endpoints")
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_serverless_list(user_headers):
    r = client.get("/api/v2/serverless/endpoints", headers=user_headers)
    assert r.status_code == 200
    assert r.json().get("ok") is True


def test_serverless_endpoint_action_plan_is_approved_and_exactly_once(user_headers, monkeypatch):
    from money import cad_to_micros
    from serverless.cache import MODEL_CACHE_SIZE_GB
    from volumes import VOLUME_PRICE_PER_GB_MONTH_CAD

    monkeypatch.delenv("XCELSIOR_SERVERLESS_CACHE_REPLICATE_REGIONS", raising=False)
    # TGI keeps its model on an NFS cache volume, so its plan quotes the storage
    # (a managed vLLM engine's cache is on the host: see the test below).
    payload = {
        "name": f"planned-{uuid.uuid4().hex[:8]}",
        "mode": "preset",
        "managed_engine": "tgi",
        "model_ref": "meta-llama/Llama-3.2-1B-Instruct",
        "gpu_tier": "RTX 4090",
        "min_workers": 0,
        "max_workers": 1,
        "env": {"HF_TOKEN": "must-be-encrypted"},
    }
    preview = client.post("/api/v1/serverless/endpoint-plans", headers=user_headers, json=payload)
    assert preview.status_code == 200, preview.text[:500]
    plan = preview.json()
    assert plan["preview"] is True
    assert plan["canonical_spec"]["env"]["HF_TOKEN"] in {"***", "[REDACTED]"}
    assert "model_cache_storage" not in plan["canonical_spec"]
    cache_storage = plan["estimate"]["model_cache_storage"]
    assert cache_storage == {
        "volume_size_gb": MODEL_CACHE_SIZE_GB,
        "max_new_volumes": 1,
        "monthly_micros_per_volume": cad_to_micros(VOLUME_PRICE_PER_GB_MONTH_CAD)
        * MODEL_CACHE_SIZE_GB,
        "prorated": True,
        "billed_until_deleted": True,
    }
    plan_id = plan["plan_id"]

    approval = client.post(
        f"/api/v1/launch-plans/{plan_id}/approve",
        headers=user_headers,
        json={"confirm": True},
    )
    assert approval.status_code == 200, approval.text[:500]
    # The approval screen renders straight from this response, so it must be
    # the same plan shape the GET returns. Without canonical_spec and
    # action_type a successful approval ended on the dashboard error page.
    approved_plan = approval.json()["plan"]
    fetched_plan = client.get(f"/api/v1/launch-plans/{plan_id}", headers=user_headers).json()[
        "plan"
    ]
    assert approved_plan["status"] == "approved"
    assert set(fetched_plan) <= set(approved_plan)
    assert isinstance(approved_plan["canonical_spec"], dict) and approved_plan["action_type"]
    assert (
        approved_plan["model_cache_storage"] == fetched_plan["model_cache_storage"] == cache_storage
    )

    with monkeypatch.context() as updated:
        updated.setenv("XCELSIOR_SERVERLESS_CACHE_REPLICATE_REGIONS", "ca-west")
        changed = client.post(
            f"/api/v1/serverless/endpoint-plans/{plan_id}/execute",
            headers=user_headers,
        )
        assert changed.status_code == 409, changed.text[:500]
        assert changed.json()["code"] == "quote_changed"

    first = client.post(
        f"/api/v1/serverless/endpoint-plans/{plan_id}/execute",
        headers=user_headers,
    )
    assert first.status_code == 200, first.text[:500]
    endpoint_id = first.json()["endpoint"]["endpoint_id"]
    second = client.post(
        f"/api/v1/serverless/endpoint-plans/{plan_id}/execute",
        headers=user_headers,
    )
    assert second.status_code == 200, second.text[:500]
    assert second.json()["endpoint"]["endpoint_id"] == endpoint_id
    assert second.json()["idempotent"] is True
    client.delete(f"/api/v2/serverless/endpoints/{endpoint_id}", headers=user_headers)
    from db import _get_pg_pool

    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE serverless_endpoints SET action_plan_id=NULL WHERE endpoint_id=%s",
            (endpoint_id,),
        )
        conn.execute("DELETE FROM action_plans WHERE plan_id=%s", (plan_id,))
        conn.commit()


def test_a_managed_vllm_plan_quotes_no_cache_storage_and_makes_no_volume(user_headers, monkeypatch):
    """Its cache is kept on the host. A plan quoted before that (its signed
    arguments carry a storage quote) still executes, and still makes none."""
    import hashlib
    import json

    from db import _get_pg_pool
    from psycopg.types.json import Jsonb
    from serverless.cache import estimate_model_cache_storage

    made = []
    monkeypatch.setattr(
        "serverless.service.replicate_cache_volumes", lambda *a, **kw: made.append(a) or {}
    )
    payload = {
        "name": f"planned-{uuid.uuid4().hex[:8]}",
        "mode": "preset",
        "model_ref": "meta-llama/Llama-3.2-1B-Instruct",
        "gpu_tier": "RTX 4090",
        "min_workers": 0,
        "max_workers": 1,
    }
    endpoints, plans = [], []
    try:
        for quoted_before in (False, True):
            preview = client.post(
                "/api/v1/serverless/endpoint-plans", headers=user_headers, json=payload
            )
            assert preview.status_code == 200, preview.text[:500]
            plan_id = preview.json()["plan_id"]
            plans.append(plan_id)
            assert preview.json()["estimate"]["model_cache_storage"] is None
            if quoted_before:
                with _get_pg_pool().connection() as conn:
                    canonical = conn.execute(
                        "SELECT canonical_args FROM action_plans WHERE plan_id=%s", (plan_id,)
                    ).fetchone()[0]
                    canonical["model_cache_storage"] = estimate_model_cache_storage(
                        canonical.get("region") or ""
                    )
                    digest = hashlib.sha256(
                        json.dumps(
                            canonical, sort_keys=True, separators=(",", ":"), default=str
                        ).encode()
                    ).hexdigest()
                    conn.execute(
                        "UPDATE action_plans SET canonical_args=%s, canonical_args_hash=%s, "
                        "spec_hash=%s WHERE plan_id=%s",
                        (Jsonb(canonical), digest, digest, plan_id),
                    )
                    conn.commit()
            approved = client.post(
                f"/api/v1/launch-plans/{plan_id}/approve",
                headers=user_headers,
                json={"confirm": True},
            )
            assert approved.status_code == 200, approved.text[:500]
            assert "model_cache_storage" not in approved.json()["plan"]
            executed = client.post(
                f"/api/v1/serverless/endpoint-plans/{plan_id}/execute", headers=user_headers
            )
            assert executed.status_code == 200, executed.text[:500]
            endpoint_id = executed.json()["endpoint"]["endpoint_id"]
            endpoints.append(endpoint_id)
            stored = ServerlessRepo().get_endpoint(endpoint_id)
            assert not stored.get("cache_volume_id")
        assert made == []
    finally:
        for endpoint_id in endpoints:
            client.delete(f"/api/v2/serverless/endpoints/{endpoint_id}", headers=user_headers)
        with _get_pg_pool().connection() as conn:
            for endpoint_id in endpoints:
                conn.execute(
                    "UPDATE serverless_endpoints SET action_plan_id=NULL WHERE endpoint_id=%s",
                    (endpoint_id,),
                )
            for plan_id in plans:
                conn.execute("DELETE FROM action_plans WHERE plan_id=%s", (plan_id,))
            conn.commit()


def test_inference_plan_binds_the_request_to_an_isolated_budget(user_headers, endpoint_id):
    from concurrent.futures import ThreadPoolExecutor

    from db import _get_pg_pool

    source = {
        "endpoint_id": endpoint_id,
        "input": {"prompt": "private test prompt"},
        "max_cost_micros": 38_251,
    }
    headers = {**user_headers, "Idempotency-Key": str(uuid.uuid4())}
    preview_path = "/api/v1/serverless/job-plans"
    preview = client.post(preview_path, headers=headers, json=source)
    assert preview.status_code == 200, preview.text
    plan_id = preview.json()["plan_id"]
    assert preview.json()["estimate"]["approved_max_micros"] == source["max_cost_micros"]
    assert client.post(preview_path, headers=headers, json=source).json()["plan_id"] == plan_id
    conflict = client.post(
        preview_path, headers=headers, json={**source, "input": {"prompt": "changed"}}
    )
    assert conflict.status_code == 409, conflict.text

    execute_path = f"/api/v1/serverless/job-plans/{plan_id}/execute"
    assert client.post(execute_path, headers=user_headers).status_code == 409
    raw_plan = client.get(f"/api/v1/launch-plans/{plan_id}", headers=user_headers)
    assert "private test prompt" not in raw_plan.text
    review = client.get(f"/api/v1/launch-plans/{plan_id}?review_input=true", headers=user_headers)
    assert review.status_code == 200, review.text
    assert review.headers["Cache-Control"] == "private, no-store"
    assert review.json()["plan"]["inference_request"] == {
        "input": source["input"],
        "webhook_url": None,
    }
    approval = client.post(f"/api/v1/launch-plans/{plan_id}/approve", headers=user_headers, json={})
    assert approval.status_code == 200, approval.text

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(
            pool.map(lambda _: client.post(execute_path, headers=user_headers), range(3))
        )
    assert all(response.status_code == 200 for response in results), [r.text for r in results]
    invocations = [response.json() for response in results]
    assert sum(not invocation.get("idempotent") for invocation in invocations) == 1
    run_id, job_id = invocations[0]["endpoint_id"], invocations[0]["id"]
    assert all(
        (invocation["endpoint_id"], invocation["id"]) == (run_id, job_id)
        for invocation in invocations
    )
    try:
        assert run_id != endpoint_id
        repo = ServerlessRepo()
        assert repo.get_job(job_id, endpoint_id=run_id)["payload"] == source["input"]
        assert repo.queue_depth(run_id) == 1
        queued = client.get(f"/v1/serverless/{run_id}/status/{job_id}", headers=user_headers)
        assert queued.json()["billing"] == {
            "approved_max_micros": source["max_cost_micros"],
            "charged_micros": 0,
            "settlement_pending": True,
        }
        assert (
            client.post(
                f"/v1/serverless/{run_id}/run", headers=user_headers, json={"input": {}}
            ).status_code
            == 409
        )
        assert (
            client.patch(
                f"/api/v2/serverless/endpoints/{run_id}",
                headers=user_headers,
                json={"max_workers": 2},
            ).status_code
            == 409
        )
        assert (
            client.post(
                f"/v1/serverless/{run_id}/cancel/{job_id}", headers=user_headers
            ).status_code
            == 200
        )
        cancelled = client.get(f"/v1/serverless/{run_id}/status/{job_id}", headers=user_headers)
        assert cancelled.json()["billing"]["settlement_pending"] is False
    finally:
        with _get_pg_pool().connection() as conn:
            conn.execute("DELETE FROM serverless_jobs WHERE endpoint_id=%s", (run_id,))
            conn.execute("DELETE FROM serverless_endpoints WHERE endpoint_id=%s", (run_id,))
            conn.execute("DELETE FROM action_plans WHERE plan_id=%s", (plan_id,))


def test_managed_pin_uses_the_exact_model_commit_and_image_digest(user_headers):
    revision = "a" * 40
    image = "vllm/vllm-openai@sha256:" + "b" * 64
    body = {
        "name": "test-pinned-model",
        "model_ref": "Qwen/Qwen3-8B",
        "model_revision": revision,
        "image_ref": image,
        "gpu_tier": "RTX 4090",
        "min_workers": 0,
    }
    path = "/api/v2/serverless/endpoints"
    for change in ({"image_ref": "vllm/vllm-openai:latest"}, {"startup_command": "--model other"}):
        invalid = client.post(path, headers=user_headers, json={**body, **change})
        assert invalid.status_code == 400, invalid.text
    created = client.post(path, headers=user_headers, json=body)
    assert created.status_code == 200, created.text
    endpoint = created.json()["endpoint"]
    endpoint_path = f"{path}/{endpoint['endpoint_id']}"
    try:
        spec = ServerlessRepo().get_endpoint(endpoint["endpoint_id"])
        assert spec["model_revision"] == revision
        assert spec["image_ref"] == image
        assert f"--model Qwen/Qwen3-8B --revision {revision} " in spec["startup_command"]
    finally:
        client.delete(endpoint_path, headers=user_headers)


def test_serverless_get_endpoint(user_headers, endpoint_id):
    r = client.get(
        f"/api/v2/serverless/endpoints/{endpoint_id}",
        headers=user_headers,
    )
    assert r.status_code == 200
    assert r.json()["endpoint"]["endpoint_id"] == endpoint_id
    assert r.json()["endpoint"]["invoke_path"].endswith("/test-llama")


def test_serverless_endpoint_health(user_headers, endpoint_id):
    r = client.get(
        f"/api/v2/serverless/endpoints/{endpoint_id}/health",
        headers=user_headers,
    )
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert "health" in r.json()


def test_serverless_endpoint_usage(user_headers, endpoint_id):
    r = client.get(
        f"/api/v2/serverless/endpoints/{endpoint_id}/usage",
        headers=user_headers,
    )
    assert r.status_code == 200
    assert r.json().get("ok") is True
    assert "usage" in r.json()


def test_serverless_get_not_found(user_headers):
    r = client.get(
        "/api/v2/serverless/endpoints/sep-nonexistent",
        headers=user_headers,
    )
    assert r.status_code == 404


def test_serverless_create_patch_execution_mode_fields(user_headers):
    r = client.post(
        "/api/v2/serverless/endpoints",
        headers=user_headers,
        json={
            "name": f"mode-{uuid.uuid4().hex[:6]}",
            "mode": "preset",
            "model_name": "Qwen/Qwen3-8B",
            "gpu_type": "RTX 4090",
            "min_workers": 0,
            "max_workers": 1,
            "execution_mode": "async",
            "queue_timeout_sec": 77,
        },
    )
    assert r.status_code == 200, r.text[:300]
    ep = r.json()["endpoint"]
    assert ep["execution_mode"] == "async"
    assert ep["queue_timeout_sec"] == 77

    p = client.patch(
        f"/api/v2/serverless/endpoints/{ep['endpoint_id']}",
        headers=user_headers,
        json={"execution_mode": "sync", "queue_timeout_sec": 180},
    )
    assert p.status_code == 200, p.text[:300]
    assert p.json()["endpoint"]["execution_mode"] == "sync"
    assert p.json()["endpoint"]["queue_timeout_sec"] == 180
    client.delete(f"/api/v2/serverless/endpoints/{ep['endpoint_id']}", headers=user_headers)


def test_serverless_warm_endpoint_returns_status(user_headers, endpoint_id, monkeypatch):
    import routes.serverless as serverless_routes

    class FakeService:
        def warm_endpoint(self, endpoint_id_arg: str, *args, **kwargs) -> dict:
            return {
                "endpoint_id": endpoint_id_arg,
                "state": "starting",
                "ready_count": 0,
                "booting_count": 1,
                "active_count": 1,
                "workers": [],
            }

    monkeypatch.setattr(serverless_routes, "_svc", lambda: FakeService())
    r = client.post(
        f"/api/v2/serverless/endpoints/{endpoint_id}/warm",
        headers=user_headers,
    )
    assert r.status_code == 200, r.text[:300]
    assert r.json()["warm"]["state"] == "starting"


def test_serverless_worker_telemetry_normalizes_bars(user_headers):
    r = client.post(
        "/api/v2/serverless/endpoints",
        headers=user_headers,
        json={
            "name": f"telemetry-{uuid.uuid4().hex[:6]}",
            "mode": "preset",
            "model_name": "Qwen/Qwen3-8B",
            "gpu_type": "RTX 4090",
            "min_workers": 0,
            "max_workers": 1,
        },
    )
    assert r.status_code == 200, r.text[:300]
    endpoint_id = r.json()["endpoint"]["endpoint_id"]
    repo = ServerlessRepo()
    worker = repo.create_worker(endpoint_id, scheduler_job_id=f"job-{uuid.uuid4().hex[:8]}")
    worker = repo.update_worker(
        str(worker["worker_id"]),
        state=WORKER_STATE_READY,
        host_id="host-telemetry-test",
    )
    assert worker is not None

    import routes.agent as agent_routes

    agent_routes._host_telemetry["host-telemetry-test"] = {
        "received_at": time.time(),
        "metrics": {
            "utilization": 42,
            "memory_used_gb": 20,
            "memory_total_gb": 80,
            "cpu_util_pct": 17,
            "system_memory_pct": 63,
        },
    }
    try:
        tr = client.get(
            f"/api/v2/serverless/endpoints/{endpoint_id}/workers/{worker['worker_id']}/telemetry",
            headers=user_headers,
        )
        assert tr.status_code == 200, tr.text[:300]
        telemetry = tr.json()["telemetry"]
        assert telemetry["gpu_util_pct"] == 42
        assert telemetry["gpu_memory_pct"] == 25
        assert telemetry["cpu_util_pct"] == 17
        assert telemetry["system_memory_pct"] == 63
        assert telemetry["stale"] is False
    finally:
        agent_routes._host_telemetry.pop("host-telemetry-test", None)
        client.delete(f"/api/v2/serverless/endpoints/{endpoint_id}", headers=user_headers)


def test_serverless_run_job(user_headers, endpoint_id):
    r = client.post(
        f"/v1/serverless/{endpoint_id}/run",
        headers=user_headers,
        json={"input": {"prompt": "hello"}},
    )
    assert r.status_code == 200
    assert r.json().get("status") == "IN_QUEUE"
    assert r.json().get("id")
    assert r.json().get("warm")


def test_serverless_openai_models(user_headers, endpoint_id):
    r = client.get(
        f"/v1/serverless/{endpoint_id}/openai/v1/models",
        headers=user_headers,
    )
    assert r.status_code == 200
    assert r.json().get("object") == "list"

    vanity = client.get(
        f"/v1/serverless/{endpoint_id}/test-llama/openai/v1/models",
        headers=user_headers,
    )
    assert vanity.status_code == 200
    assert vanity.json().get("object") == "list"


def test_dashboard_test_job_is_rate_limited_and_billing_exempt(
    user_headers, endpoint_id, monkeypatch
):
    import routes.serverless as serverless_routes

    class FakeDispatcher:
        def dispatch_for_endpoint(self, _ep):
            return None

    class FakeService:
        dispatcher = FakeDispatcher()

        def log_job_enqueued(self, *args, **kwargs):
            return None

        def warm_endpoint(self, endpoint_id_arg: str, *, billable: bool = True) -> dict:
            assert billable is False
            return {"endpoint_id": endpoint_id_arg, "state": "starting", "workers": []}

    monkeypatch.setattr(serverless_routes, "_svc", lambda: FakeService())
    r = client.post(
        f"/api/v2/serverless/endpoints/{endpoint_id}/test/run",
        headers=user_headers,
        json={"input": {"prompt": "dashboard test"}},
    )
    assert r.status_code == 200, r.text[:300]
    assert r.headers["x-ratelimit-limit"] == "10"
    body = r.json()
    assert body["billing_exempt"] is True
    job = ServerlessRepo().get_job(body["id"], endpoint_id=endpoint_id)
    assert job is not None
    assert job["billing_exempt"] is True


def test_serverless_endpoint_with_lora_adapters(user_headers):
    r = client.post(
        "/api/v2/serverless/endpoints",
        headers=user_headers,
        json={
            "name": "test-llama-lora",
            "mode": "preset",
            "model_name": "meta-llama/Llama-3.1-8B-Instruct",
            "gpu_type": "RTX 4090",
            "min_workers": 0,
            "max_workers": 1,
            "lora_adapters": [
                {"name": "sql-helper", "source": "acme/llama3-sql-lora"},
            ],
        },
    )
    assert r.status_code == 200, r.text[:300]
    ep = r.json()["endpoint"]
    assert ep["lora_adapters"] == [{"name": "sql-helper", "source": "acme/llama3-sql-lora"}]
    assert "--enable-lora" in ep["startup_command"]
    assert "sql-helper=acme/llama3-sql-lora" in ep["startup_command"]

    models = client.get(
        f"/v1/serverless/{ep['endpoint_id']}/openai/v1/models",
        headers=user_headers,
    )
    assert models.status_code == 200
    ids = {m["id"] for m in models.json()["data"]}
    assert ids == {"meta-llama/Llama-3.1-8B-Instruct", "sql-helper"}

    client.delete(f"/api/v2/serverless/endpoints/{ep['endpoint_id']}", headers=user_headers)


def test_serverless_openai_chat_requires_worker(user_headers, endpoint_id):
    r = client.post(
        f"/v1/serverless/{endpoint_id}/openai/v1/chat/completions",
        headers=user_headers,
        json={
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code in (503, 502, 504)
    assert r.status_code != 500


def test_serverless_delete_endpoint(user_headers, endpoint_id):
    r = client.delete(
        f"/api/v2/serverless/endpoints/{endpoint_id}",
        headers=user_headers,
    )
    assert r.status_code == 200
    assert r.json().get("ok") is True
