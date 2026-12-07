"""A plan waiting for a person tells its owner, once.

Found 2026-12-06: an agent prepared a GPU launch plan that needed the owner's
approval. Nothing told the owner a plan was waiting, the agent's link sat in a
chat nobody was reading, and the plan expired.

The rules held here, on real PostgreSQL:

- a launch that needs a person notifies the workspace's owner with what it
  launches, its limit and how long that lasts, a link to the plan, and the
  plan id in its data;
- a plan gets one notice, however often it is asked for;
- a plan a spend envelope approves notifies nobody, and neither does a person
  adding budget themselves in the dashboard;
- an agent asking for more budget notifies, and so do a pipeline, a serverless
  job, a serverless endpoint and an automatic top-up waiting for a person;
- a notice that cannot be sent never fails the plan it is about.
"""

from __future__ import annotations

import datetime as dt
import os
import uuid

os.environ["XCELSIOR_ENV"] = "test"
os.environ["XCELSIOR_RATE_LIMIT_REQUESTS"] = "5000"
os.environ["XCELSIOR_AUTH_RATE_LIMIT_REQUESTS"] = "5000"

import pytest
from fastapi.testclient import TestClient

from api import app
from control_plane.db import control_plane_transaction
from control_plane.launch import action_plans as plans_repo
from control_plane.launch import approval_notice
from control_plane.launch.service import Principal, preview
from db import NotificationStore, UserStore, _get_pg_pool

pytestmark = pytest.mark.needs_db

client = TestClient(app)

LAUNCH = {"name": "notice-test", "gpu_model": "RTX 4090", "num_gpus": 1, "interactive": True}


@pytest.fixture
def owner(monkeypatch):
    """A registered account, its workspace, and the pushes its notices would send."""
    email = f"plan-notice-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Plan notice"},
    )
    assert reg.status_code == 200, reg.text[:300]
    user = dict(UserStore.get_user(email) or {})
    tenant = str(user.get("customer_id") or user["user_id"])
    pushed: list[str] = []
    monkeypatch.setattr(approval_notice, "_deliver_later", pushed.append)
    made = {
        "email": email,
        "tenant": tenant,
        "principal": Principal(principal_id=tenant, tenant_id=tenant),
        "headers": {"Authorization": f"Bearer {reg.json()['access_token']}"},
        "pushed": pushed,
        "policies": [],
    }
    yield made
    with _get_pg_pool().connection() as conn:
        conn.execute("DELETE FROM pipeline_stages WHERE tenant_id = %s", (tenant,))
        conn.execute("DELETE FROM action_plans WHERE tenant_id = %s", (tenant,))
        conn.execute("DELETE FROM mcp_client_policies WHERE tenant_id = %s", (tenant,))
        for table in ("wallet_holds", "wallet_transactions", "wallets"):
            conn.execute(f"DELETE FROM {table} WHERE customer_id = %s", (tenant,))
        conn.commit()


def _notices(email: str, plan_id: str) -> list[dict]:
    return [
        n
        for n in NotificationStore.list_for_user(email, limit=200)
        if n.get("entity_type") == "action_plan" and n.get("entity_id") == plan_id
    ]


def _cad(micros: int) -> str:
    """Up to four places below a dollar, never fewer than two."""
    dollars = micros / 1_000_000
    if not 0 < dollars < 1:
        return f"CA${dollars:,.2f}"
    whole, places = f"{dollars:.4f}".split(".")
    return f"CA${whole}.{places.rstrip('0').ljust(2, '0')}"


def test_a_launch_that_needs_a_person_notifies_its_owner(owner):
    result = preview({**LAUNCH, "max_runtime_minutes": 10}, principal=owner["principal"])
    assert result["ok"] is True and result["approval_mode"] == "human", result
    plan_id = result["plan_id"]

    [notice] = _notices(owner["email"], plan_id)
    cap = result["spend_cap"]["max_spend_micros"]
    assert notice["title"] == (
        f"Approve launch: notice-test · 1× RTX 4090, limit {_cad(cap)} (about 10 minutes)"
    )
    assert "expires in about 1 hour" in notice["body"]
    assert notice["action_url"] == f"/dashboard/launch-plans/{plan_id}"
    assert notice["action_url"] == result["approval_url"]
    assert notice["data"]["plan_id"] == plan_id
    assert notice["data"]["max_spend_micros"] == cap
    assert notice["priority"] == 1
    assert owner["pushed"] == [notice["id"]], "the notice is also pushed to the person"


def test_a_plan_is_notified_once_however_often_it_is_asked(owner):
    result = preview({**LAUNCH, "max_runtime_minutes": 10}, principal=owner["principal"])
    with control_plane_transaction() as conn:
        plan = plans_repo.get_plan(conn, result["plan_id"])
    assert plan is not None
    assert approval_notice.ask_owner(plan) == ""
    assert approval_notice.ask_owner(plan) == ""
    assert len(_notices(owner["email"], result["plan_id"])) == 1
    assert len(owner["pushed"]) == 1


def test_a_plan_a_spend_envelope_approves_notifies_nobody(owner):
    client_id = f"plan-notice-{uuid.uuid4().hex[:8]}"
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "INSERT INTO mcp_client_policies (client_id, tenant_id, per_action_max_micros,"
            " auto_approve) VALUES (%s, %s, %s, true)",
            (client_id, owner["tenant"], 10**12),
        )
        conn.commit()
    agent = Principal(principal_id=owner["tenant"], tenant_id=owner["tenant"], client_id=client_id)
    result = preview({**LAUNCH, "max_runtime_minutes": 10}, principal=agent)
    assert result["approval_mode"] == "standing_policy", result
    assert _notices(owner["email"], result["plan_id"]) == []
    assert owner["pushed"] == []


def test_a_decided_plan_is_not_announced(owner):
    result = preview({**LAUNCH, "max_runtime_minutes": 10}, principal=owner["principal"])
    with control_plane_transaction() as conn:
        plans_repo.mark_revoked(conn, result["plan_id"], reason="not now")
        revoked = plans_repo.get_plan(conn, result["plan_id"])
    # Without its first notice, so only the decision can stop a second one.
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "DELETE FROM notifications WHERE entity_type = 'action_plan' AND entity_id = %s",
            (result["plan_id"],),
        )
        conn.commit()
    assert revoked is not None
    assert approval_notice.ask_owner(revoked) == ""
    assert _notices(owner["email"], result["plan_id"]) == []


def test_a_notice_that_cannot_be_sent_never_fails_the_plan(owner, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("the notifications table is unavailable")

    monkeypatch.setattr(NotificationStore, "create", staticmethod(broken))
    result = preview({**LAUNCH, "max_runtime_minutes": 10}, principal=owner["principal"])
    assert result["ok"] is True and result["approval_mode"] == "human"
    with control_plane_transaction() as conn:
        assert plans_repo.get_plan(conn, result["plan_id"]) is not None
    assert owner["pushed"] == []


def test_an_agent_asking_for_more_budget_notifies_and_a_person_adding_it_does_not(owner):
    from billing import get_billing_engine
    from control_plane.launch.spend_cap_plans import extend_now, preview_extension
    from tests.fixtures.native_runtime import running_instance

    get_billing_engine().deposit(owner["tenant"], 100, description="plan notice test seed")
    with running_instance(
        owner=owner["tenant"], cost_per_hour=3.6, age_sec=60, max_spend_micros=650_000
    ) as native:
        job_id = native["job_id"]
        asked = preview_extension(job_id, principal=owner["principal"], add_micros=300_000)
        assert asked["approval_mode"] == "human"
        [notice] = _notices(owner["email"], asked["plan_id"])
        assert notice["title"].startswith("Approve more budget: ")
        assert notice["title"].endswith(", add CA$0.30 to its limit")
        assert notice["data"]["job_id"] == job_id

        added = extend_now(job_id, principal=owner["principal"], add_micros=100_000)
        assert added["applied"] is True
        assert _notices(owner["email"], added["plan_id"]) == []
        assert len(owner["pushed"]) == 1


def test_a_pipeline_waiting_for_a_person_notifies_its_owner(owner):
    r = client.post(
        "/api/v1/pipelines",
        headers=owner["headers"],
        json={
            "name": "train-eval",
            "stages": [
                {"name": "train", "action_type": "create_instance", "estimate_micros": 4_000_000},
                {"name": "eval", "action_type": "create_instance", "estimate_micros": 1_000_000},
            ],
        },
    )
    assert r.status_code == 200, r.text[:400]
    plan_id = r.json()["plan_id"]
    [notice] = _notices(owner["email"], plan_id)
    assert notice["title"] == "Approve pipeline: train-eval, up to CA$5.00"
    assert notice["data"]["plan_id"] == plan_id


def test_the_notice_states_the_amount_the_way_the_person_was_told():
    now = dt.datetime(2026, 12, 6, 18, 0, tzinfo=dt.timezone.utc)
    capped = {
        "plan_id": "p",
        "action_type": "create_instance",
        "canonical_args": {
            "name": "smoke-test",
            "gpu_model": "RTX 4090",
            "num_gpus": 1,
            "max_spend_micros": 13_300,
        },
        "pricing_version": "catalog:79800:standard",
        "estimate_micros": 13_300,
        "expires_at": now + dt.timedelta(minutes=10),
    }
    title, body = approval_notice.notice_text(capped, now=now)
    assert title == "Approve launch: smoke-test · 1× RTX 4090, limit CA$0.0133 (about 10 minutes)"
    assert "expires in about 10 minutes" in body

    uncapped = {**capped, "canonical_args": {**capped["canonical_args"]}, "estimate_micros": 79_800}
    del uncapped["canonical_args"]["max_spend_micros"]
    assert approval_notice.notice_text(uncapped, now=now)[0] == (
        "Approve launch: smoke-test · 1× RTX 4090, CA$0.0798/hr, no spending limit"
    )

    sweep = {
        "plan_id": "s",
        "action_type": "create_image_sweep",
        "canonical_args": {"name": "sweep", "count": 4, "gpu_model": "H100", "num_gpus": 1},
        "estimate_micros": 12_000_000,
    }
    assert approval_notice.notice_text(sweep, now=now)[0] == (
        "Approve sweep: sweep · 4 × 1× H100, CA$12.00 for the first hour, no spending limit"
    )

    # A sweep's limit is per instance, and the plan's estimate is all of them.
    capped_sweep = {
        **sweep,
        "canonical_args": {**sweep["canonical_args"], "max_spend_micros": 1_500_000},
        "pricing_version": "sweep-v1:3000000",
        "estimate_micros": 6_000_000,
    }
    assert approval_notice.notice_text(capped_sweep, now=now)[0] == (
        "Approve sweep: sweep · 4 × 1× H100, limit CA$1.50 per instance, up to CA$6.00 in all"
    )

    others = {
        "run_serverless_job": "Approve serverless job: llm, up to CA$0.40",
        "create_serverless_endpoint": "Approve serverless endpoint: llm, up to CA$0.40/hr",
        "configure_auto_topup": "Approve automatic top-up: CA$0.40 per charge",
    }
    for action_type, expected in others.items():
        plan = {
            "plan_id": action_type,
            "action_type": action_type,
            "canonical_args": {"endpoint_name": "llm"} if "serverless" in action_type else {},
            "estimate_micros": 400_000,
        }
        assert approval_notice.notice_text(plan, now=now)[0] == expected


def test_an_automatic_top_up_waiting_for_a_person_notifies_its_owner(owner):
    r = client.post(
        "/api/v2/billing/auto-topup-plans",
        headers=owner["headers"],
        json={"enabled": True, "amount_cad": 40.0, "threshold_cad": 10.0},
    )
    assert r.status_code == 200, r.text[:300]
    plan_id = r.json()["plan_id"]
    [notice] = _notices(owner["email"], plan_id)
    assert notice["title"] == "Approve automatic top-up: CA$40.00 per charge"
    assert owner["pushed"] == [notice["id"]]


def test_every_surface_that_saves_a_plan_for_a_person_asks_its_owner():
    """A new plan surface that forgets the notice leaves its plans to expire unseen."""
    import inspect

    import routes.action_plans as plan_routes
    import routes.billing as billing_routes
    import routes.instances as instance_routes
    import routes.serverless as serverless_routes
    from serverless import job_plans
    from control_plane.launch import service, spend_cap_plans

    for fn in (
        service.preview,
        spend_cap_plans.preview_extension,
        job_plans.prepare,
        serverless_routes.api_v1_serverless_endpoint_plan,
        billing_routes.api_billing_auto_topup_plan,
        instance_routes.api_create_image_sweep,
        plan_routes.api_create_pipeline,
    ):
        assert "ask_owner(" in inspect.getsource(fn), fn.__qualname__
