"""A person sees every plan waiting for their approval, and only their own.

Found 2026-12-06: an agent prepared a GPU launch plan that needed the owner's
approval, and the owner never saw it. The only way to a plan was the link the
agent sent; the dashboard's plan index said "a launch plan does not have a
list", and the plan expired unseen.

The rules held here, through the real HTTP route and real PostgreSQL:

- the list holds the caller's workspace's plans, newest first, and never
  another workspace's;
- `status=pending` keeps the plans a person must still decide: human approval,
  not approved or revoked, not expired; a plan a spend envelope approves is
  not waiting for anyone;
- each row says what the plan launches or raises, its limit and how long that
  lasts, when it expires, and the page where it is approved;
- a client-credentials token lists exactly the plans it could read one at a
  time, under the single-plan read's scope rule;
- the status is one of two words and the limit is bounded.
"""

from __future__ import annotations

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
from db import UserStore

pytestmark = pytest.mark.needs_db

client = TestClient(app)

#: An hourly rate of CA$0.0798 recorded on the plan, as `quote_launch` records it.
PRICING_VERSION = "catalog-test:79800:standard"
SMOKE_TEST = {
    "name": "smoke-test",
    "gpu_model": "RTX 4090",
    "num_gpus": 1,
    "max_spend_micros": 13_300,
}


def _register(prefix: str) -> dict:
    email = f"{prefix}-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": "Plan list"},
    )
    assert reg.status_code == 200, reg.text[:300]
    user = dict(UserStore.get_user(email) or {})
    return {
        "email": email,
        "tenant": str(user.get("customer_id") or user["user_id"]),
        "headers": {"Authorization": f"Bearer {reg.json()['access_token']}"},
    }


@pytest.fixture
def people():
    made = [_register("plan-list"), _register("plan-list-other")]
    yield made
    with control_plane_transaction() as conn:
        for person in made:
            conn.execute("DELETE FROM action_plans WHERE tenant_id = %s", (person["tenant"],))


def _plan(
    tenant: str,
    *,
    action_type: str = "create_instance",
    approval_mode: str = "human",
    canonical: dict | None = None,
    estimate_micros: int = 13_300,
    required_scopes: tuple[str, ...] = ("instances:operate",),
) -> str:
    with control_plane_transaction() as conn:
        plan = plans_repo.create_quoted_plan(
            conn,
            action_type=action_type,
            principal_id=tenant,
            client_id=None,
            tenant_id=tenant,
            team_id=None,
            canonical_args=dict(SMOKE_TEST if canonical is None else canonical),
            canonical_args_hash=uuid.uuid4().hex,
            spec_hash=uuid.uuid4().hex,
            quote_id=f"list-test:{uuid.uuid4().hex[:8]}",
            pricing_version=PRICING_VERSION,
            estimate_micros=estimate_micros,
            currency="CAD",
            price_tolerance_bps=500,
            required_scopes=list(required_scopes),
            approval_mode=approval_mode,
            ttl_sec=3600,
        )
    return str(plan["plan_id"])


def _list(headers: dict, **params) -> list[dict]:
    r = client.get("/api/v1/launch-plans", params=params, headers=headers)
    assert r.status_code == 200, r.text[:400]
    body = r.json()
    assert body["ok"] is True
    return body["plans"]


def test_the_list_holds_only_the_callers_workspace_newest_first(people):
    me, other = people
    first = _plan(me["tenant"])
    second = _plan(me["tenant"], canonical={**SMOKE_TEST, "name": "second"})
    foreign = _plan(other["tenant"])

    mine = [row["plan_id"] for row in _list(me["headers"], status="all")]
    assert mine == [second, first]
    assert foreign not in [row["plan_id"] for row in _list(me["headers"], status="pending")]
    assert [row["plan_id"] for row in _list(other["headers"])] == [foreign]


def test_pending_keeps_only_plans_a_person_must_still_decide(people):
    me, _other = people
    waiting = _plan(me["tenant"])
    approved = _plan(me["tenant"])
    revoked = _plan(me["tenant"])
    expired = _plan(me["tenant"])
    self_approving = _plan(me["tenant"], approval_mode="standing_policy")
    with control_plane_transaction() as conn:
        plans_repo.mark_approved(conn, approved, approved_by="person", approval_method="human")
        plans_repo.mark_revoked(conn, revoked, reason="not now")
        # Expiry is written lazily, so a lapsed plan still reads `quoted`.
        conn.execute(
            "UPDATE action_plans SET expires_at = clock_timestamp() - interval '1 minute'"
            " WHERE plan_id = %s",
            (expired,),
        )

    pending = _list(me["headers"], status="pending")
    assert [row["plan_id"] for row in pending] == [waiting]
    assert pending[0]["needs_person"] is True

    everything = {row["plan_id"]: row for row in _list(me["headers"], status="all")}
    assert set(everything) == {waiting, approved, revoked, expired, self_approving}
    assert everything[expired]["status"] == "quoted"
    assert everything[expired]["expired"] is True
    assert everything[expired]["needs_person"] is False
    assert everything[expired]["decided_at"] == everything[expired]["expires_at"]
    assert everything[approved]["needs_person"] is False
    assert everything[approved]["decided_at"]
    assert everything[revoked]["needs_person"] is False
    assert everything[self_approving]["needs_person"] is False
    assert everything[waiting]["decided_at"] is None


def test_a_row_says_what_it_launches_its_limit_and_where_to_approve_it(people):
    me, _other = people
    launch = _plan(me["tenant"])
    extension = _plan(
        me["tenant"],
        action_type="extend_spend_cap",
        canonical={
            "job_id": "job-42",
            "add_micros": 50_000,
            "instance_name": "smoke-test",
            "gpu_model": "RTX 4090",
            "num_gpus": 1,
        },
        estimate_micros=50_000,
    )
    rows = {row["plan_id"]: row for row in _list(me["headers"], status="pending")}

    row = rows[launch]
    assert row["action_type"] == "create_instance"
    assert row["status"] == "quoted"
    assert row["approval_mode"] == "human"
    assert row["display_name"] == "smoke-test · 1× RTX 4090"
    assert row["estimate_micros"] == 13_300
    assert row["spend_cap"] == {
        "max_spend_micros": 13_300,
        "hourly_burn_micros": 79_800,
        "runway_minutes": 10.0,
        "stop_margin_seconds": 60,
    }
    assert row["approval_url"] == f"/dashboard/launch-plans/{launch}"
    assert row["expires_at"] and row["created_at"]
    # The canonical args stay on the plan's own page: an init script or an
    # environment has no business in a list.
    assert "canonical_spec" not in row and "canonical_args" not in row

    raised = rows[extension]
    assert raised["display_name"] == "smoke-test"
    assert raised["job_id"] == "job-42"
    assert raised["estimate_micros"] == 50_000
    assert raised["spend_cap"] is None


def test_a_client_credentials_token_lists_exactly_the_plans_it_could_read(people, monkeypatch):
    import routes.action_plans as routes

    me, _other = people
    launch = _plan(me["tenant"], required_scopes=("instances:operate",))
    endpoint = _plan(
        me["tenant"],
        action_type="create_serverless_endpoint",
        canonical={"name": "chat", "gpu_tier": "L40S", "gpu_count": 1},
        required_scopes=("inference:write",),
    )
    topup = _plan(
        me["tenant"],
        action_type="configure_auto_topup",
        canonical={"amount_cad": 20},
        required_scopes=("billing:topup",),
    )
    unscoped = _plan(me["tenant"], action_type="run_pipeline", required_scopes=())

    def machine(scopes: list[str]) -> dict:
        return {
            "auth_type": "client_credentials",
            "grant_type": "client_credentials",
            "client_id": "plan-list-terraform",
            "user_id": "client:plan-list-terraform",
            "email": "",
            "role": "machine",
            "scopes": scopes,
            "customer_id": me["tenant"],
            "tenant_id": me["tenant"],
            "team_id": None,
        }

    every = {launch, endpoint, topup, unscoped}
    for scopes in (["instances:read"], ["inference:read"], ["billing:write"], ["hosts:read"]):
        monkeypatch.setattr(routes, "_require_auth", lambda _request, s=scopes: machine(s))
        listed = {row["plan_id"] for row in _list({}, status="all")}
        readable = {
            plan_id
            for plan_id in every
            if client.get(f"/api/v1/launch-plans/{plan_id}").status_code == 200
        }
        assert listed == readable, scopes
    # And the rule is not vacuous: each token reads something and not everything.
    monkeypatch.setattr(routes, "_require_auth", lambda _request: machine(["instances:read"]))
    assert {row["plan_id"] for row in _list({}, status="all")} == {launch, unscoped}


def test_a_signed_out_caller_lists_nothing(monkeypatch):
    # Authentication is relaxed in the test environment; production requires it.
    monkeypatch.setattr("routes._deps.AUTH_REQUIRED", True)
    # A fresh client: the shared one keeps the cookies registration set.
    assert TestClient(app).get("/api/v1/launch-plans").status_code == 401


def test_the_status_is_one_of_two_words_and_the_limit_is_bounded(people):
    me, _other = people
    newest = [_plan(me["tenant"]) for _ in range(3)][::-1]
    assert [row["plan_id"] for row in _list(me["headers"], limit=2)] == newest[:2]
    for params in ({"status": "approved"}, {"limit": 0}, {"limit": 101}):
        r = client.get("/api/v1/launch-plans", params=params, headers=me["headers"])
        assert r.status_code == 422, (params, r.text[:200])
