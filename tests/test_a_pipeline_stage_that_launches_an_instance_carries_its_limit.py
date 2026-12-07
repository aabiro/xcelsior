"""A pipeline stage that launches an instance carries a spending limit, and its estimate is it.

A pipeline is one approval for several stages, and its ceiling was the sum of
estimates the caller typed. A `create_instance` stage carried no limit, so the
instance it launched would run until stopped, whatever the ceiling said. Now
such a stage states its limit in its args (money, or minutes converted at the
quoted rate), the args keep it as money so the approval binds the amount, the
stage's estimate is that limit, and the ceiling is the sum of those. An agent
must give a limit, as for a single launch; a person may still leave it out.

Through `POST /api/v1/pipelines`, against real PostgreSQL.
"""

from __future__ import annotations

import os
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

try:
    from control_plane.db import control_plane_transaction as pg_transaction

    with pg_transaction() as _c:
        _has = _c.execute("SELECT to_regclass('action_plans')").fetchone()[0] is not None
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no control-plane db: {_e}")
else:
    if not _has:  # pragma: no cover
        pytestmark = pytest.mark.skip("test database is behind migration 104")

GPU = "RTX 4090"
SCOPES = ["instances:write", "instances:read", "instances:operate", "inference:write"]
AGENT = {
    "role": "user",
    "auth_type": "client_credentials",
    "grant_type": "client_credentials",
    "client_id": "agent-client",
}
PERSON = {
    "role": "user",
    "auth_type": "oauth_access_token",
    "session_type": "browser",
    "client_id": "xcelsior-web",
}


def _connect(monkeypatch, who: dict):
    from fastapi.testclient import TestClient

    import api as api_mod
    import routes.action_plans as ap
    from routes import _deps

    tag = uuid.uuid4().hex[:10]
    tenant = f"tenant-cap-{tag}"
    principal = {
        **who,
        "email": "demo@xcelsior.ca",
        "user_id": f"user-{tag}",
        "customer_id": tenant,
        "scopes": SCOPES,
    }
    monkeypatch.setattr(_deps, "_require_auth", lambda request: dict(principal))
    monkeypatch.setattr(ap, "_require_auth", lambda request: dict(principal))
    monkeypatch.setattr(ap, "_effective_billing_customer_id", lambda user: tenant)
    monkeypatch.setattr(ap, "_canonical_owner_id", lambda user: principal["user_id"])
    monkeypatch.setattr(ap, "_user_team_id", lambda user: None)
    return TestClient(api_mod.app), tenant


@pytest.fixture
def agent(monkeypatch):
    c, tenant = _connect(monkeypatch, AGENT)
    yield c, tenant
    _cleanup(tenant)


@pytest.fixture
def person(monkeypatch):
    c, tenant = _connect(monkeypatch, PERSON)
    yield c, tenant
    _cleanup(tenant)


def _cleanup(tenant: str) -> None:
    with pg_transaction() as conn:
        conn.execute("DELETE FROM pipeline_stages WHERE tenant_id = %s", (tenant,))
        conn.execute("DELETE FROM action_plans WHERE tenant_id = %s", (tenant,))


def _plans(tenant: str) -> int:
    with pg_transaction() as conn:
        return conn.execute(
            "SELECT count(*) FROM action_plans WHERE tenant_id = %s", (tenant,)
        ).fetchone()[0]


def _hourly() -> int:
    from control_plane.launch.service import Principal, quote

    out = quote(
        {"name": "rate", "gpu_model": GPU, "num_gpus": 1},
        principal=Principal(principal_id="u", tenant_id="nobody"),
    )
    return int(out["estimate"]["hourly_burn_micros"])


def _graph(train_args: dict, **train) -> dict:
    return {
        "name": "train-serve",
        "stages": [
            {
                "name": "train",
                "action_type": "create_instance",
                "args": {"name": "train", "gpu_model": GPU, "num_gpus": 1, **train_args},
                **train,
            },
            {"name": "serve", "action_type": "create_serverless_endpoint", "estimate_micros": 250},
        ],
    }


def _canonical_stages(plan_id: str) -> list[dict]:
    with pg_transaction() as conn:
        canonical = conn.execute(
            "SELECT canonical_args FROM action_plans WHERE plan_id = %s", (plan_id,)
        ).fetchone()[0]
    return list(dict(canonical)["stages"])


# ── Refusals ────────────────────────────────────────────────────────────


def test_an_agents_launching_stage_without_a_limit_is_refused(agent):
    c, tenant = agent
    r = c.post("/api/v1/pipelines", json=_graph({}))
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "spend_limit_required"
    assert "train" in r.json()["detail"]
    assert _plans(tenant) == 0, "a refused pipeline still wrote a plan"


def test_money_and_minutes_together_are_refused(agent):
    c, _ = agent
    r = c.post(
        "/api/v1/pipelines",
        json=_graph({"max_spend_micros": 900_000, "max_runtime_minutes": 30}),
    )
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "spend_limit_conflict"


@pytest.mark.parametrize("bad", ["30", 30.5, True, 0, -5])
def test_a_limit_that_is_not_a_positive_integer_is_refused(agent, bad):
    c, _ = agent
    r = c.post("/api/v1/pipelines", json=_graph({"max_runtime_minutes": bad}))
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "spend_limit_invalid"


def test_a_limit_too_small_to_do_work_is_refused(agent):
    c, _ = agent
    r = c.post("/api/v1/pipelines", json=_graph({"max_runtime_minutes": 1}))
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "spend_cap_too_small"


def test_a_stage_that_cannot_be_priced_is_refused(agent):
    c, _ = agent
    graph = _graph({"max_runtime_minutes": 30})
    del graph["stages"][0]["args"]["gpu_model"]
    r = c.post("/api/v1/pipelines", json=graph)
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "stage_not_priceable"


def test_an_estimate_that_is_not_the_limit_is_refused_rather_than_replaced(agent):
    c, _ = agent
    r = c.post(
        "/api/v1/pipelines",
        json=_graph({"max_spend_micros": 900_000}, estimate_micros=1_000),
    )
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "stage_estimate_is_not_its_limit"


# ── The limit is bound, and the ceiling covers it ──────────────────────


def test_minutes_become_the_stages_limit_and_its_estimate(agent):
    from control_plane.launch import spend_cap

    c, _ = agent
    r = c.post("/api/v1/pipelines", json=_graph({"max_runtime_minutes": 30}))
    assert r.status_code == 200, r.text
    body = r.json()
    cap = spend_cap.cap_from_minutes(_hourly(), 30)

    train = body["stages"][0]
    assert train["estimate_micros"] == cap, "the stage's estimate is not its limit"
    assert train["spend_cap"]["max_spend_micros"] == cap
    assert train["spend_cap"]["runway_minutes"] == pytest.approx(30, abs=0.05)
    assert "spend_cap" not in body["stages"][1], "a serverless stage reported an instance limit"
    assert body["approved_max_micros"] == cap + 250

    stored = _canonical_stages(body["plan_id"])[0]
    assert stored["args"]["max_spend_micros"] == cap, "the approved graph does not bind the limit"
    assert "max_runtime_minutes" not in stored["args"], "the approval binds minutes, not money"
    assert stored["estimate_micros"] == cap


def test_an_amount_is_bound_as_given_and_a_matching_estimate_is_accepted(agent):
    c, _ = agent
    r = c.post(
        "/api/v1/pipelines",
        json=_graph({"max_spend_micros": 900_000}, estimate_micros=900_000),
    )
    assert r.status_code == 200, r.text
    assert r.json()["approved_max_micros"] == 900_250
    assert _canonical_stages(r.json()["plan_id"])[0]["args"]["max_spend_micros"] == 900_000


def test_a_person_may_still_quote_a_launching_stage_without_a_limit(person):
    c, _ = person
    r = c.post("/api/v1/pipelines", json=_graph({}, estimate_micros=1_000))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["approved_max_micros"] == 1_250
    assert "spend_cap" not in body["stages"][0]
    assert "max_spend_micros" not in _canonical_stages(body["plan_id"])[0]["args"]


def test_the_mcp_knows_which_stages_launch_an_instance():
    """`LAUNCHING_STAGE_ACTIONS` in the MCP refuses the same stages the server does."""
    import re
    from pathlib import Path

    from control_plane.pipelines import INSTANCE_LAUNCHING_ACTIONS

    source = (Path(__file__).resolve().parents[1] / "api/mcp/src/lib/spend-cap.ts").read_text()
    match = re.search(
        r"export const LAUNCHING_STAGE_ACTIONS: ReadonlySet<string> = new Set\(\[([^\]]*)\]\);",
        source,
    )
    assert match, "LAUNCHING_STAGE_ACTIONS is not a literal set in spend-cap.ts"
    names = set(re.findall(r'"([^"]+)"', match[1]))
    assert names == set(INSTANCE_LAUNCHING_ACTIONS)
