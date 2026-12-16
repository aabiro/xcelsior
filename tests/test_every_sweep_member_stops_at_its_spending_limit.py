"""Every member of an image sweep stops at the spending limit a person approved.

A sweep launches up to sixty-four instances from one approval, and until now
none of them carried a limit: each ran until it was stopped or the wallet was
empty, and the plan's estimate was one hour of each. Now a sweep states a limit
per member (money, or minutes converted at the member's rate), the limit is
bound into the approved plan and into each member's canonical launch spec, the
plan's estimate is the member count times it, and each member's wallet hold is
its limit. An agent must give one, as for a single launch; a person in the
dashboard may still sweep without one.

Real PostgreSQL for the plan; the launches themselves are recorded, not run.
"""

from __future__ import annotations

import os
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

try:
    from db import _get_pg_pool

    with _get_pg_pool().connection() as _c:
        _has = (
            _c.execute("SELECT to_regclass('image_sweeps')").fetchone()[0] is not None
            and _c.execute("SELECT to_regclass('action_plans')").fetchone()[0] is not None
        )
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no database: {_e}")
else:
    if not _has:  # pragma: no cover
        pytestmark = pytest.mark.skip("test database is behind migration 113")

from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

DIGEST = "reg.example/o/img@sha256:" + "c" * 64
GPU = "RTX 4090"

AGENT = {
    "email": "agent@xcelsior.ca",
    "role": "user",
    "auth_type": "client_credentials",
    "grant_type": "client_credentials",
    "client_id": "agent-client",
    "scopes": ["instances:write", "instances:read"],
}
PERSON = {
    "email": "person@xcelsior.ca",
    "role": "user",
    "auth_type": "oauth_access_token",
    "session_type": "browser",
    "client_id": "xcelsior-web",
    "scopes": [],
}


@pytest.fixture
def tenant():
    tag = f"sweep-cap-{uuid.uuid4().hex[:10]}"
    yield tag
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "DELETE FROM image_sweep_members WHERE sweep_id IN "
            "(SELECT sweep_id FROM image_sweeps WHERE tenant_id = %s)",
            (tag,),
        )
        conn.execute("DELETE FROM image_sweeps WHERE tenant_id = %s", (tag,))
        conn.execute("DELETE FROM user_images WHERE owner_id = %s", (tag,))
        conn.execute("DELETE FROM action_plans WHERE tenant_id = %s", (tag,))
        conn.commit()


@pytest.fixture
def image(tenant):
    image_id = f"img-{uuid.uuid4().hex[:12]}"
    with _get_pg_pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO user_images
                   (image_id, owner_id, name, tag, image_ref, image_digest,
                    status, created_at, deleted_at)
            VALUES (%s, %s, 'sweep-cap', 'v1', %s, %s, 'ready', 0, 0)
            """,
            (image_id, tenant, "reg.example/o/img:v1", DIGEST),
        )
        conn.commit()
    return image_id


def _client(monkeypatch, tenant: str, who: dict) -> TestClient:
    import api as api_mod
    import routes.instances as inst

    principal = {**who, "user_id": f"u-{tenant}", "customer_id": tenant}
    monkeypatch.setattr(inst, "_require_auth", lambda request: dict(principal))
    monkeypatch.setattr(inst, "_user_image_scope_owner_id", lambda user: tenant)
    return TestClient(api_mod.app)


def _hourly_micros() -> int:
    from billing import get_billing_engine
    from money import cad_to_micros

    return cad_to_micros(get_billing_engine().estimate_launch_hold_cad(gpu_model=GPU, num_gpus=1))


def _plan_row(plan_id: str) -> dict:
    with _get_pg_pool().connection() as conn:
        row = conn.execute(
            "SELECT canonical_args, estimate_micros FROM action_plans WHERE plan_id = %s",
            (plan_id,),
        ).fetchone()
    canonical = row["canonical_args"] if isinstance(row, dict) else row[0]
    estimate = row["estimate_micros"] if isinstance(row, dict) else row[1]
    return {"canonical_args": dict(canonical), "estimate_micros": int(estimate)}


# ── Refusals ────────────────────────────────────────────────────────────


def test_a_sweep_takes_money_or_minutes_not_both():
    from routes.instances import _SweepIn

    with pytest.raises(ValidationError):
        _SweepIn(image_id="i", count=2, max_spend_micros=500_000, max_runtime_minutes=30)


def test_an_agents_sweep_without_a_limit_is_refused_before_anything_else(monkeypatch, tenant):
    c = _client(monkeypatch, tenant, AGENT)
    # No image exists: the limit is refused first, so the answer is not a 404.
    r = c.post("/api/v1/image-sweeps", json={"image_id": "img-none", "count": 3, "gpu_model": GPU})
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "spend_limit_required"
    with _get_pg_pool().connection() as conn:
        plans = conn.execute(
            "SELECT count(*) FROM action_plans WHERE tenant_id = %s", (tenant,)
        ).fetchone()[0]
    assert plans == 0, "a refused sweep still wrote a plan"


def test_a_person_may_still_sweep_without_a_limit(monkeypatch, tenant, image):
    c = _client(monkeypatch, tenant, PERSON)
    r = c.post("/api/v1/image-sweeps", json={"image_id": image, "count": 2, "gpu_model": GPU})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["spend_cap"] is None
    canonical = _plan_row(body["plan_id"])["canonical_args"]
    assert "max_spend_micros" not in canonical, "an uncapped sweep's hash changed"
    assert "max_runtime_minutes" not in canonical
    assert body["estimate_micros"] == _hourly_micros() * 2


def test_a_limit_too_small_to_do_work_is_refused(monkeypatch, tenant, image):
    c = _client(monkeypatch, tenant, AGENT)
    r = c.post(
        "/api/v1/image-sweeps",
        json={"image_id": image, "count": 2, "gpu_model": GPU, "max_runtime_minutes": 1},
    )
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "spend_cap_too_small"


# ── The limit is bound, and the estimate is count × limit ──────────────


def test_minutes_become_a_per_member_limit_and_the_estimate_is_count_times_it(
    monkeypatch, tenant, image
):
    from control_plane.launch import spend_cap

    c = _client(monkeypatch, tenant, AGENT)
    r = c.post(
        "/api/v1/image-sweeps",
        json={"image_id": image, "count": 3, "gpu_model": GPU, "max_runtime_minutes": 30},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    cap = spend_cap.cap_from_minutes(_hourly_micros(), 30)
    assert body["spend_cap"]["max_spend_micros"] == cap
    assert body["spend_cap"]["runway_minutes"] == pytest.approx(30, abs=0.05)
    assert body["spend_cap"]["members"] == 3
    assert body["spend_cap"]["total_max_spend_micros"] == cap * 3
    assert body["estimate_micros"] == cap * 3
    assert body["expires_at"]

    row = _plan_row(body["plan_id"])
    assert row["estimate_micros"] == cap * 3, "the approved estimate is not count × limit"
    assert row["canonical_args"]["max_spend_micros"] == cap, "the approval does not bind the limit"
    assert (
        "max_runtime_minutes" not in row["canonical_args"]
    ), "the approval binds minutes, which buy a different amount if the rate moves"


def test_an_amount_is_bound_as_given(monkeypatch, tenant, image):
    c = _client(monkeypatch, tenant, AGENT)
    r = c.post(
        "/api/v1/image-sweeps",
        json={"image_id": image, "count": 2, "gpu_model": GPU, "max_spend_micros": 2_000_000},
    )
    assert r.status_code == 200, r.text
    assert _plan_row(r.json()["plan_id"])["canonical_args"]["max_spend_micros"] == 2_000_000
    assert r.json()["estimate_micros"] == 4_000_000


def test_each_member_is_launched_and_funded_with_the_approved_limit(monkeypatch, tenant, image):
    import routes.instances as inst

    c = _client(monkeypatch, tenant, AGENT)
    created = c.post(
        "/api/v1/image-sweeps",
        json={"image_id": image, "count": 2, "gpu_model": GPU, "max_spend_micros": 1_500_000},
    )
    assert created.status_code == 200, created.text
    plan_id = created.json()["plan_id"]
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE action_plans SET status = 'approved', approved_at = clock_timestamp() "
            " WHERE plan_id = %s",
            (plan_id,),
        )
        conn.commit()

    holds: list[dict] = []
    launches: list[dict] = []

    def _preflight(customer_id, **kwargs):
        holds.append(kwargs)
        return None

    def _submit(name, vram, priority, **kwargs):
        launches.append(kwargs)
        return {"job_id": f"job-{uuid.uuid4().hex[:8]}", "host_id": ""}

    monkeypatch.setattr(inst, "_wallet_preflight", _preflight)
    monkeypatch.setattr(inst, "submit_job", _submit)

    r = c.post(f"/api/v1/image-sweep-plans/{plan_id}/execute")
    assert r.status_code == 200, r.text
    assert len(launches) == 2
    assert [k["max_spend_micros"] for k in launches] == [1_500_000, 1_500_000], (
        "a member was launched without the limit in its launch spec, so the control loop "
        "would never stop it"
    )
    assert [k["hold_micros"] for k in holds] == [1_500_000, 1_500_000]


def test_a_members_launch_spec_carries_the_limit_the_control_loop_reads():
    from control_plane.launch import spend_cap
    from control_plane.launch.canonicalize import canonicalize

    spec = canonicalize({"name": "sweep-0", "image": DIGEST, "max_spend_micros": 1_500_000})
    assert spend_cap.launch_cap_of({"launch_spec": spec}) == 1_500_000
