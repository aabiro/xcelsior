"""An instance stops at the spending limit a person approved, and only an approval raises it.

Found 2026-12-06: an agent asked a person "may I run a 10-minute smoke test,
CA$0.0133?", then created a launch plan that authorized one hour of burn
(CA$0.08). The hour was an authorization, never a meter: nothing would have
stopped the instance at ten minutes, or at the hour, before the wallet ran dry.

The rules held here:

- the limit is part of the canonical spec, so the approval covers it, and an
  uncapped spec hashes exactly as it did before limits existed;
- minutes become money at the quoted rate, and the plan's estimate *is* the
  limit, so the approval page shows the number the person was told;
- the launch holds the whole limit (at least the hour admission requires);
- a rate rise beyond tolerance still produces a replacement plan, though the
  capped estimate itself never moves;
- the 30-second control loop stops a running instance while a margin of its
  budget is left, computed to the second, not from the five-minute charges;
- a wallet top-up does not raise the limit; an approved extension does;
- a stopped instance at its limit cannot be started again.

Real PostgreSQL; every test owns only its own rows.
"""

from __future__ import annotations

import uuid

import pytest

from control_plane.launch import spend_cap
from control_plane.launch.canonicalize import canonicalize, spec_hash
from control_plane.launch.service import (
    PlanConflict,
    Principal,
    approve,
    execute,
    get_owned_plan,
    preview,
)
from control_plane.launch.validation import validate_canonical_spec

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT 1 FROM action_plans LIMIT 0")
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None


@pytest.fixture
def scratch():
    made: dict[str, list[str]] = {"plans": [], "customers": [], "jobs": []}
    yield made
    if _pool is None:
        return
    with _pool.connection() as conn:
        for jid in made["jobs"]:
            conn.execute("UPDATE jobs SET wallet_hold_id = NULL WHERE job_id=%s", (jid,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (jid,))
        for pid in made["plans"]:
            conn.execute("DELETE FROM action_plans WHERE plan_id = %s", (pid,))
        for cid in made["customers"]:
            conn.execute(
                "DELETE FROM action_plans WHERE tenant_id=%s AND action_type=%s",
                (cid, spend_cap.EXTEND_ACTION),
            )
            conn.execute("DELETE FROM billing_cycles WHERE customer_id=%s", (cid,))
            conn.execute("DELETE FROM wallet_holds WHERE customer_id=%s", (cid,))
            conn.execute("DELETE FROM wallet_transactions WHERE customer_id=%s", (cid,))
            conn.execute("DELETE FROM wallets WHERE customer_id=%s", (cid,))
        conn.commit()


def _funded(scratch, prefix: str, deposit_cad: float = 1000.0) -> Principal:
    from billing import get_billing_engine

    tenant = f"{prefix}-{uuid.uuid4().hex[:10]}"
    scratch["customers"].append(tenant)
    get_billing_engine().deposit(tenant, deposit_cad, description="spend-cap test seed")
    return Principal(principal_id=f"u-{tenant}", tenant_id=tenant)


def _launch(**over) -> dict:
    req = {"name": "cap", "num_gpus": 1, "interactive": True, "gpu_model": "RTX 4090"}
    req.update(over)
    return req


# ── The limit is bound into the approved spec ───────────────────────────


def test_an_uncapped_spec_hashes_as_it_did_before_limits_existed():
    plain = canonicalize(_launch())
    assert "max_spend_micros" not in plain
    assert canonicalize(_launch(max_spend_micros=None)) == plain
    assert canonicalize(_launch(max_spend_micros=0)) == plain


def test_a_capped_spec_carries_its_limit_and_hashes_differently():
    plain = canonicalize(_launch())
    capped = canonicalize(_launch(max_spend_micros=13_334))
    assert capped["max_spend_micros"] == 13_334
    assert canonicalize(capped) == capped, "canonicalize must stay idempotent"
    assert spec_hash(capped) != spec_hash(plain)
    assert validate_canonical_spec(capped) == []


def test_a_limit_out_of_range_is_a_problem():
    spec = canonicalize(_launch())
    spec["max_spend_micros"] = spend_cap.MAX_SPEND_MICROS + 1
    codes = [p.code for p in validate_canonical_spec(spec)]
    assert "max_spend_out_of_range" in codes


# ── Minutes become money; the estimate is the limit ─────────────────────


def test_minutes_become_the_limit_and_the_estimate_is_that_limit(scratch):
    p = _funded(scratch, "cap-minutes")
    out = preview(_launch(max_runtime_minutes=10), principal=p)
    scratch["plans"].append(out["plan_id"])
    hourly = out["estimate"]["hourly_burn_micros"]
    assert hourly > 0
    cap = spend_cap.cap_from_minutes(hourly, 10)
    assert (
        out["estimate"]["estimate_micros"] == cap
    ), "the person must approve the amount they were told, not one hour of burn"
    assert out["spend_cap"]["max_spend_micros"] == cap
    assert out["spend_cap"]["runway_minutes"] == pytest.approx(10, abs=0.05)
    assert out["spend_cap"]["stop_margin_seconds"] == spend_cap.STOP_MARGIN_SECONDS
    plan = get_owned_plan(out["plan_id"], principal=p)["plan"]
    assert plan["canonical_spec"]["max_spend_micros"] == cap
    assert plan["spend_cap"]["max_spend_micros"] == cap
    assert plan["spend_cap"]["hourly_burn_micros"] == hourly


def test_an_uncapped_preview_says_so():
    from control_plane.launch.service import quote

    out = quote(_launch(), principal=Principal(principal_id="u", tenant_id="nobody"))
    assert out["spend_cap"] is None
    assert out["estimate"]["runway_hours"] == pytest.approx(1.0)


def test_a_limit_too_small_to_do_work_is_refused(scratch):
    p = _funded(scratch, "cap-small")
    out = preview(_launch(max_runtime_minutes=1), principal=p)
    assert out["ok"] is False
    assert [x["code"] for x in out["problems"]] == ["spend_cap_too_small"]
    assert out["plan_id"] is None


def test_money_and_minutes_together_are_refused(scratch):
    p = _funded(scratch, "cap-both")
    out = preview(_launch(max_runtime_minutes=10, max_spend_micros=50_000), principal=p)
    assert out["ok"] is False
    assert [x["code"] for x in out["problems"]] == ["spend_cap_ambiguous"]


def test_the_rest_api_refuses_both_fields():
    from pydantic import ValidationError

    from routes.instances import JobIn

    with pytest.raises(ValidationError):
        JobIn(name="x", max_spend_micros=50_000, max_runtime_minutes=10)


# ── Execute holds the whole limit, and still sees a rate rise ──────────


def test_execute_holds_the_whole_limit_and_admits_it(scratch):
    p = _funded(scratch, "cap-exec")
    out = preview(_launch(max_runtime_minutes=10), principal=p)
    pid = out["plan_id"]
    scratch["plans"].append(pid)
    cap = out["spend_cap"]["max_spend_micros"]
    approve(pid, principal=p, is_human=True)
    result = execute(pid, principal=p)
    assert result["ok"] is True
    job_id = result["job"]["job_id"]
    scratch["jobs"].append(job_id)
    with _pool.connection() as conn:
        held = conn.execute(
            "SELECT amount_micros FROM wallet_holds WHERE customer_id=%s AND idempotency_key=%s",
            (p.tenant_id, f"plan:{pid}"),
        ).fetchone()[0]
        launch_spec = conn.execute(
            "SELECT spec->'launch_spec' FROM jobs WHERE job_id=%s", (job_id,)
        ).fetchone()[0]
    # Admission funds at least one hour of the tier quote; a ten-minute limit
    # holds the hour, and a limit above an hour holds the whole limit.
    assert int(held) == max(cap, out["estimate"]["hourly_burn_micros"])
    assert launch_spec["max_spend_micros"] == cap


def test_a_limit_longer_than_an_hour_holds_the_whole_limit(scratch):
    p = _funded(scratch, "cap-long")
    out = preview(_launch(max_runtime_minutes=180), principal=p)
    pid = out["plan_id"]
    scratch["plans"].append(pid)
    approve(pid, principal=p, is_human=True)
    result = execute(pid, principal=p)
    scratch["jobs"].append(result["job"]["job_id"])
    with _pool.connection() as conn:
        held = conn.execute(
            "SELECT amount_micros FROM wallet_holds WHERE customer_id=%s AND idempotency_key=%s",
            (p.tenant_id, f"plan:{pid}"),
        ).fetchone()[0]
    assert int(held) == out["spend_cap"]["max_spend_micros"]


def test_a_capped_plan_still_sees_a_rate_rise_beyond_tolerance(scratch):
    """The capped estimate never moves, so a rate rise must be judged by runway."""
    p = _funded(scratch, "cap-rate")
    out = preview(_launch(max_runtime_minutes=10), principal=p)
    pid = out["plan_id"]
    scratch["plans"].append(pid)
    approve(pid, principal=p, is_human=True)
    with _pool.connection() as conn:
        version = conn.execute(
            "SELECT pricing_version FROM action_plans WHERE plan_id=%s", (pid,)
        ).fetchone()[0]
        parts = version.split(":")
        parts[1] = str(max(1, int(parts[1]) // 2))  # approved at half today's rate
        conn.execute(
            "UPDATE action_plans SET pricing_version=%s WHERE plan_id=%s",
            (":".join(parts), pid),
        )
        conn.commit()
    result = execute(pid, principal=p)
    assert result["ok"] is False
    assert result["code"] == "quote_changed"
    replacement = result["replacement_plan"]
    scratch["plans"].append(replacement["plan_id"])
    assert replacement["spend_cap"]["max_spend_micros"] == out["spend_cap"]["max_spend_micros"]


# ── The control loop stops a running instance before the limit ─────────


def _recording_stops(engine, monkeypatch) -> list[tuple[str, str]]:
    stopped: list[tuple[str, str]] = []

    def _stop(job_id, reason="user_stopped", *, expected_authority=None):
        stopped.append((job_id, reason))
        return {"stopped": True}

    monkeypatch.setattr(engine, "stop_instance", _stop)
    return stopped


def test_the_loop_stops_an_instance_once_less_than_the_margin_is_left(scratch, monkeypatch):
    from billing import get_billing_engine
    from tests.fixtures.native_runtime import running_instance

    engine = get_billing_engine()
    owner = _funded(scratch, "cap-loop").tenant_id
    stopped = _recording_stops(engine, monkeypatch)
    # 3.6/h is 1,000 micros a second: ten minutes in, 600,000 is spent.
    with running_instance(
        owner=owner, cost_per_hour=3.6, age_sec=600, max_spend_micros=650_000
    ) as native:
        engine.stop_jobs_over_spend_cap()
        assert (
            native["job_id"],
            "spend_cap_reached",
        ) in stopped, "50 seconds of budget left is inside the 60-second margin"


def test_the_loop_leaves_an_instance_with_budget_left_running(scratch, monkeypatch):
    from billing import get_billing_engine
    from tests.fixtures.native_runtime import running_instance

    engine = get_billing_engine()
    owner = _funded(scratch, "cap-room").tenant_id
    stopped = _recording_stops(engine, monkeypatch)
    with running_instance(
        owner=owner, cost_per_hour=3.6, age_sec=600, max_spend_micros=2_000_000
    ) as native:
        engine.stop_jobs_over_spend_cap()
        assert native["job_id"] not in [job for job, _ in stopped]
        with _pool.connection() as conn:
            from psycopg.rows import dict_row

            conn.row_factory = dict_row
            job = conn.execute(
                "SELECT job_id, host_id, spec->>'owner' AS owner FROM jobs WHERE job_id=%s",
                (native["job_id"],),
            ).fetchone()
            spend = engine.gpu_spend_to_date(conn, job)
        assert (
            590_000 <= spend["spent_micros"] <= 700_000
        ), "spend is computed to the second, before any five-minute charge lands"


def test_an_uncapped_instance_is_never_stopped_by_the_loop(scratch, monkeypatch):
    from billing import get_billing_engine
    from tests.fixtures.native_runtime import running_instance

    engine = get_billing_engine()
    owner = _funded(scratch, "cap-none").tenant_id
    stopped = _recording_stops(engine, monkeypatch)
    with running_instance(owner=owner, cost_per_hour=3.6, age_sec=7200) as native:
        engine.stop_jobs_over_spend_cap()
        assert native["job_id"] not in [job for job, _ in stopped]


# ── Only an approval raises the limit ───────────────────────────────────


def test_a_top_up_does_not_raise_the_limit_and_an_approved_extension_does(scratch, monkeypatch):
    from billing import get_billing_engine
    from control_plane.launch.spend_cap_plans import extend_now, instance_status
    from tests.fixtures.native_runtime import running_instance

    engine = get_billing_engine()
    person = _funded(scratch, "cap-extend")
    stopped = _recording_stops(engine, monkeypatch)
    with running_instance(
        owner=person.tenant_id, cost_per_hour=3.6, age_sec=600, max_spend_micros=650_000
    ) as native:
        job_id = native["job_id"]
        engine.deposit(person.tenant_id, 500, description="a top-up")
        status = instance_status(job_id)
        assert status["capped"] is True
        assert status["cap_micros"] == 650_000, "a wallet top-up must not raise the limit"
        engine.stop_jobs_over_spend_cap()
        assert (job_id, "spend_cap_reached") in stopped

        stopped.clear()
        result = extend_now(job_id, principal=person, add_micros=1_000_000)
        assert result["applied"] is True
        assert result["spend_cap"]["cap_micros"] == 1_650_000
        assert result["spend_cap"]["extensions_micros"] == 1_000_000
        engine.stop_jobs_over_spend_cap()
        assert job_id not in [job for job, _ in stopped]

        with _pool.connection() as conn:
            plan = conn.execute(
                "SELECT status, approval_method, estimate_micros FROM action_plans "
                "WHERE plan_id=%s",
                (result["plan_id"],),
            ).fetchone()
        assert plan == ("succeeded", "human", 1_000_000)


def test_an_agent_asking_for_more_gets_a_plan_a_person_must_approve(scratch):
    from tests.fixtures.native_runtime import running_instance
    from control_plane.launch.spend_cap_plans import execute_extension, preview_extension

    agent = _funded(scratch, "cap-agent")
    with running_instance(
        owner=agent.tenant_id, cost_per_hour=3.6, age_sec=60, max_spend_micros=650_000
    ) as native:
        job_id = native["job_id"]
        plan = preview_extension(job_id, principal=agent, add_micros=300_000)
        assert plan["applied"] is False
        assert plan["approval_mode"] == "human"
        assert plan["approval_url"] == f"/dashboard/launch-plans/{plan['plan_id']}"
        with pytest.raises(PlanConflict) as refused:
            execute_extension(plan["plan_id"], principal=agent)
        assert refused.value.code == "plan_not_approved"
        with pytest.raises(PlanConflict):
            approve(plan["plan_id"], principal=agent, is_human=False)

        approve(plan["plan_id"], principal=agent, is_human=True)
        applied = execute_extension(plan["plan_id"], principal=agent)
        assert applied["spend_cap"]["cap_micros"] == 950_000
        again = execute_extension(plan["plan_id"], principal=agent)
        assert again["idempotent"] is True


def test_an_instance_without_a_limit_has_nothing_to_extend(scratch):
    from tests.fixtures.native_runtime import running_instance
    from control_plane.launch.spend_cap_plans import instance_status, preview_extension

    person = _funded(scratch, "cap-uncapped")
    with running_instance(owner=person.tenant_id, cost_per_hour=3.6, age_sec=60) as native:
        assert instance_status(native["job_id"])["capped"] is False
        with pytest.raises(PlanConflict) as refused:
            preview_extension(native["job_id"], principal=person, add_micros=1_000)
        assert refused.value.code == "instance_not_capped"


def test_someone_elses_instance_is_not_found(scratch):
    from tests.fixtures.native_runtime import running_instance
    from control_plane.launch.service import PlanNotFound
    from control_plane.launch.spend_cap_plans import preview_extension

    owner = _funded(scratch, "cap-owner")
    stranger = _funded(scratch, "cap-stranger")
    with running_instance(
        owner=owner.tenant_id, cost_per_hour=3.6, age_sec=60, max_spend_micros=650_000
    ) as native:
        with pytest.raises(PlanNotFound):
            preview_extension(native["job_id"], principal=stranger, add_micros=1_000)


# ── A stopped instance at its limit stays stopped ───────────────────────


def test_a_stopped_instance_at_its_limit_cannot_be_started(scratch):
    from billing import get_billing_engine
    from psycopg.types.json import Jsonb

    engine = get_billing_engine()
    owner = _funded(scratch, "cap-start").tenant_id
    job_id = f"cap-{uuid.uuid4().hex[:12]}"
    spec = {"launch_spec": canonicalize(_launch(max_spend_micros=650_000))}
    with _pool.connection() as conn:
        conn.execute(
            """INSERT INTO billing_cycles
               (cycle_id, job_id, customer_id, host_id, resource_type, period_start,
                period_end, duration_seconds, rate_per_hour, gpu_model, tier,
                amount_micros, status, created_at)
               VALUES (%s, %s, %s, 'h', 'gpu', 0, 600, 600, 3.6, '', '', 600000,
                       'charged', 0)""",
            (f"BC-cap-{uuid.uuid4().hex[:8]}", job_id, owner),
        )
        conn.commit()
        assert engine._spend_cap_blocks_start(conn, {"job_id": job_id, "spec": Jsonb(spec).obj})
        assert (
            engine._spend_cap_blocks_start(
                conn,
                {"job_id": job_id, "spec": {"launch_spec": canonicalize(_launch())}},
            )
            is None
        ), "an uncapped instance starts as before"


def test_a_retried_add_budget_click_adds_the_amount_once(scratch):
    from tests.fixtures.native_runtime import running_instance
    from control_plane.launch.spend_cap_plans import extend_now

    person = _funded(scratch, "cap-retry")
    key = f"click-{uuid.uuid4().hex}"
    with running_instance(
        owner=person.tenant_id, cost_per_hour=3.6, age_sec=60, max_spend_micros=650_000
    ) as native:
        first = extend_now(
            native["job_id"], principal=person, add_micros=100_000, idempotency_key=key
        )
        second = extend_now(
            native["job_id"], principal=person, add_micros=100_000, idempotency_key=key
        )
        assert first["plan_id"] == second["plan_id"]
        assert second["idempotent"] is True
        from control_plane.launch.spend_cap_plans import instance_status

        assert instance_status(native["job_id"])["cap_micros"] == 750_000
