"""Track B B2.4 — action-plan approval and revoke (§14.2).

Server-bound approval: a standing policy self-approves only inside its
ceilings, a human approves everything else, and ``confirm:true`` never
approves anything. The gate pins the three isolation/safety properties:

- a plan cannot be approved across a tenant boundary;
- a plan that has fallen outside its standing policy cannot auto-approve;
- approval (and revoke) is idempotent.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from api import app
from control_plane.launch.service import (
    Principal,
    PlanConflict,
    PlanNotFound,
    approve,
    preview,
    revoke,
)

try:
    from db import _get_pg_pool

    _pool = _get_pg_pool()
    with _pool.connection() as _c:
        _c.execute("SELECT to_regclass('action_plans')").fetchone()
except Exception as _e:  # pragma: no cover
    pytestmark = pytest.mark.skip(f"no pg pool: {_e}")
    _pool = None

client = TestClient(app)


@pytest.fixture
def scratch():
    """Track plans and policies to delete after the test."""
    made = {"plans": [], "policies": []}
    yield made
    if _pool is None:
        return
    with _pool.connection() as conn:
        for pid in made["plans"]:
            conn.execute("DELETE FROM action_plans WHERE plan_id = %s", (pid,))
        for cid, tid in made["policies"]:
            conn.execute(
                "DELETE FROM mcp_client_policies WHERE client_id = %s AND tenant_id = %s",
                (cid, tid),
            )
        conn.commit()


def _tenant() -> str:
    return f"t-{uuid.uuid4().hex[:10]}"


def _preview(principal, scratch, **over):
    req = {"name": "b24", "num_gpus": 1, "interactive": True, "gpu_model": "RTX 4090"}
    req.update(over)
    result = preview(req, principal=principal)
    scratch["plans"].append(result["plan_id"])
    return result


def _add_policy(scratch, *, client_id, tenant_id, per_action_max_micros, auto_approve=True):
    with _pool.connection() as conn:
        conn.execute(
            "INSERT INTO mcp_client_policies "
            "(client_id, tenant_id, per_action_max_micros, auto_approve) "
            "VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (client_id, tenant_id) DO UPDATE "
            "SET per_action_max_micros = EXCLUDED.per_action_max_micros, "
            "    auto_approve = EXCLUDED.auto_approve",
            (client_id, tenant_id, per_action_max_micros, auto_approve),
        )
        conn.commit()
    scratch["policies"].append((client_id, tenant_id))


# ── Isolation ────────────────────────────────────────────────────────


def test_cross_tenant_cannot_approve(scratch):
    owner = Principal(principal_id="u1", tenant_id=_tenant())
    result = _preview(owner, scratch)
    intruder = Principal(principal_id="u2", tenant_id=_tenant())
    with pytest.raises(PlanNotFound):
        approve(result["plan_id"], principal=intruder, is_human=True)


def test_cross_tenant_cannot_revoke(scratch):
    owner = Principal(principal_id="u1", tenant_id=_tenant())
    result = _preview(owner, scratch)
    intruder = Principal(principal_id="u2", tenant_id=_tenant())
    with pytest.raises(PlanNotFound):
        revoke(result["plan_id"], principal=intruder)


# ── Human approval ───────────────────────────────────────────────────


def test_human_approves_quoted_plan(scratch):
    owner = Principal(principal_id="u1", tenant_id=_tenant())
    result = _preview(owner, scratch)
    assert result["approval_mode"] == "human"
    out = approve(result["plan_id"], principal=owner, is_human=True)
    assert out["plan"]["status"] == "approved"
    assert out["plan"]["approval_method"] == "human"


def test_machine_cannot_do_human_approval(scratch):
    owner = Principal(principal_id="u1", tenant_id=_tenant())
    result = _preview(owner, scratch)
    with pytest.raises(PlanConflict) as ei:
        approve(result["plan_id"], principal=owner, is_human=False)
    assert ei.value.code == "human_approval_required"


def test_approval_is_idempotent(scratch):
    owner = Principal(principal_id="u1", tenant_id=_tenant())
    result = _preview(owner, scratch)
    first = approve(result["plan_id"], principal=owner, is_human=True)
    second = approve(result["plan_id"], principal=owner, is_human=True)
    assert first["idempotent"] is False
    assert second["idempotent"] is True
    assert second["plan"]["status"] == "approved"
    # Version did not advance on the idempotent re-approve.
    assert second["plan"]["version"] == first["plan"]["version"]


def test_stale_expected_version_is_refused(scratch):
    owner = Principal(principal_id="u1", tenant_id=_tenant())
    result = _preview(owner, scratch)
    with pytest.raises(PlanConflict) as exc:
        approve(
            result["plan_id"],
            principal=owner,
            is_human=True,
            expected_version=999,
        )
    assert exc.value.code == "stale_plan_version"


# ── Standing policy ──────────────────────────────────────────────────


def test_a_protected_workspace_needs_the_current_passphrase_even_inside_a_spending_limit(scratch):
    """Exercise the real plan store and verifier without submitting a job."""
    import secrets

    from control_plane.db import control_plane_transaction
    from control_plane.launch import action_plans, service
    from control_plane.launch.canonicalize import canonicalize, spec_hash
    from money import CURRENCY

    secret = secrets.token_urlsafe(32)
    rotated = secrets.token_urlsafe(32)
    with control_plane_transaction() as conn:
        owner, tenant = conn.execute("SELECT current_user, gen_random_uuid()::text").fetchone()
        price = conn.execute(
            "SELECT id, gpu_model, base_rate_micros FROM gpu_pricing "
            "WHERE active AND base_rate_micros > 0 ORDER BY id LIMIT 1"
        ).fetchone()
        assert price
        price_id, model, limit = price
        principal = Principal(principal_id=owner, tenant_id=tenant)
        spec = canonicalize({"name": tenant, "gpu_model": model, "max_spend_micros": limit})

    def prepare():
        with control_plane_transaction() as conn:
            plan = action_plans.create_quoted_plan(
                conn,
                action_type="create_instance",
                principal_id=owner,
                client_id=None,
                tenant_id=tenant,
                team_id=None,
                canonical_args=spec,
                canonical_args_hash=spec_hash(spec),
                spec_hash=spec_hash(spec),
                quote_id=str(uuid.uuid4()),
                pricing_version=f"{price_id}:{limit}",
                estimate_micros=limit,
                currency=CURRENCY,
                price_tolerance_bps=service.DEFAULT_TOLERANCE_BPS,
                required_scopes=service.ACTION_REQUIRED_SCOPES["create_instance"],
                approval_mode="standing_policy",
                ttl_sec=service.plan_ttl_sec(),
            )
        plan_id = str(plan["plan_id"])
        scratch["plans"].append(plan_id)
        return plan_id

    def stored_credential():
        with control_plane_transaction() as conn:
            return conn.execute(
                "SELECT verifier, generation FROM launch_passphrases WHERE tenant_id = %s",
                (tenant,),
            ).fetchone()

    # Enrollment must also cover a plan prepared before the setting changed.
    pid = prepare()
    check = service.verify_launch_passphrase
    change = service.update_launch_passphrase
    assert change(tenant, "", replacement=secret)
    active = secret
    try:
        initial = stored_credential()
        assert initial and initial[0].startswith("$argon2id$")
        view = service.get_owned_plan(pid, principal=principal)["plan"]
        assert view["passphrase_required"]
        assert secret not in str(view)
        with pytest.raises(service.LaunchPlanError, match="Check the launch passphrase"):
            check(tenant, pid, rotated)
        with pytest.raises(service.LaunchPlanError, match="Check the launch passphrase"):
            change(tenant, rotated, replacement=None)
        for human in (False, True):
            with pytest.raises(service.LaunchPlanError) as denied:
                approve(pid, principal=principal, is_human=human)
            assert denied.value.code == "launch_passphrase_required"
        proof = check(tenant, pid, secret)
        revision = view["launch_revision"]
        assert proof != revision and proof not in str(view)
        unlock = service.LaunchUnlock(revision, proof)
        # A protected request reaches the existing launch price check in
        # this call. The catalog row above is not a current versioned quote,
        # so the exact-rate check must refuse it before funding. A failure
        # leaves no approval an agent could spend later.
        with pytest.raises(PlanConflict) as repriced:
            service.execute(pid, principal=principal, unlock=unlock)
        assert repriced.value.code == "quote_changed"
        with pytest.raises(PlanConflict) as pending:
            service.execute(pid, principal=principal)
        assert pending.value.code == "plan_not_approved"
        with control_plane_transaction() as conn:
            waiting = action_plans.get_plan_for_update(conn, pid)
            assert waiting and waiting["status"] == view["status"]
            assert waiting["approval_session_id"] is None and waiting["job_id"] is None
            assert waiting["wallet_hold_id"] is None and waiting["version"] == view["version"]
        # Verification by itself creates no approval a later call could use.
        with pytest.raises(service.LaunchPlanError) as parked:
            approve(pid, principal=principal, is_human=True)
        assert parked.value.code == "launch_passphrase_required"
        assert stored_credential() == initial

        # Same passphrase, fresh verification. Proof from the first launch cannot unlock the next.
        second = prepare()
        second_proof = check(tenant, second, secret)
        assert second_proof != proof
        with pytest.raises(PlanConflict) as switched:
            service.execute(second, principal=principal, unlock=unlock)
        assert switched.value.code == "launch_changed"
        second_view = service.get_owned_plan(second, principal=principal)["plan"]
        with pytest.raises(service.LaunchPlanError) as crossed:
            service.execute(
                second,
                principal=principal,
                unlock=service.LaunchUnlock(second_view["launch_revision"], proof),
            )
        assert crossed.value.code == "launch_passphrase_required"
        # Use a real row lock and an isolated rollback to test the successful
        # transition and its one-use property without a funded job.
        with control_plane_transaction() as conn:
            with conn.transaction(force_rollback=True):
                locked = action_plans.get_plan_for_update(conn, second)
                assert locked
                second_unlock = service.LaunchUnlock(second_view["launch_revision"], second_proof)
                authorized = service.unlock_for_execution(conn, locked, principal, second_unlock)
                service.require_launch_proof(conn, authorized, unlock=second_unlock)
                with pytest.raises(PlanConflict) as replay:
                    service.require_launch_proof(conn, authorized)
                assert replay.value.code == "launch_protection_changed"
                with pytest.raises(PlanConflict):
                    service.require_launch_proof(conn, authorized, unlock=unlock)
                assert authorized["status"] == "approved"
                with pytest.raises(PlanConflict) as duplicate:
                    service.unlock_for_execution(conn, authorized, principal, second_unlock)
                assert duplicate.value.code == "plan_not_waiting"
        second_after = service.get_owned_plan(second, principal=principal)["plan"]
        assert second_after["status"] == second_view["status"]
        assert "approval_session_id" not in second_after
        assert stored_credential() == initial

        third = prepare()
        old_page = service.get_owned_plan(third, principal=principal)["plan"]
        assert change(tenant, secret, replacement=rotated)
        active = rotated
        current_proof = check(tenant, third, rotated)
        with pytest.raises(PlanConflict) as stale:
            service.execute(
                third,
                principal=principal,
                unlock=service.LaunchUnlock(old_page["launch_revision"], current_proof),
            )
        assert stale.value.code == "launch_changed"
        revoke(third, principal=principal)
        with pytest.raises(PlanConflict) as cancelled:
            service.execute(
                third,
                principal=principal,
                unlock=service.LaunchUnlock(old_page["launch_revision"], current_proof),
            )
        assert cancelled.value.code == "plan_not_waiting"
        assert stored_credential() != initial
        with control_plane_transaction() as conn, pytest.raises(PlanConflict) as refused:
            service.require_launch_proof(conn, authorized, unlock=second_unlock)
        assert refused.value.code == "launch_protection_changed"
    finally:
        change(tenant, active, replacement=None)
    assert stored_credential() is None
    with control_plane_transaction() as conn, pytest.raises(PlanConflict) as disabled:
        service.require_launch_proof(conn, authorized, unlock=second_unlock)
    assert disabled.value.code == "launch_protection_changed"


def test_within_policy_auto_approves(scratch):
    tenant = _tenant()
    client_id = f"c-{uuid.uuid4().hex[:8]}"
    _add_policy(scratch, client_id=client_id, tenant_id=tenant, per_action_max_micros=10**9)
    principal = Principal(principal_id="u1", tenant_id=tenant, client_id=client_id)
    result = _preview(principal, scratch)
    assert result["approval_mode"] == "standing_policy"
    out = approve(result["plan_id"], principal=principal, is_human=False)
    assert out["plan"]["status"] == "approved"
    assert out["plan"]["approval_method"] == "standing_policy"


def test_out_of_policy_cannot_auto_approve(scratch):
    tenant = _tenant()
    client_id = f"c-{uuid.uuid4().hex[:8]}"
    # Grant auto-approve within a generous limit so the *plan* is created in
    # standing_policy mode …
    _add_policy(scratch, client_id=client_id, tenant_id=tenant, per_action_max_micros=10**9)
    principal = Principal(principal_id="u1", tenant_id=tenant, client_id=client_id)
    result = _preview(principal, scratch)
    assert result["approval_mode"] == "standing_policy"
    # … then tighten the ceiling below the estimate. Approval must now refuse
    # to self-approve and demand a human.
    _add_policy(scratch, client_id=client_id, tenant_id=tenant, per_action_max_micros=1)
    with pytest.raises(PlanConflict) as ei:
        approve(result["plan_id"], principal=principal, is_human=False)
    assert ei.value.code == "auto_approval_denied"


# ── Revoke ───────────────────────────────────────────────────────────


def test_revoke_then_idempotent(scratch):
    owner = Principal(principal_id="u1", tenant_id=_tenant())
    result = _preview(owner, scratch)
    first = revoke(result["plan_id"], principal=owner, reason="changed mind")
    assert first["plan"]["status"] == "revoked"
    second = revoke(result["plan_id"], principal=owner)
    assert second["idempotent"] is True


def test_cannot_approve_a_revoked_plan(scratch):
    owner = Principal(principal_id="u1", tenant_id=_tenant())
    result = _preview(owner, scratch)
    revoke(result["plan_id"], principal=owner)
    with pytest.raises(PlanConflict) as ei:
        approve(result["plan_id"], principal=owner, is_human=True)
    assert ei.value.code == "plan_not_approvable"


# ── HTTP surface smoke ───────────────────────────────────────────────


def test_http_approve_unknown_plan_is_404(scratch):
    reg = client.post(
        "/api/auth/register",
        json={"email": "b24-http@xcelsior.ca", "password": "Str0ngPass!abc"},
    ).json()
    token = reg["access_token"]
    resp = client.post(
        f"/api/v1/launch-plans/{uuid.uuid4()}/approve",
        headers={"Authorization": f"Bearer {token}"},
        json={"confirm": True},
    )
    assert resp.status_code == 404
