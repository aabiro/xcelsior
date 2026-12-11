"""An approved image sweep runs once, and only while the plan is still valid.

Two executes of one plan must launch one set of members. A plan past its
expiry is refused. Two sweeps of the same image are two approvals, so each
reserves its own funds.
"""

from __future__ import annotations

import os
import threading
import uuid
from unittest.mock import MagicMock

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

DIGEST = "reg.example/o/img@sha256:" + "d" * 64
GPU = "RTX 4090"
PERSON = {
    "email": "person@xcelsior.ca",
    "role": "user",
    "auth_type": "oauth_access_token",
    "session_type": "browser",
    "client_id": "xcelsior-web",
    "scopes": ["instances:write", "instances:read"],
}


@pytest.fixture
def tenant():
    tag = f"sweep-once-{uuid.uuid4().hex[:10]}"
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
        conn.execute("DELETE FROM wallet_holds WHERE customer_id = %s", (tag,))
        conn.execute("DELETE FROM wallet_transactions WHERE customer_id = %s", (tag,))
        conn.execute("DELETE FROM wallets WHERE customer_id = %s", (tag,))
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
            VALUES (%s, %s, 'sweep-once', 'v1', %s, %s, 'ready', 0, 0)
            """,
            (image_id, tenant, "reg.example/o/img:v1", DIGEST),
        )
        conn.commit()
    return image_id


def _client(monkeypatch, tenant: str) -> TestClient:
    import api as api_mod
    import routes.instances as inst

    principal = {**PERSON, "user_id": f"u-{tenant}", "customer_id": tenant}
    monkeypatch.setattr(inst, "_require_auth", lambda request: dict(principal))
    monkeypatch.setattr(inst, "_user_image_scope_owner_id", lambda user: tenant)
    return TestClient(api_mod.app)


def _approve(plan_id: str, *, expired: bool = False) -> None:
    with _get_pg_pool().connection() as conn:
        if expired:
            conn.execute(
                "UPDATE action_plans SET status = 'approved', "
                "approved_at = clock_timestamp(), "
                "expires_at = clock_timestamp() - interval '1 minute' "
                "WHERE plan_id = %s",
                (plan_id,),
            )
        else:
            conn.execute(
                "UPDATE action_plans SET status = 'approved', approved_at = clock_timestamp() "
                "WHERE plan_id = %s",
                (plan_id,),
            )
        conn.commit()


def _quote(monkeypatch, tenant: str, image: str, *, count: int = 1) -> str:
    created = _client(monkeypatch, tenant).post(
        "/api/v1/image-sweeps",
        json={"image_id": image, "count": count, "gpu_model": GPU},
    )
    assert created.status_code == 200, created.text
    return created.json()["plan_id"]


def _stub_launch(monkeypatch, launched: list, blocker: threading.Event | None = None):
    import routes.instances as inst

    def _preflight(*_a, **_k):
        return None

    def _submit(name, vram, priority, **kwargs):
        launched.append(kwargs.get("job_id"))
        if blocker is not None and len(launched) == 1:
            blocker.wait(timeout=3)
        return {"job_id": kwargs["job_id"], "host_id": ""}

    monkeypatch.setattr(inst, "_wallet_preflight", _preflight)
    monkeypatch.setattr(inst, "submit_job", _submit)


def test_two_executes_of_one_sweep_launch_one_set_of_members(monkeypatch, tenant, image):
    import routes.instances as inst

    plan_id = _quote(monkeypatch, tenant, image, count=2)
    _approve(plan_id)
    launched: list = []
    blocker = threading.Event()
    _stub_launch(monkeypatch, launched, blocker)

    outcomes: list = []

    def go():
        try:
            outcomes.append(("ok", inst.api_execute_image_sweep_plan(plan_id, MagicMock())))
        except Exception as exc:
            outcomes.append(("err", exc))

    threads = [threading.Thread(target=go), threading.Thread(target=go)]
    for thread in threads:
        thread.start()
    # The first member waits inside the launch. A second execute that also
    # passed the approval check shows up as extra launches before we release it.
    threading.Event().wait(0.4)
    during = len(launched)
    blocker.set()
    for thread in threads:
        thread.join(timeout=10)

    assert during == 1, f"both executes launched members: {launched}"
    assert len(launched) == 2, launched
    assert len({item[0] for item in outcomes if item[0] == "ok"}) == 1 or any(
        getattr(item[1], "status_code", None) == 409 for item in outcomes if item[0] == "err"
    )


def test_an_expired_sweep_plan_is_refused(monkeypatch, tenant, image):
    import routes.instances as inst

    plan_id = _quote(monkeypatch, tenant, image)
    _approve(plan_id, expired=True)
    launched: list = []
    _stub_launch(monkeypatch, launched)

    with pytest.raises(Exception) as exc:
        inst.api_execute_image_sweep_plan(plan_id, MagicMock())
    assert exc.value.status == 409
    assert exc.value.code == "plan_expired"
    assert launched == []
    with _get_pg_pool().connection() as conn:
        status = conn.execute(
            "SELECT status FROM action_plans WHERE plan_id = %s", (plan_id,)
        ).fetchone()[0]
    assert status == "expired"


def test_two_sweeps_of_the_same_image_each_reserve_their_own_funds(monkeypatch, tenant, image):
    from billing import BillingEngine

    import routes.instances as inst

    BillingEngine().deposit(tenant, 10.0, description="seed")
    keys: list[str] = []

    def _preflight(customer_id, **kwargs):
        keys.append(kwargs["idempotency_key"])
        held = BillingEngine().create_wallet_hold(
            customer_id, 1.0, idempotency_key=kwargs["idempotency_key"], reason="sweep"
        )
        assert held["held"] is True
        return str(held["hold_id"])

    def _submit(name, vram, priority, **kwargs):
        return {"job_id": kwargs["job_id"], "host_id": ""}

    monkeypatch.setattr(inst, "_wallet_preflight", _preflight)
    monkeypatch.setattr(inst, "submit_job", _submit)

    for _ in range(2):
        plan_id = _quote(monkeypatch, tenant, image, count=1)
        _approve(plan_id)
        result = inst.api_execute_image_sweep_plan(plan_id, MagicMock())
        assert result["ok"] is True, result

    assert len(keys) == 2
    assert len(set(keys)) == 2, keys
    wallet = BillingEngine().get_wallet(tenant)
    assert float(wallet["held_cad"]) == pytest.approx(2.0)
