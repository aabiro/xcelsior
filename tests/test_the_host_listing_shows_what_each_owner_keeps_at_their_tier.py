"""The host listing shows what each host's owner keeps at their ladder tier.

``host_earns_per_hour`` and ``platform_cut_pct`` come from the cut settlement
pays: the ladder's, which is the one take rate at every tier, so a Veteran and
an Operator are both listed keeping 80%. Every owner in the response is
resolved in one query, joined through ``hosts.owner_user_id``.
"""

import os
import time
import uuid

os.environ.setdefault("XCELSIOR_ENV", "test")

import pytest
from fastapi.testclient import TestClient

from api import app
from tests._db_helpers import PRICED_GPU, make_host, postgres_is_reachable

pytestmark = pytest.mark.skipif(not postgres_is_reachable(), reason="needs PostgreSQL")

client = TestClient(app)


def _admin() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


def _account(tier: str | None) -> str:
    from db import _get_pg_pool

    user_id = f"u-cut-{uuid.uuid4().hex[:10]}"
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "INSERT INTO users (user_id, email, created_at) VALUES (%s, %s, %s)",
            (user_id, f"{user_id}@tests.invalid", time.time()),
        )
        if tier:
            from ladder import cut_bps_for

            conn.execute(
                "INSERT INTO provider_tier_history (user_id, tier, cut_bps, reason, effective_at)"
                " VALUES (%s, %s, %s, 'promoted', clock_timestamp() - interval '1 day')",
                (user_id, tier, cut_bps_for(tier)),
            )
    return user_id


@pytest.fixture
def owners(monkeypatch):
    monkeypatch.delenv("XCELSIOR_PLATFORM_CUT", raising=False)
    hosts = {}
    for tier in ("veteran", None):
        owner = _account(tier)
        host_id = f"h-cut-{tier or 'operator'}-{uuid.uuid4().hex[:8]}"
        make_host(host_id, "127.0.0.1", PRICED_GPU, 24, 24, owner_user_id=owner)
        hosts[tier or "operator"] = host_id
    return hosts


def _listed(host_ids) -> dict:
    listing = client.get("/hosts?active_only=false", headers=_admin())
    assert listing.status_code == 200, listing.text
    return {h["host_id"]: h for h in listing.json()["hosts"] if h["host_id"] in host_ids}


def test_a_veteran_host_and_an_operator_host_are_both_listed_keeping_80_percent(owners):
    listed = _listed(owners.values())

    veteran, operator = listed[owners["veteran"]], listed[owners["operator"]]
    assert veteran["platform_cut_pct"] == 20.0
    assert operator["platform_cut_pct"] == 20.0
    rate = veteran["renter_rate_per_hour"]
    assert rate and rate == operator["renter_rate_per_hour"]
    assert veteran["host_earns_per_hour"] == pytest.approx(rate * 0.80, abs=1e-6)
    assert operator["host_earns_per_hour"] == pytest.approx(rate * 0.80, abs=1e-6)


def test_one_host_read_shows_its_owners_cut_too(owners):
    one = client.get(f"/host/{owners['veteran']}", headers=_admin())

    assert one.status_code == 200, one.text
    assert one.json()["host"]["platform_cut_pct"] == 20.0


def test_resolving_every_owners_cut_is_one_tier_query_not_one_per_host(owners, monkeypatch):
    import ladder

    calls = []
    real = ladder.tiers_at

    def counted(cur, user_ids, at):
        calls.append(sorted(user_ids))
        return real(cur, user_ids, at)

    monkeypatch.setattr(ladder, "tiers_at", counted)

    _listed(owners.values())

    assert len(calls) == 1, f"one tier query for the listing, not {len(calls)}"
