"""A host is offered only while today's payout meets its private floor.

The definitive billing rules, "Hosts: floors and a fixed take rate": the
platform sets one customer rate per GPU type and tier, and each host sets only
a floor, the lowest payout per GPU-hour it accepts. Payout is the rate less the
host's own take (20% while the take ladder is off; its owner's level's while
it is on, ``tests/test_the_take_rate_and_its_ladder_are_config.py``), rounded
down, plus the book row's payout top-up. A machine
is offered, listed and matched only while that payout is at or above its
floor, and the floor applies to new rentals only. Floors are private: no
renter-facing response carries one.

``paid_fleet`` prices its GPU at 0.49/hr, so today's payout is 0.392/hr
(392,000 micros). Real PostgreSQL and the real app; no Stripe calls and no real
payments.
"""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timezone

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

import psycopg
import pytest
from fastapi.testclient import TestClient

from api import app
from db import _get_pg_pool
from control_plane.scheduler.reservation import HostNotEligible
from control_plane.scheduler.snapshot import read_fleet
from tests._paid_fleet import claim, paid_fleet, reserve, submit  # noqa: F401  (fixture)

client = TestClient(app, raise_server_exceptions=False)

PAYOUT = 392_000  # 0.49/hr less the 20% take rate
CENT = 10_000
UNDER = 390_000  # floors are whole cents; the payout here is 39.2 cents
OVER = 400_000


def _set_floor(host_id: str, floor: int | None) -> None:
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE hosts SET payout_floor_micros = %s WHERE host_id = %s", (floor, host_id)
        )


def _fleet_host(host_id: str) -> dict:
    with _get_pg_pool().connection() as conn:
        fleet = read_fleet(conn)
    return next(h for h in fleet.hosts if h["host_id"] == host_id)


def _top_up(model: str, amount: int) -> None:
    """A payout top-up on the GPU type's Standard row, then a new book with it."""
    import price_book
    from tests._db_helpers import _TEST_PIN_FROM, _TEST_PIN_UNTIL, price_test_gpu

    with _get_pg_pool().connection() as conn:
        gpu_type_id = conn.execute(
            "SELECT gpu_type_id FROM gpu_types WHERE gpu_model = %s AND active", (model,)
        ).fetchone()[0]
    price_book.add_override(
        int(gpu_type_id),
        "standard",
        "topup",
        amount,
        starts_at=datetime(*_TEST_PIN_FROM, tzinfo=timezone.utc),
        expires_at=datetime(*_TEST_PIN_UNTIL, tzinfo=timezone.utc),
        reason="test top-up",
        by="test",
    )
    price_test_gpu(model, vram_gb=24, rate_cad=0.49)


def _attempts(job_id: str) -> list[tuple]:
    with _get_pg_pool().connection() as conn:
        return conn.execute(
            "SELECT host_rate_micros, payout_topup_micros FROM job_attempts WHERE job_id = %s",
            (job_id,),
        ).fetchall()


def test_todays_payout_is_the_rate_less_the_take_rate_plus_the_top_up(paid_fleet):  # noqa: F811
    from rate_quote import todays_payout_micros

    take = 2000  # the flat take in force: every host's while the take ladder is off
    assert todays_payout_micros(paid_fleet["model"], 24, take_rate_bp=take) == PAYOUT
    _top_up(paid_fleet["model"], 3 * CENT)
    assert todays_payout_micros(paid_fleet["model"], 24, take_rate_bp=take) == PAYOUT + 3 * CENT


def test_a_host_with_no_floor_or_one_its_payout_meets_is_matched_and_one_above_is_not(
    paid_fleet,  # noqa: F811
):
    from control_plane.scheduler.filters import FilterContext, evaluate_host

    from rate_quote import payout_floor_met

    host_id = paid_fleet["host"]
    assert _fleet_host(host_id)["payout_floor_met"] is True
    _set_floor(host_id, UNDER)
    assert _fleet_host(host_id)["payout_floor_met"] is True
    _set_floor(host_id, OVER)
    host = _fleet_host(host_id)
    assert host["payout_floor_met"] is False
    assert "payout_floor_micros" not in host, "the snapshot carries the answer, not the floor"
    reasons = evaluate_host({"gpu_model": paid_fleet["model"]}, host, FilterContext())
    floor_reasons = [r for r in reasons if r.code == "host_payout_floor"]
    assert floor_reasons and str(OVER) not in repr(floor_reasons)

    # At the boundary: a payout equal to the floor meets it.
    gpu = {"gpu_model": "Any GPU", "total_vram_gb": 24}
    assert payout_floor_met(gpu, OVER, lambda model, vram: OVER) is True
    assert payout_floor_met(gpu, OVER + CENT, lambda model, vram: OVER) is False
    assert payout_floor_met(gpu, OVER, lambda model, vram: None) is False, "unpriced: not offered"


def test_placement_refuses_a_host_whose_floor_rose_above_the_rentals_payout(
    paid_fleet,  # noqa: F811
):
    job = submit(paid_fleet)
    claimed = claim(paid_fleet)
    # Raised after the job was scored: placement reads it under the host lock.
    _set_floor(paid_fleet["host"], OVER)
    with pytest.raises(HostNotEligible) as refused:
        reserve(paid_fleet, claimed)
    assert refused.value.details.get("filter_reason") == "host_payout_floor"
    assert str(OVER) not in str(refused.value)
    assert _attempts(job["job_id"]) == [], "a refused placement writes no rental"

    _set_floor(paid_fleet["host"], UNDER)
    reserve(paid_fleet, claimed)  # the scheduler tries again on the same claim
    assert _attempts(job["job_id"]) == [(PAYOUT, 0)]
    # The floor applies to new rentals only: the placed one keeps its payout.
    _set_floor(paid_fleet["host"], 1000 * CENT)
    assert _attempts(job["job_id"]) == [(PAYOUT, 0)]


def test_a_payout_top_up_lists_a_host_whose_floor_the_rate_alone_misses(
    paid_fleet,  # noqa: F811
):
    _set_floor(paid_fleet["host"], 410_000)  # 1.8 cents over the payout
    assert _fleet_host(paid_fleet["host"])["payout_floor_met"] is False
    _top_up(paid_fleet["model"], 2 * CENT)
    assert _fleet_host(paid_fleet["host"])["payout_floor_met"] is True

    job = submit(paid_fleet)
    reserve(paid_fleet, claim(paid_fleet))
    assert _attempts(job["job_id"]) == [(PAYOUT, 2 * CENT)]


def test_renter_listings_leave_out_a_host_under_its_floor_and_never_show_a_floor(
    paid_fleet,  # noqa: F811
):
    from marketplace import get_marketplace_engine

    host_id = paid_fleet["host"]
    model = paid_fleet["model"]
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE hosts SET country = 'CA', province = 'ON', region = 'ca-on' WHERE host_id = %s",
            (host_id,),
        )
    engine = get_marketplace_engine()
    engine.upsert_offer(f"provider-{host_id}", host_id, model, 24, gpu_count_total=2)
    try:

        def views() -> dict:
            available = client.get("/api/v2/gpu/available").json()
            launch = client.get("/api/pricing/launch-rate", params={"gpu_model": model}).json()
            offers = engine.search_offers(gpu_model=model)
            return {
                "free": sum(
                    g["count_available"]
                    for g in available["gpus"]
                    if g["gpu_model"] == model and host_id in g["host_ids"]
                ),
                "whole": [m["host_id"] for m in launch["whole_machines"]],
                "offers": [o["host_id"] for o in offers],
                "text": str(available) + str(launch) + str(offers),
            }

        listed = views()
        assert listed["free"] == 2 and host_id in listed["whole"] and host_id in listed["offers"]

        floor = 460_000
        _set_floor(host_id, floor)
        hidden = views()
        assert hidden["free"] == 0
        assert host_id not in hidden["whole"]
        assert host_id not in hidden["offers"]
        assert str(floor) not in hidden["text"] and "payout_floor" not in hidden["text"]
    finally:
        with _get_pg_pool().connection() as conn:
            conn.execute("DELETE FROM gpu_offers WHERE host_id = %s", (host_id,))


def _register(label: str) -> dict:
    email = f"floor-{label}-{uuid.uuid4().hex[:10]}@xcelsior.ca"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPass123!", "name": f"Floor {label}"},
    )
    assert reg.status_code == 200, reg.text[:300]
    login = client.post("/api/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text[:300]
    return {
        "user_id": reg.json()["user"]["user_id"],
        "headers": {"Authorization": f"Bearer {login.json()['access_token']}"},
    }


def test_only_the_hosts_owner_reads_or_sets_its_floor_in_whole_cents(paid_fleet):  # noqa: F811
    owner, other = _register("owner"), _register("other")
    host_id = paid_fleet["host"]
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE hosts SET owner_user_id = %s WHERE host_id = %s", (owner["user_id"], host_id)
        )
    path = f"/api/hosts/{host_id}/payout-floor"

    view = client.get(path, headers=owner["headers"])
    assert view.status_code == 200, view.text[:300]
    assert view.json()["payout_floor_micros"] is None
    assert view.json()["payout_micros_per_gpu_hour"] == PAYOUT
    assert view.json()["offered"] is True
    # One spelling for the field the admin config view sends too: UTC, to the second, Z.
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", view.json()["next_publish_at"])

    assert client.get(path, headers=other["headers"]).status_code == 403
    refused = client.put(path, json={"payout_floor_micros": 400_000}, headers=other["headers"])
    assert refused.status_code == 403

    for bad in (400_001, 0, -10_000):
        r = client.put(path, json={"payout_floor_micros": bad}, headers=owner["headers"])
        assert r.status_code == 422, (bad, r.text[:200])

    raised = client.put(path, json={"payout_floor_micros": 400_000}, headers=owner["headers"])
    assert raised.status_code == 200, raised.text[:300]
    assert raised.json()["payout_floor_micros"] == 400_000
    assert raised.json()["offered"] is False

    cleared = client.put(path, json={"payout_floor_micros": None}, headers=owner["headers"])
    assert cleared.status_code == 200
    assert cleared.json()["payout_floor_micros"] is None and cleared.json()["offered"] is True


def test_a_host_is_shown_the_next_publish_not_one_a_waiting_config_will_set(
    paid_fleet,  # noqa: F811
):
    """A saved publish time is not the next one while its config waits out a take notice."""
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    from tests._db_helpers import config_back_to, new_test_config, newest_test_config
    from tests._db_helpers import publish_test_book

    owner = _register("next-publish")
    host_id = paid_fleet["host"]
    with _get_pg_pool().connection() as conn:
        conn.execute(
            "UPDATE hosts SET owner_user_id = %s WHERE host_id = %s", (owner["user_id"], host_id)
        )
    path = f"/api/hosts/{host_id}/payout-floor"
    publish_test_book()  # nothing left waiting by another test
    before = newest_test_config()
    shown = client.get(path, headers=owner["headers"]).json()["next_publish_at"]
    other_time = (
        datetime.now(timezone.utc).astimezone(ZoneInfo(before["publish_time_zone"]))
        + timedelta(minutes=30)
    ).strftime("%H:%M")
    try:
        new_test_config(
            {
                "publish_local_time": other_time,
                "take_ladder_on": False,
                "take_rate_bp": 1_000 if before["take_rate_bp"] != 1_000 else 1_100,
            },
            reason="a publish time that waits with its take",
        )
        assert client.get(path, headers=owner["headers"]).json()["next_publish_at"] == shown
    finally:
        config_back_to(before, reason="the next publish a host is shown")


def test_the_database_keeps_a_floor_in_positive_whole_cents(paid_fleet):  # noqa: F811
    for bad in (12_345, 0, -10_000):
        with pytest.raises(psycopg.errors.CheckViolation):
            _set_floor(paid_fleet["host"], bad)
