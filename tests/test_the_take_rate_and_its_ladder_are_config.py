"""The take rate and its ladder are settings in the pricing config, decided once per run.

Owner decision 8 (final): every part of the take is a setting in
``pricing_configs`` (migration 221) that changes without code: a flat take
(``take_rate_bp``), a switch (``take_ladder_on``, off as it ships) and one take
per ladder level (``take_ladder_json``). ``take_rate.take_for`` is the one
function that says what a host is taken: the flat take while the switch is
off, otherwise its owner's ladder level's, operator when none is recorded.
Placement calls it once and freezes the take, the switch and the level onto
the run.

A config is changed through the admin write path (``price_book.create_config``,
``POST /api/admin/price-book/configs``): a new append-only row with a reason
and an author, previewed first, saved only with ``confirm``. It takes effect at
the next publish for every reader, because every reader reads the config the
live book was published with (``price_book.in_force``). Copy that cannot read
the database quotes the take through ``core/take_in_force.json``, which is the
config in force or the startup check says it is not.

Real PostgreSQL, the real app, real placements through ``reserve_and_bind``;
no Stripe calls and no real payments. Configs are append-only, so every test
that changes one saves the settings it found back afterwards and publishes
again (``tests._db_helpers.config_in_force``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
import uuid
from pathlib import Path

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

import ladder
import price_book
import release_facts
import take_rate
from api import app
from control_plane.db import run_transaction
from control_plane.scheduler.reservation import reserve_and_bind
from control_plane.scheduler.snapshot import read_fleet
from db import _get_pg_pool
from take_terms import LEVELS, InForceCopy, TakeTerms, TakeTermsError, load_in_force_copy
from tests._db_helpers import (
    config_back_to,
    config_in_force,
    db_now,
    insert_host_row,
    new_test_config,
    newest_test_config,
    publish_test_book,
)
from tests._paid_fleet import claim, paid_fleet, submit  # noqa: F401  (fixture)

pytestmark = pytest.mark.needs_db

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "api/migrations/versions/221_the_take_rate_and_its_ladder_are_config.py"

FLAT = 2000
#: The ladder the owner's decision names as an example: each level taken less.
LADDER = {"operator": 2000, "veteran": 1800, "elite": 1500, "zenith": 1200}
RATE = 490_000  # paid_fleet prices its GPU at 0.49/hr
CENT = 10_000

client = TestClient(app, raise_server_exceptions=False)


def _admin() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sql(query: str, params=()) -> list[tuple]:
    with _get_pg_pool().connection() as conn:
        with conn.cursor(row_factory=tuple_row) as cur:
            cur.execute(query, params)
            return cur.fetchall() if cur.description else []


def _ladder_on(ladder_bp: dict | None = None) -> dict:
    return {"take_ladder_on": True, "take_ladder_bp": dict(ladder_bp or LADDER)}


def _flat(bp: int) -> dict:
    return {"take_rate_bp": bp, "take_ladder_bp": dict.fromkeys(LEVELS, bp)}


def _account(level: str | None, *, days_ago: float = 1) -> str:
    """A host account; at ``level`` from ``days_ago`` days ago, or with no level recorded."""
    user_id = f"u-take-{uuid.uuid4().hex[:10]}"
    _sql(
        "INSERT INTO users (user_id, email, created_at) VALUES (%s, %s, %s)",
        (user_id, f"{user_id}@tests.invalid", time.time()),
    )
    if level:
        _promote(user_id, level, days_ago=days_ago)
    return user_id


def _promote(user_id: str, level: str, *, days_ago: float = 0) -> None:
    _sql(
        "INSERT INTO provider_tier_history (user_id, tier, reason, effective_at)"
        " VALUES (%s, %s, 'promoted', clock_timestamp() - make_interval(secs => %s))",
        (user_id, level, days_ago * 86_400),
    )


def _admit_host(model: str, owner_user_id: str) -> str:
    """An admitted two-GPU host of ``model``, as ``paid_fleet`` admits one, owned by an account."""
    host_id = f"take-host-{uuid.uuid4().hex[:10]}"
    payload = {
        "host_id": host_id,
        "gpu_model": model,
        "gpu_count": 2,
        "admitted": True,
        "capabilities": {"gpu_uuid_binding": True, "dedicated_host": True},
        "last_seen": time.time(),
    }
    with _get_pg_pool().connection() as conn:
        insert_host_row(
            conn,
            host_id,
            owner_user_id=owner_user_id,
            status="active",
            registered_at=time.time(),
            payload=Jsonb(payload),
            capabilities=Jsonb(
                {**payload["capabilities"], "egress_isolation": True, "disk_restore": True}
            ),
            last_observed_at=db_now(),
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
        )
        for i in range(2):
            conn.execute(
                "INSERT INTO host_gpu_devices(host_id,gpu_uuid,device_index,model,total_vram_mb,"
                "allocatable_vram_mb,health) VALUES(%s,%s,%s,%s,24576,24576,'healthy')",
                (host_id, f"GPU-{host_id}-{i}", i, model),
            )
    return host_id


@pytest.fixture
def hosts(paid_fleet):  # noqa: F811
    """One host of the fleet's GPU per ladder level, each owned by an account at that level.

    ``none`` is a host whose owner has no level recorded yet.
    """
    owners = {level: _account(level) for level in LEVELS}
    owners["none"] = _account(None)
    made = {
        level: {"host": _admit_host(paid_fleet["model"], owner), "owner": owner}
        for level, owner in owners.items()
    }
    yield made
    with _get_pg_pool().connection() as conn:
        for jid in paid_fleet["jobs"]:
            conn.execute("DELETE FROM billing_cycles WHERE job_id=%s", (jid,))
            conn.execute("DELETE FROM usage_meters WHERE job_id=%s", (jid,))
            conn.execute("DELETE FROM agent_commands WHERE job_id=%s", (jid,))
            conn.execute("DELETE FROM outbox_events WHERE aggregate_id=%s", (jid,))
            conn.execute("DELETE FROM jobs WHERE job_id=%s", (jid,))
        for entry in made.values():
            conn.execute("DELETE FROM hosts WHERE host_id=%s", (entry["host"],))


def _place_on(fleet: dict, host_id: str) -> str:
    """Submit a run and place it on ``host_id`` the way the scheduler does; its attempt id."""
    submit(fleet)
    claimed = claim(fleet)
    assert claimed is not None, "the run was not claimed"
    reservation = run_transaction(
        lambda conn: reserve_and_bind(
            conn,
            job_id=claimed.job_id,
            claim_token=claimed.claim_token,
            host_id=host_id,
            replica_id="take-test",
            num_gpus=1,
        )
    )
    return reservation.attempt_id


def _frozen(attempt_id: str) -> tuple:
    """``(take_rate_bp, take_ladder_on, take_level, host_rate_micros)`` of one run."""
    [row] = _sql(
        "SELECT take_rate_bp, take_ladder_on, take_level, host_rate_micros"
        " FROM job_attempts WHERE attempt_id = %s",
        (attempt_id,),
    )
    return row


def _host_rate(take_bp: int) -> int:
    return RATE * (10_000 - take_bp) // 10_000


# ── The terms, without a database ─────────────────────────────────────


def test_the_levels_are_the_ladders_in_every_place():
    assert LEVELS == ladder.TIER_KEYS == tuple(_load(MIGRATION, "migration_221").LEVELS)


@pytest.mark.parametrize(
    "flat, ladder_bp, why",
    [
        (0, LADDER, "the flat take"),
        (10_000, LADDER, "the flat take"),
        (FLAT, {**LADDER, "veteran": 2100}, "above the level below"),
        (FLAT, {"operator": 2000, "veteran": 1800, "elite": 1500}, "exactly"),
        (FLAT, {**LADDER, "legend": 1000}, "exactly"),
        (FLAT, {**LADDER, "zenith": 0}, "zenith take"),
        (FLAT, {**LADDER, "operator": 10_000}, "operator take"),
        (FLAT, {**LADDER, "elite": 1500.0}, "elite take"),
        (FLAT, {**LADDER, "elite": True}, "elite take"),
    ],
)
def test_the_terms_refuse_a_take_out_of_range_a_missing_level_or_a_ladder_that_rises(
    flat, ladder_bp, why
):
    with pytest.raises(TakeTermsError, match=why):
        TakeTerms(flat, True, ladder_bp)


def test_with_the_switch_off_every_level_is_taken_the_flat_take_and_on_its_own():
    off, on = TakeTerms(FLAT, False, LADDER), TakeTerms(FLAT, True, LADDER)
    assert off.by_level() == dict.fromkeys(LEVELS, FLAT) and off.single_bp == FLAT
    assert on.by_level() == LADDER and on.single_bp is None
    assert on.bp_for(None) == LADDER["operator"], "no level recorded is an operator"
    seeded = TakeTerms(FLAT, True, dict.fromkeys(LEVELS, FLAT))
    assert (
        seeded.single_bp == FLAT
    ), "switched on with the seeded values, one take is still every host's"


# ── (a) and (d): a config changes the next publish only; an unknown one is refused ──


def test_a_new_config_changes_nothing_until_the_next_publish_and_then_every_reader():
    import stored_disks
    from control_plane import rate_lock

    def readers() -> tuple:
        with _get_pg_pool().connection() as conn:
            return (
                price_book.settings_in_force(conn).config_version,
                take_rate.terms_in_force(conn).flat_bp,
                rate_lock._stopped_lock_s(conn),
                stored_disks.storage_rate_today(conn)[0],
            )

    before = newest_test_config()
    in_force = readers()
    changes = {
        **_flat(1700),
        "stopped_lock_s": before["stopped_lock_s"] + 3600,
        "disk_storage_rate_micros": before["disk_storage_rate_micros"] + CENT,
    }
    try:
        version = new_test_config(changes, reason="the next publish puts it in force")
        assert version > in_force[0]
        assert readers() == in_force, "saved, not yet in force: every reader keeps the old one"
        with _get_pg_pool().connection() as conn:
            assert price_book.settings_for_next_publish(conn).config_version == version
            view = price_book.config_view(conn)
        assert view["in_force"]["config_version"] == in_force[0]
        assert view["waiting"]["config_version"] == version

        publish_test_book()
        assert readers() == (
            version,
            1700,
            changes["stopped_lock_s"],
            changes["disk_storage_rate_micros"],
        )
    finally:
        config_back_to(before, reason="the next publish puts it in force")
    assert readers()[1:] == in_force[1:]


def test_an_unknown_config_version_is_refused_everywhere_it_is_named():
    unknown = 10**12
    with _get_pg_pool().connection() as conn:
        with pytest.raises(price_book.PriceBookError, match=f"{unknown} does not exist"):
            price_book.settings_of_version(conn, unknown)
    with pytest.raises(price_book.PriceBookError, match=f"{unknown} does not exist"):
        price_book.create_config(_flat(1700), based_on=unknown, reason="test", created_by="test")
    refused = client.post(
        "/api/admin/price-book/configs",
        json={"changes": _flat(1700), "based_on": unknown, "reason": "test", "confirm": True},
        headers=_admin(),
    )
    assert refused.status_code == 422, refused.text
    assert f"{unknown} does not exist" in refused.text
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        _sql(
            "INSERT INTO price_books (config_version, slot_at, published_by)"
            " VALUES (%s, '2999-01-01T00:00:00Z', 'test')",
            (unknown,),
        )


# ── The write path ────────────────────────────────────────────────────


def _configs() -> int:
    return _sql("SELECT count(*) FROM pricing_configs")[0][0]


def test_the_write_path_previews_saves_only_when_confirmed_and_refuses_a_stale_preview():
    before = newest_test_config()
    count = _configs()
    body = {"changes": _ladder_on(), "reason": "turn the take ladder on"}

    preview = client.post("/api/admin/price-book/configs", json=body, headers=_admin())
    assert preview.status_code == 200, preview.text
    shown = preview.json()
    assert shown["saved"] is False and _configs() == count, "a preview saves nothing"
    p = shown["preview"]
    assert set(p["settings"]) == {"take_ladder_on", "take_ladder_bp"}
    assert p["take"]["in_force"]["by_level"] == dict.fromkeys(LEVELS, FLAT)
    assert p["take"]["new"]["by_level"] == LADDER
    assert p["take"]["new"]["single_bp"] is None
    assert p["take"]["copy"]["quotes_new"] is False, "the copy quotes one take until written again"
    assert p["price_rows"] == [], "the take moves no customer rate"
    assert p["takes_effect_at"]

    unconfirmed = client.post(
        "/api/admin/price-book/configs", json={**body, "confirm": True}, headers=_admin()
    )
    assert unconfirmed.status_code == 422, "saving names the version it was previewed against"
    unexplained = client.post(
        "/api/admin/price-book/configs",
        json={**body, "reason": " ", "confirm": True, "based_on": p["based_on"]},
        headers=_admin(),
    )
    assert unexplained.status_code == 422 and _configs() == count

    try:
        saved = client.post(
            "/api/admin/price-book/configs",
            json={**body, "confirm": True, "based_on": p["based_on"]},
            headers=_admin(),
        )
        assert saved.status_code == 200, saved.text
        version = saved.json()["config_version"]
        assert saved.json()["saved"] is True and _configs() == count + 1
        [(reason, created_by, on, ladder_json)] = _sql(
            "SELECT reason, created_by, take_ladder_on, take_ladder_json FROM pricing_configs"
            " WHERE config_version = %s",
            (version,),
        )
        assert (reason, on, ladder_json) == ("turn the take ladder on", True, LADDER)
        assert created_by
        [(payload,)] = _sql(
            "SELECT payload FROM outbox_events WHERE event_type = %s AND aggregate_id = %s",
            (price_book.CONFIG_EVENT, str(version)),
        )
        payload = payload if isinstance(payload, dict) else json.loads(payload)
        assert payload["config_version"] == version and payload["based_on"] == p["based_on"]
        assert payload["changed"] == ["take_ladder_bp", "take_ladder_on"]

        stale = client.post(
            "/api/admin/price-book/configs",
            json={**body, "confirm": True, "based_on": p["based_on"]},
            headers=_admin(),
        )
        assert stale.status_code == 409, "a config added since: preview again"
        assert _configs() == count + 1
        with pytest.raises(price_book.PriceBookError, match="the same as config"):
            price_book.create_config(
                _ladder_on(), based_on=version, reason="again", created_by="test"
            )
        with _get_pg_pool().connection() as conn:
            assert price_book.settings_in_force(conn).take_ladder_on is False, "until the publish"
    finally:
        config_back_to(before, reason="the write path test")


@pytest.mark.parametrize(
    "changes, why",
    [
        ({"take_ladder_bp": {**LADDER, "veteran": 2100}}, "above the level below"),
        ({"take_rate_bp": 10_000}, "the flat take"),
        ({"take_rate_bp": 0}, "the flat take"),
        ({"take_ladder_bp": {"operator": 2000}}, "exactly"),
        ({"take_ladder_on": "yes"}, "true or false"),
        ({"take_cut": 1500}, "no setting take_cut"),
        # Refused as a 422 by the write path, never a 500 from the database.
        ({"stale_after_s": 2**31}, "out of range"),
        ({"disk_storage_rate_micros": 2**63}, "out of range"),
        ({"publish_time_zone": "America"}, "not a time zone"),
    ],
)
def test_the_write_path_refuses_a_take_the_rules_refuse(changes, why):
    count = _configs()
    preview = client.post(
        "/api/admin/price-book/configs", json={"changes": changes}, headers=_admin()
    )
    assert preview.status_code == 422 and why in preview.text, preview.text
    with _get_pg_pool().connection() as conn:
        newest = price_book.settings_for_next_publish(conn).config_version
    with pytest.raises(price_book.PriceBookError, match=why):
        price_book.create_config(changes, based_on=newest, reason="test", created_by="test")
    assert _configs() == count


# ── (g): the database refuses an increasing ladder or a take out of range ──


def _raw_config(**columns) -> None:
    """A config row written past the write path: the newest one with ``columns`` replaced."""
    names = [
        row[0]
        for row in _sql(
            "SELECT column_name FROM information_schema.columns"
            " WHERE table_name = 'pricing_configs' AND is_identity = 'NO'"
            " AND column_name NOT IN ('created_at', 'reason', 'created_by')"
            " ORDER BY ordinal_position"
        )
        if row[0] not in columns
    ]
    listed = ", ".join(names)
    given = ", ".join(columns)
    _sql(
        f"INSERT INTO pricing_configs ({listed}, {given}, reason, created_by)"
        f" SELECT {listed}, {', '.join(['%s'] * len(columns))}, 'raw test row', 'test'"
        " FROM pricing_configs ORDER BY config_version DESC LIMIT 1",
        tuple(Jsonb(v) if isinstance(v, dict) else v for v in columns.values()),
    )


@pytest.mark.parametrize(
    "columns, constraint",
    [
        ({"take_rate_bp": 0}, "ck_pricing_configs_take_rate"),
        ({"take_rate_bp": 10_000}, "ck_pricing_configs_take_rate"),
        ({"take_ladder_json": {**LADDER, "veteran": 2100}}, "ck_pricing_configs_take_ladder"),
        (
            {"take_ladder_json": {"operator": 2000, "veteran": 1800}},
            "ck_pricing_configs_take_ladder",
        ),
        ({"take_ladder_json": {**LADDER, "legend": 900}}, "ck_pricing_configs_take_ladder"),
        ({"take_ladder_json": {**LADDER, "zenith": 10_000}}, "ck_pricing_configs_take_ladder"),
        ({"take_ladder_json": {**LADDER, "elite": 1500.5}}, "ck_pricing_configs_take_ladder"),
        ({"take_ladder_json": {**LADDER, "elite": "1500"}}, "ck_pricing_configs_take_ladder"),
    ],
)
def test_the_database_refuses_a_take_out_of_range_or_a_ladder_that_rises(columns, constraint):
    with pytest.raises(psycopg.errors.CheckViolation, match=constraint):
        _raw_config(**columns)


def test_a_config_names_its_take_and_a_saved_one_never_changes():
    with pytest.raises(psycopg.errors.NotNullViolation):
        _raw_config(take_rate_bp=None)
    [(version,)] = _sql("SELECT max(config_version) FROM pricing_configs")
    with pytest.raises(psycopg.Error, match="never changed"):
        _sql("UPDATE pricing_configs SET take_rate_bp = 1500 WHERE config_version = %s", (version,))


# ── (e), (f), (j): what a new run freezes ─────────────────────────────


def test_with_the_switch_off_every_level_pays_the_flat_take_and_no_tier_is_read(
    paid_fleet, hosts, monkeypatch  # noqa: F811
):
    read = []
    real = ladder.tiers_at

    def counted(cur, user_ids, at):
        read.append(sorted(user_ids))
        return real(cur, user_ids, at)

    monkeypatch.setattr(ladder, "tiers_at", counted)
    with config_in_force({"take_ladder_bp": LADDER}, reason="levels edited, switch off"):
        for level, entry in hosts.items():
            attempt = _place_on(paid_fleet, entry["host"])
            assert _frozen(attempt) == (FLAT, False, None, _host_rate(FLAT)), level
    assert read == [], "with the switch off the take is the flat one: no tier is read"


def test_with_the_switch_on_each_levels_new_run_freezes_its_own_take_level_and_switch(
    paid_fleet, hosts  # noqa: F811
):
    with config_in_force(_ladder_on(), reason="the example ladder"):
        for level, entry in hosts.items():
            attempt = _place_on(paid_fleet, entry["host"])
            named = "operator" if level == "none" else level
            take = LADDER[named]
            assert _frozen(attempt) == (take, True, named, _host_rate(take)), level


def test_switching_the_ladder_on_with_the_seeded_values_changes_no_payout(
    paid_fleet, hosts  # noqa: F811
):
    with _get_pg_pool().connection() as conn:
        preview = price_book.preview_config(conn, {"take_ladder_on": True})
    assert preview["price_rows"] == []
    assert preview["take"]["new"]["by_level"] == preview["take"]["in_force"]["by_level"]
    assert preview["take"]["copy"]["quotes_new"] is False, "the copy records the switch too"
    with config_in_force({"take_ladder_on": True}, reason="switched on, seeded values"):
        for level in LEVELS:
            attempt = _place_on(paid_fleet, hosts[level]["host"])
            assert _frozen(attempt) == (FLAT, True, level, _host_rate(FLAT)), level
            assert _payout_view(hosts[level]["host"]) == _host_rate(FLAT), level


# ── (b) and (h): a placed run keeps the take it was frozen with ───────


def test_a_run_keeps_its_frozen_take_through_a_new_config_and_a_promotion(
    paid_fleet, hosts  # noqa: F811
):
    operator = hosts["operator"]
    with config_in_force(_ladder_on(), reason="a run keeps its frozen take"):
        attempt = _place_on(paid_fleet, operator["host"])
        frozen = (LADDER["operator"], True, "operator", _host_rate(LADDER["operator"]))
        assert _frozen(attempt) == frozen

        _promote(operator["owner"], "zenith")  # promoted while the run is live
        assert take_rate.take_lookup()(operator["owner"]) == (LADDER["zenith"], True, "zenith")
        assert _frozen(attempt) == frozen, "a promotion changes no run already placed"
        later = _place_on(paid_fleet, operator["host"])
        assert _frozen(later)[:3] == (LADDER["zenith"], True, "zenith"), "a new run is"

    # The config after it is in force now (flat, switch off): the run still holds its take.
    assert _frozen(attempt) == frozen
    for column, value in (
        ("take_rate_bp", 1500),
        ("take_ladder_on", False),
        ("take_level", "elite"),
    ):
        with pytest.raises(psycopg.errors.CheckViolation, match="written once"):
            _sql(f"UPDATE job_attempts SET {column} = %s WHERE attempt_id = %s", (value, attempt))


# ── a start inside the rate lock: the renter's rate locked, the take decided now ──


def test_a_start_inside_the_rate_lock_keeps_the_renters_rates_and_takes_the_owners_take_now(
    paid_fleet,  # noqa: F811
):
    """Owner decision 9: the lock is the renter's; each start is a run placed now.

    A start within seven days of the stop keeps every rate the customer pays.
    The run is still placed on a machine now, so it is taken the take of the
    account that owns the machine now, and its host rate is the locked list
    rate less that take: a machine that changed hands pays its new owner's
    take, not the old owner's.
    """
    from control_plane.attempts import report_attempt_status
    from rate_quote import refresh_pending_funding
    from tests._paid_fleet import reserve, start

    host = paid_fleet["host"]
    operator, zenith = _account("operator"), _account("zenith")
    _sql("UPDATE hosts SET owner_user_id = %s WHERE host_id = %s", (operator, host))
    with config_in_force(_ladder_on(), reason="a restart is taken its owner's take"):
        job = submit(paid_fleet)
        _, first = start(paid_fleet, reserve(paid_fleet, claim(paid_fleet)))
        taken = LADDER["operator"]
        assert _frozen(first["attempt_id"]) == (taken, True, "operator", _host_rate(taken))
        run_transaction(lambda conn: report_attempt_status(conn, status="stopped", **first))

        _sql("UPDATE hosts SET owner_user_id = %s WHERE host_id = %s", (zenith, host))
        started = client.post(f"/instances/{job['job_id']}/start")
        assert started.status_code == 200, started.text[:300]
        refresh_pending_funding(scope_gpu_models=[paid_fleet["model"]])
        _, second = start(paid_fleet, reserve(paid_fleet, claim(paid_fleet)))
        taken = LADDER["zenith"]
        assert _frozen(second["attempt_id"]) == (taken, True, "zenith", _host_rate(taken))

    renter = _sql(
        "SELECT customer_rate_micros, list_rate_micros, max_rate_micros, payout_topup_micros,"
        " price_book_version, billed_gpu_count FROM job_attempts WHERE job_id = %s"
        " ORDER BY attempt_number",
        (job["job_id"],),
    )
    assert len(renter) == 2 and renter[0] == renter[1], "the renter's rates are locked"


# ── a take change waits out its notice; a price rollback keeps the take ──


def _free_past_slot():
    """A publish slot in the past that no book holds: a publish there runs as of now."""
    from datetime import date, datetime, time as day_time, timedelta, timezone

    with _get_pg_pool().connection() as conn:
        settings = price_book.settings_for_next_publish(conn)
    for _attempt in range(20):
        day = date(1950, 1, 1) + timedelta(days=uuid.uuid4().int % 20_000)
        slot = price_book.slot_on_or_before(
            datetime.combine(day, day_time(23, 0), timezone.utc), settings
        )
        if not _sql("SELECT 1 FROM price_books WHERE slot_at = %s", (slot,)):
            return slot
    raise AssertionError("no free past slot")


def test_a_take_change_waits_thirty_days_of_notice_before_a_publish_puts_it_in_force():
    """The rules, "Changing it": hosts get 30 days' notice of a take change."""
    from datetime import datetime, timedelta, timezone

    before = newest_test_config()
    publish_test_book()  # the newest config in force, so only the change below waits
    with _get_pg_pool().connection() as conn:
        current = price_book.settings_in_force(conn)
        preview = price_book.preview_config(conn, _flat(1500))
    assert preview["take"]["notice_ends_at"] is not None
    soonest = datetime.now(timezone.utc) + price_book.TAKE_NOTICE
    assert datetime.fromisoformat(preview["takes_effect_at"]) >= soonest - timedelta(minutes=5)
    try:
        version = new_test_config(_flat(1500), reason="a take change owes notice")
        [(saved_at,)] = _sql(
            "SELECT created_at FROM pricing_configs WHERE config_version = %s", (version,)
        )
        ends = saved_at + price_book.TAKE_NOTICE
        early = ends - timedelta(seconds=1)
        with _get_pg_pool().connection() as conn:
            assert (
                price_book.settings_to_publish(conn, early).config_version == current.config_version
            )
            assert price_book.settings_to_publish(conn, ends).config_version == version
            view = price_book.config_view(conn)
        assert view["waiting"]["take_notice_ends_at"] == price_book.utc_instant(ends)
        assert view["next_publish_config_version"] == current.config_version

        # Saved over the waiting take to fix something else, a config keeps its notice.
        fixed = new_test_config(
            {"disk_storage_rate_micros": current.disk_storage_rate_micros + 1},
            reason="a disk rate fixed while a take change waits",
        )
        with _get_pg_pool().connection() as conn:
            assert (
                price_book.settings_to_publish(conn, early).config_version == current.config_version
            )
            assert price_book.settings_to_publish(conn, ends).config_version == fixed
            kept = price_book.preview_config(conn, {"stale_after_s": 3600})["take"]
            assert kept["notice_ends_at"] == price_book.utc_instant(
                ends
            ), "a config over the waiting take keeps its notice end"

        # A publish now keeps the take in force.
        published = price_book.publish_slot(_free_past_slot(), published_by="test")
        assert published["published"] and published["config_version"] == current.config_version
        assert take_rate.terms_in_force() == price_book._terms(current)

        # A config that puts the take back owes no notice: the next publish uses it.
        back = new_test_config(_flat(current.take_rate_bp), reason="the take change withdrawn")
        with _get_pg_pool().connection() as conn:
            now = datetime.now(timezone.utc)
            assert price_book.settings_to_publish(conn, now).config_version == back
    finally:
        config_back_to(before, reason="the notice test")


def test_a_price_rollback_keeps_the_take_in_force():
    """A republish copies an older book's rates and keeps the config in force."""
    old = publish_test_book()
    with config_in_force(_flat(1500), reason="a rollback keeps the take") as version:
        copy = price_book.republish(old, published_by="test", reason="prices only")
        assert copy["config_version"] == version
        [(kept,)] = _sql(
            "SELECT config_version FROM price_books WHERE book_version = %s",
            (copy["book_version"],),
        )
        assert kept == version
        assert take_rate.terms_in_force().flat_bp == 1500, "the take is not rolled back"


# ── (i): floor gating and the host listing use the host's own take ────


def _payout_view(host_id: str) -> int:
    response = client.get(f"/api/hosts/{host_id}/payout-floor", headers=_admin())
    assert response.status_code == 200, response.text
    return response.json()["payout_micros_per_gpu_hour"]


def test_floor_gating_and_the_host_listing_use_the_hosts_own_take(paid_fleet, hosts):  # noqa: F811
    from rate_quote import hosts_under_their_floor

    operator, zenith = hosts["operator"]["host"], hosts["zenith"]["host"]
    floor = 420_000  # above 0.49 less 20% (392,000), below 0.49 less 12% (431,200)
    _sql(
        "UPDATE hosts SET payout_floor_micros = %s WHERE host_id = ANY(%s)",
        (floor, [operator, zenith]),
    )

    def fleet() -> dict:
        with _get_pg_pool().connection() as conn:
            return {h["host_id"]: h for h in read_fleet(conn).hosts}

    def listed() -> dict:
        response = client.get("/hosts?active_only=false", headers=_admin())
        assert response.status_code == 200, response.text
        return {h["host_id"]: h for h in response.json()["hosts"]}

    # Switch off: both pay the flat take, so neither meets the floor.
    assert {fleet()[h]["payout_floor_met"] for h in (operator, zenith)} == {False}
    assert {operator, zenith} <= hosts_under_their_floor()
    assert _payout_view(zenith) == _host_rate(FLAT)

    with config_in_force(_ladder_on(), reason="floors at each host's own take"):
        snapshot = fleet()
        assert snapshot[operator]["payout_floor_met"] is False
        assert snapshot[zenith]["payout_floor_met"] is True
        hidden = hosts_under_their_floor()
        assert operator in hidden and zenith not in hidden
        assert _payout_view(operator) == _host_rate(LADDER["operator"])
        assert _payout_view(zenith) == _host_rate(LADDER["zenith"])

        shown = listed()
        for level in ("operator", "veteran", "elite", "zenith", "none"):
            host = shown[hosts[level]["host"]]
            take = LADDER["operator" if level == "none" else level]
            assert host["platform_cut_pct"] == take / 100, level
            assert host["host_earns_per_hour"] == pytest.approx(
                _host_rate(take) / 1_000_000, abs=1e-6
            ), level
            assert host["renter_rate_per_hour"] == pytest.approx(RATE / 1_000_000), level


# ── (c): copy says the take in force ──────────────────────────────────


def _snapshot_script():
    return _load(ROOT / "api/scripts/snapshot_take_in_force.py", "snapshot_take_in_force")


def _generator():
    return _load(ROOT / "api/scripts/generate_release_facts.py", "generate_release_facts")


def test_every_written_copy_quotes_the_take_in_the_checked_in_copy():
    """The frontend, docs and wizard are generated from ``core/take_in_force.json``.

    The checked-in copy is written from production's database
    (``api/scripts/snapshot_take_in_force.py``), so CI holds every generated
    file to it and never to the test database's take: after a take change in
    production the copy and the test database differ, and the release must
    still build. Whether the copy is production's take in force is checked
    against production (``snapshot_take_in_force.py --check``, and the
    startup warning ``take_copy_stale``).
    """
    copy = load_in_force_copy()
    facts = json.loads((ROOT / "api/frontend/src/lib/release-facts.json").read_text())
    assert facts["takeRatePctByLevel"] == {k: v / 100 for k, v in copy.terms.by_level().items()}
    assert facts["hostKeepPctByLevel"] == {
        k: (10_000 - v) / 100 for k, v in copy.terms.by_level().items()
    }
    generator = _generator()
    billing = (ROOT / "api/fern/pages/billing.mdx").read_text(encoding="utf-8")
    assert billing == generator.billing_page(billing)
    assert release_facts.host_keep_terms() in billing
    assert f"waits {release_facts.first_withdrawal_hold_days()} days" in billing
    assert f"start at {release_facts.minimum_withdrawal()}." in billing

    earn = (ROOT / "api/fern/pages/earn.mdx").read_text(encoding="utf-8")
    assert earn == generator.earn_page(earn)
    assert release_facts.host_keep_terms() in earn
    assert facts["hostKeepShare"] == release_facts.host_keep_figure()
    assert facts["hostKeepShareFr"] == release_facts.host_keep_figure("fr")
    wizard = (ROOT / "api/wizard/src/take-rate.generated.ts").read_text(encoding="utf-8")
    assert wizard == generator.wizard_take()


def test_the_payout_terms_the_docs_quote_are_the_written_copy_of_the_config():
    """The docs quote the copy; the startup check compares the copy with the config in force."""
    from billing_terms import load_in_force_copy

    terms = load_in_force_copy().terms
    assert release_facts.first_withdrawal_hold_days() * 86_400 == terms.payout_first_hold_s
    assert release_facts.minimum_withdrawal() == f"${terms.payout_minimum_micros // 1_000_000}"


def test_a_new_take_in_force_makes_the_copy_stale_until_it_is_written_again(monkeypatch):
    from control_plane import startup_validation

    with config_in_force(_flat(1500), reason="the copy goes stale"):
        stale = startup_validation._check_take_copy()
        assert stale is not None and stale.severity == "warning"
        assert stale.code == "take_copy_stale"
        script = _snapshot_script()
        assert script.main(["--check"]) == 1
        written = script.in_force_copy()
        assert written.terms == TakeTerms(1500, False, dict.fromkeys(LEVELS, 1500))
        # Written again, the copy is the take in force: the check and the startup pass.
        import billing_terms
        import take_terms

        monkeypatch.setattr(script, "load_in_force_copy", lambda: written)
        # The billing settings' copy too, which follows production's config, not this database's.
        billing = script.billing_terms_copy()
        monkeypatch.setattr(billing_terms, "load_in_force_copy", lambda *_a, **_k: billing)
        assert script.main(["--check"]) == 0
        monkeypatch.setattr(take_terms, "load_in_force_copy", lambda *_a, **_k: written)
        assert startup_validation._check_take_copy() is None
        assert json.loads(written.to_json())["take_rate_bp"] == 1500
        monkeypatch.setattr(release_facts, "take_in_force", lambda: written)
        assert release_facts.render("{takeRatePct}/{hostKeepPct}") == "15/85"
        assert 'HOST_KEEP_SHARE = "85%";' in _generator().wizard_take()


def test_copy_names_each_levels_take_while_the_levels_differ_and_still_generates(
    monkeypatch,
):
    on = InForceCopy(TakeTerms(FLAT, True, LADDER), 99)
    monkeypatch.setattr(release_facts, "take_in_force", lambda: on)
    assert release_facts.take_rate_pct_by_level() == {
        "operator": 20,
        "veteran": 18,
        "elite": 15,
        "zenith": 12,
    }
    assert release_facts.render("{hostKeepPctOperator} {hostKeepPctZenith}") == "80 88"
    sentence = (
        "What a host keeps of every rental rises with its ladder level: 80% as an Operator, "
        "82% as a Veteran, 85% as an Elite and 88% as a Zenith. Xcelsior keeps the rest, and "
        "a run keeps the take it was placed at."
    )
    assert release_facts.host_keep_terms() == sentence
    generator = _generator()
    billing = (ROOT / "api/fern/pages/billing.mdx").read_text(encoding="utf-8")
    assert sentence in generator.billing_page(billing)
    earn = (ROOT / "api/fern/pages/earn.mdx").read_text(encoding="utf-8")
    assert sentence in generator.earn_page(earn)
    # Short copy names the range, so every written copy still generates.
    assert release_facts.host_keep_figure() == "80% to 88%"
    assert release_facts.host_keep_figure("fr") == "80 % à 88 %"
    assert 'HOST_KEEP_SHARE = "80% to 88%";' in generator.wizard_take()
    written = release_facts.frontend_facts()
    assert (written["hostKeepShare"], written["hostKeepShareFr"]) == ("80% to 88%", "80 % à 88 %")
    # One figure is not every host's, so a hand-filled {takeRatePct} still refuses.
    with pytest.raises(release_facts.NoOneTake):
        release_facts.take_rate_pct()
