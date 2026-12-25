"""Money already decided keeps the pricing config it was decided under.

The billing settings are append-only config rows, and a new one is in force
from the next publish. A change applies to what is decided after it, never to
what was decided before:

* a withdrawal records the config, the minimum it was checked against and the
  review ceiling it was held to, and its first-withdrawal wait is fixed when it
  is asked for;
* an earning records the config in force when it accrued;
* a zero-balance hold follows the config its first step recorded, so the
  deletion date its first email gave stays the date;
* a failed run is credited under the config its price book was published with.
"""

from __future__ import annotations

import os
import time
import uuid

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import provider_payouts as payouts  # noqa: E402
from tests._db_helpers import config_in_force, publish_test_book  # noqa: E402
from tests._track_record_world import DAY, World  # noqa: E402

pytestmark = pytest.mark.needs_db


@pytest.fixture
def world():
    w = World(time.time())
    yield w
    w.cleanup()


def _in_force() -> tuple[int, object]:
    """``(config version, settings)`` of the config in force."""
    import price_book
    from db import pg_transaction

    with pg_transaction() as conn:
        settings = price_book.settings_in_force(conn)
    return settings.config_version, settings


def _earning_provider(world: World) -> str:
    """A provider whose host ran one paid hour two days ago, accrued."""
    me = world.person()
    provider_id = world.provider_account(me)
    world.host(me, admitted_days_ago=400)
    _earn(world, world.hosts[-1])
    return provider_id


def _earn(world: World, host_id: str) -> str:
    job = world.job(host_id, world.renter(), start=world.now - 2 * DAY, seconds=3600, charge="paid")
    assert payouts.accrue_earnings(job_id=job).get("accrued") == 1
    return job


def _withdrawal(provider_id: str) -> dict:
    """The provider's one withdrawal as stored, asked for now (a first one: it waits)."""
    # One paid hour is under every minimum the config allows; an admin's
    # per-provider override, which the $12 to $20 range does not bind, lets it through.
    payouts.set_minimum(provider_id, "0.5")
    payouts.request_withdrawal(provider_id, method="stripe", requested_by="p")
    [row] = _rows(
        """SELECT id, status, config_version, minimum_micros, review_ceiling_micros,
                  hold_until, created_at
             FROM provider_withdrawals WHERE provider_id = %s""",
        (provider_id,),
    )
    return row


def _rows(query: str, params: tuple) -> list[dict]:
    from db import pg_transaction
    from psycopg.rows import dict_row

    with pg_transaction() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(query, params).fetchall()


def test_a_withdrawal_keeps_the_terms_it_was_decided_under(world):
    first = _earning_provider(world)
    version, settings = _in_force()
    before = _withdrawal(first)
    assert before["status"] == "held"
    assert before["config_version"] == version
    assert before["minimum_micros"] == 500_000, "the minimum it was checked against"
    # No earlier withdrawal: the ceiling is the floor.
    assert before["review_ceiling_micros"] == settings.payout_review_floor_micros
    waits = (before["hold_until"] - before["created_at"]).total_seconds()
    assert abs(waits - settings.payout_first_hold_s) < 60

    changes = {"payout_review_floor_micros": 400_000_000, "payout_first_hold_s": 3 * DAY}
    with config_in_force(changes, reason="a later config") as later:
        [still] = _rows("SELECT * FROM provider_withdrawals WHERE id = %s", (before["id"],))
        assert {key: still[key] for key in before} == before, "nothing it was decided on moved"

        after = _withdrawal(_earning_provider(world))
        assert after["config_version"] == later
        assert after["review_ceiling_micros"] == 400_000_000
        waits = (after["hold_until"] - after["created_at"]).total_seconds()
        assert abs(waits - 3 * DAY) < 60


def test_a_withdrawal_reads_its_terms_once(world, monkeypatch):
    """Every term comes from the one config it records, never a second read a publish could move."""
    provider_id = _earning_provider(world)
    _version, settings = _in_force()

    def second_read(*_args, **_kwargs):
        raise AssertionError("a withdrawal read the config in force a second time")

    monkeypatch.setattr(payouts, "payout_terms", second_read)
    # One paid hour is under the config's minimum; the refusal names that minimum.
    with pytest.raises(payouts.PayoutError) as refused:
        payouts.request_withdrawal(provider_id, method="stripe", requested_by="p")
    assert refused.value.reason == "below_minimum"
    assert f"${payouts.cad(settings.payout_minimum_micros)}" in str(refused.value)


def test_a_withdrawal_records_its_terms_together_or_not_at_all(world):
    """The database holds a withdrawal's config, minimum and ceiling together (migration 224)."""
    import psycopg
    from db import pg_transaction

    withdrawal = _withdrawal(_earning_provider(world))
    for broken in (
        "minimum_micros = NULL",
        "review_ceiling_micros = NULL",
        "config_version = NULL",
        "minimum_micros = 0",
        "review_ceiling_micros = 0",
    ):
        with pytest.raises(
            psycopg.errors.CheckViolation, match="ck_provider_withdrawals_decided_terms"
        ):
            with pg_transaction() as conn:
                conn.execute(
                    f"UPDATE provider_withdrawals SET {broken} WHERE id = %s", (withdrawal["id"],)
                )


def test_an_earning_records_the_config_in_force_when_it_accrued(world):
    provider_id = _earning_provider(world)
    host_id = world.hosts[-1]
    version, _settings = _in_force()
    with config_in_force({"payout_review_floor_micros": 400_000_000}) as later:
        _earn(world, host_id)
    splits = _rows(
        "SELECT config_version FROM payout_splits WHERE provider_id = %s ORDER BY id",
        (provider_id,),
    )
    assert [split["config_version"] for split in splits] == [version, later]


def test_a_zero_balance_hold_keeps_the_deletion_date_its_first_email_gave():
    import zero_balance_hold as hold
    from db import pg_transaction
    from psycopg.rows import dict_row

    began, later_hold = (f"hold-kept-{uuid.uuid4().hex[:8]}" for _ in range(2))
    since = time.time()
    try:
        with pg_transaction() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                version, terms = hold.hold_terms(cur, began, since)
                assert hold._claim(cur, began, since, "zero_email", version)
            assert hold.hold_view({"customer_id": began, "zero_since": since}, conn) == {
                "zero_since": since,
                "deletes_at": since + terms.zero_balance_hold_s,
            }

        longer = {"zero_balance_hold_s": 10 * DAY, "zero_balance_second_email_s": 6 * DAY}
        with config_in_force(longer, reason="a longer hold"):
            with pg_transaction() as conn:
                kept = hold.hold_view({"customer_id": began, "zero_since": since}, conn)
                assert kept["deletes_at"] == since + terms.zero_balance_hold_s
                with conn.cursor(row_factory=dict_row) as cur:
                    assert hold.hold_terms(cur, began, since) == (version, terms)
                new = hold.hold_view({"customer_id": later_hold, "zero_since": since}, conn)
                assert new["deletes_at"] == since + 10 * DAY, "a hold that begins now"
    finally:
        with pg_transaction() as conn:
            conn.execute(
                "DELETE FROM zero_balance_hold_steps WHERE customer_id = ANY(%s)",
                ([began, later_hold],),
            )


def test_every_step_of_a_hold_records_the_config_its_first_step_recorded(world):
    """A sweep that read a later config cannot record it on a hold that has begun."""
    import zero_balance_hold as hold
    from db import pg_transaction
    from psycopg.rows import dict_row

    owner = world.person()["customer_id"]
    since = time.time() - 5 * DAY
    try:
        with pg_transaction() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                version, _terms = hold.hold_terms(cur, owner, since)
                assert hold._claim(cur, owner, since, "zero_email", version)
        longer = {"zero_balance_hold_s": 10 * DAY, "zero_balance_second_email_s": 6 * DAY}
        with config_in_force(longer, reason="published while a sweep ran") as later:
            assert later != version
            with pg_transaction() as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    assert hold._claim(cur, owner, since, "day5_email", later)
                    assert hold._claim(cur, owner, since, "deleted", later)
        recorded = _rows(
            "SELECT step, config_version FROM zero_balance_hold_steps "
            "WHERE customer_id = %s ORDER BY step",
            (owner,),
        )
        assert {row["config_version"] for row in recorded} == {version}, recorded
    finally:
        with pg_transaction() as conn:
            conn.execute("DELETE FROM zero_balance_hold_steps WHERE customer_id = %s", (owner,))


def test_a_holds_email_gives_the_dates_of_the_config_its_first_step_recorded(world):
    """A sweep that read the config before another sweep's claim still writes the hold's dates."""
    import zero_balance_hold as hold
    from db import pg_transaction
    from psycopg.rows import dict_row

    owner = world.person()["customer_id"]
    since = time.time() - 5 * DAY
    sent: list = []
    try:
        with pg_transaction() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                version, terms = hold.hold_terms(cur, owner, since)
                assert hold._claim(cur, owner, since, "zero_email", version)
                hold._finish(cur, owner, since, "zero_email", "done", "")
        longer = {"zero_balance_hold_s": 10 * DAY, "zero_balance_second_email_s": 6 * DAY}
        with config_in_force(longer, reason="published while a sweep ran") as later:
            later_terms = _in_force()[1].billing_terms
            with pg_transaction() as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    outcome = hold._email_step(
                        conn,
                        cur,
                        owner,
                        since,
                        "day5_email",
                        hold.Held(disks=0, disk_bytes=0, volumes=1, volume_gb=10),
                        deliver=lambda email, to: sent.append(email) or True,
                        root="https://example.test",
                        config_version=later,
                        terms=later_terms,
                    )
        assert outcome == "sent"
        left = (terms.zero_balance_hold_s - terms.zero_balance_second_email_s) // DAY
        assert sent[0].subject == f"Your disks will be deleted in {left} days"
    finally:
        with pg_transaction() as conn:
            conn.execute("DELETE FROM zero_balance_hold_steps WHERE customer_id = %s", (owner,))


def test_a_hold_a_release_before_224_began_keeps_the_dates_its_first_email_gave(world):
    """A deploy migrates before it swaps, so the old release sweeps a few minutes
    on the 224 schema, and the steps it takes record no config. It held disks 7
    days with the second email at 4, the values 224 seeded into every config
    there was; a shorter hold published later never shortens one it began."""
    import zero_balance_hold as hold
    from db import pg_transaction
    from psycopg.rows import dict_row

    owner = world.person()["customer_id"]
    since = time.time() - 5 * DAY
    try:
        with pg_transaction() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                version, _terms = hold.hold_terms(cur, owner, since)
                assert hold._claim(cur, owner, since, "zero_email", version)
                hold._finish(cur, owner, since, "zero_email", "done", "")
            # The old release's insert names no config_version.
            conn.execute(
                "UPDATE zero_balance_hold_steps SET config_version = NULL WHERE customer_id = %s",
                (owner,),
            )
            oldest = conn.execute("SELECT min(config_version) FROM pricing_configs").fetchone()[0]
        shorter = {"zero_balance_hold_s": 3 * DAY, "zero_balance_second_email_s": DAY}
        with config_in_force(shorter, reason="a shorter hold, after the deploy") as later:
            with pg_transaction() as conn:
                view = hold.hold_view(
                    {"customer_id": owner, "zero_since": since}, conn, now=since + DAY
                )
                assert view["deletes_at"] == since + 7 * DAY, view
                with conn.cursor(row_factory=dict_row) as cur:
                    kept, terms = hold.hold_terms(cur, owner, since)
                    assert (kept, terms.zero_balance_hold_s) == (oldest, 7 * DAY)
                    assert terms.zero_balance_second_email_s == 4 * DAY
                    assert hold._claim(cur, owner, since, "day5_email", later)
        recorded = _rows(
            "SELECT step, config_version FROM zero_balance_hold_steps WHERE customer_id = %s",
            (owner,),
        )
        assert {row["step"]: row["config_version"] for row in recorded} == {
            "zero_email": None,
            "day5_email": oldest,
        }
    finally:
        with pg_transaction() as conn:
            conn.execute("DELETE FROM zero_balance_hold_steps WHERE customer_id = %s", (owner,))


def test_a_failed_run_is_credited_under_its_books_config():
    from db import pg_transaction
    from host_failures import credit_terms

    placed_on = publish_test_book()
    version, settings = _in_force()
    hours = settings.failure_credit_hours
    with config_in_force({"failure_credit_hours": hours + 2}) as later:
        published_later = publish_test_book()
        with pg_transaction() as conn:
            assert credit_terms(conn, placed_on) == (version, settings.billing_terms)
            assert credit_terms(conn, published_later)[0] == later
            assert credit_terms(conn, published_later)[1].failure_credit_hours == hours + 2
            # A run placed without a book: the config in force when it failed.
            assert credit_terms(conn, None)[1].failure_credit_hours == hours + 2
        assert settings.billing_terms.failure_credit_micros(2_000_000) == hours * 2_000_000
