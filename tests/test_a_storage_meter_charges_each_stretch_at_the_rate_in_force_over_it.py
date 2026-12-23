"""A storage meter charges each stretch of time at the rate in force over it.

A config is in force from the moment the book published with it goes live
(``price_book.in_force_over``). A span a meter bills can wait through a
publish, while its owner is suspended for something else, so a meter cuts its
slice where its rate changed: the time before is charged at the rate then, the
rest at the new rate by later slices, never the newest rate for time before it.

A slice cut short (at a top-up, or where the rate changed) can never grow, so
it is recorded however little it is worth; skipped, every later tick would cut
the same slice again and the meter would never move past it.
"""

from __future__ import annotations

import uuid

import pytest

from billing import get_billing_engine
from db import _get_pg_pool, pg_transaction
from tests._db_helpers import config_in_force, publish_test_book


def _live() -> tuple[int, float]:
    """(live book version, the moment it went live, in unix seconds)."""
    with _get_pg_pool().connection() as conn:
        book, at = conn.execute(
            """SELECT b.book_version, extract(epoch FROM b.published_at)::float8
                 FROM live_price_book l JOIN price_books b ON b.book_version = l.book_version"""
        ).fetchone()
    return int(book), float(at)


def test_the_config_in_force_over_a_stretch_is_each_book_that_was_live_over_it():
    import price_book

    def volume(settings) -> int:
        return settings.volume_storage_rate_micros

    with config_in_force({"volume_storage_rate_micros": 41_000}, reason="the first stretch"):
        a, at_a = _live()
        with config_in_force({"volume_storage_rate_micros": 42_000}, reason="the second"):
            b, at_b = _live()
            publish_test_book()  # a book on the same config: the rate does not change
            c, at_c = _live()
            end = at_c + 3600
            with pg_transaction() as conn:
                stretches = price_book.in_force_over(conn, at_a, end)
                assert [(s.start, s.end, s.book_version) for s in stretches] == [
                    (at_a, at_b, a),
                    (at_b, at_c, b),
                    (at_c, end, c),
                ]
                assert [volume(s.settings) for s in stretches] == [41_000, 42_000, 42_000]

                # Billed from the first stretch, a slice stops where the rate changed.
                assert price_book.rate_over(conn, at_a, end, volume) == (41_000, a, at_b)
                middle = (at_a + at_b) / 2
                assert price_book.rate_over(conn, middle, end, volume) == (41_000, a, at_b)
                # A publish that keeps the rate does not cut a slice.
                assert price_book.rate_over(conn, at_b, end, volume) == (42_000, b, end)
                with pytest.raises(ValueError, match="no time between"):
                    price_book.in_force_over(conn, end, end)


def test_a_volume_slice_cut_at_a_top_up_is_recorded_however_small_and_billing_moves_past_it(
    monkeypatch,
):
    import volumes

    owner = f"vol-cut-{uuid.uuid4().hex[:10]}"
    engine = get_billing_engine()
    engine.deposit(owner, 10)
    made = volumes.VolumeEngine()
    monkeypatch.setattr(made, "_provision_volume_storage", lambda *a, **kw: True)
    monkeypatch.setattr(made, "_emit_event", lambda *a, **kw: None)
    volume_id = made.create_volume(owner, "cut-vol", 1)["volume_id"]
    try:
        with _get_pg_pool().connection() as conn:
            start = float(
                conn.execute(
                    "SELECT extract(epoch FROM clock_timestamp())::float8 - 3600"
                ).fetchone()[0]
            )
            conn.execute(
                "UPDATE volumes SET created_at = %s WHERE volume_id = %s", (start, volume_id)
            )
            # The wallet was at zero until ten seconds into the volume's life. Ten
            # seconds of one GB is worth about a ninth of a micro.
            conn.execute(
                """INSERT INTO wallet_zero_periods (customer_id, started_at, ended_at)
                   VALUES (%s, %s, %s)""",
                (owner, start - 100, start + 10),
            )
        engine.auto_billing_cycle()
        engine.auto_billing_cycle()
        with _get_pg_pool().connection() as conn:
            cycles = conn.execute(
                """SELECT period_start, period_end, amount_micros, status FROM billing_cycles
                    WHERE job_id = %s ORDER BY period_start""",
                (volume_id,),
            ).fetchall()
        assert len(cycles) >= 2, "a slice worth less than a micro stalled the volume's billing"
        assert tuple(cycles[0]) == (start, start + 10, 0, "waived"), "at zero, and recorded"
        assert cycles[1][0] == start + 10, "the next slice starts at the top-up"
    finally:
        with _get_pg_pool().connection() as conn:
            conn.execute("DELETE FROM billing_cycles WHERE job_id = %s", (volume_id,))
            conn.execute("DELETE FROM volumes WHERE volume_id = %s", (volume_id,))
            conn.execute("DELETE FROM wallet_zero_periods WHERE customer_id = %s", (owner,))
