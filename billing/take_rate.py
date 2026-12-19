"""What Xcelsior takes from a host's rental, decided once when the run is placed.

The definitive billing rules, "The take rate and the host ladder". The terms
are a setting in the pricing config (``core/take_terms.py``,
``pricing_configs``), read through the config in force
(``price_book.settings_in_force``): the config the live price book was
published with, so a new config changes what a run is taken at the next
publish, the same moment it changes every price.

:func:`take_for` is the one function that says what a host is taken: the flat
take while the ladder is off; with it on, the take of the ladder level the
machine's owner holds at that moment (``hosts/ladder.py``), operator when none
is recorded. Placement calls it once and freezes the take, the switch and the
level onto the run (``attempt_billing.snapshot_rates``), so a later config or a
promotion never changes a run already placed. Floor gating, today's payout and
the host listing call it for the host's own owner.

``XCELSIOR_PLATFORM_CUT``, which every run was taken until now, is read here
only to compare: migration 221 carried it into the config, and the API refuses
to start in production while it is set to a take the config in force does not
have (``control_plane.startup_validation``).
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Iterable
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, NamedTuple

from take_terms import LEVELS, TakeTerms

VARIABLE = "XCELSIOR_PLATFORM_CUT"

#: The variable as a plain decimal fraction: ``0``, ``0.20``, ``.2``. No sign,
#: exponent, percent or whole number, so a value can mean only one thing.
_CUT_FRACTION = re.compile(r"0(\.\d+)?|0?\.\d+")


class Take(NamedTuple):
    """``(take_rate_bp, ladder_on, level)``: what one run is taken, and why.

    ``level`` is the ladder level the take was read for, and None while the
    ladder is off (no level decides the take then).
    """

    take_rate_bp: int
    ladder_on: bool
    level: str | None


def bootstrap_take_bp(raw: str | None = None) -> int | None:
    """``XCELSIOR_PLATFORM_CUT`` in integer basis points, or None when it is unset.

    Only a plain decimal fraction above 0 and below 1 is accepted, the takes
    the pricing config allows: ``0.20`` is 20%. Anything else raises
    ``ValueError``. "1", "1.0" and "1e2" were once all read as a 100% cut (a
    whole number counted as a percent), and "NaN" raised a decimal error from
    deep inside a payout.
    """
    if raw is None:
        raw = os.environ.get(VARIABLE, "")
    text = str(raw).strip()
    if not text:
        return None
    bp = (
        int((Decimal(text) * 10_000).quantize(Decimal(1), rounding=ROUND_HALF_UP))
        if _CUT_FRACTION.fullmatch(text)
        else None
    )
    if bp is None or not 0 < bp < 10_000:
        raise ValueError(
            f"{VARIABLE} must be a decimal fraction above 0 and below 1 "
            f"(0.20 is a 20% take); got {raw!r}"
        )
    return bp


def terms_of(settings: Any) -> TakeTerms:
    """The take terms of one ``price_book.Settings``."""
    return TakeTerms(
        flat_bp=int(settings.take_rate_bp),
        ladder_on=bool(settings.take_ladder_on),
        ladder_bp=dict(settings.take_ladder_bp),
    )


def _with_conn(conn, read: Callable[[Any], Any]) -> Any:
    if conn is not None:
        return read(conn)
    from db import pg_connection

    with pg_connection() as own:
        return read(own)


def terms_in_force(conn=None) -> TakeTerms:
    """The take terms of the config in force (``price_book.settings_in_force``)."""
    from price_book import settings_in_force

    return _with_conn(conn, lambda c: terms_of(settings_in_force(c)))


def _owner(owner_user_id: Any) -> str | None:
    text = str(owner_user_id or "").strip()
    return text or None


def takes_for(
    conn, owner_user_ids: Iterable[Any], terms: TakeTerms, at: float
) -> dict[str | None, Take]:
    """:func:`take_for` for many owners at once: one ladder read for all of them."""
    owners = {_owner(owner) for owner in owner_user_ids}
    if not terms.ladder_on:
        flat = Take(terms.flat_bp, False, None)
        return {owner: flat for owner in owners}
    from psycopg.rows import dict_row

    from ladder import tiers_at

    def read(c) -> dict[str, str]:
        with c.cursor(row_factory=dict_row) as cur:
            return tiers_at(cur, [owner for owner in owners if owner], at)

    levels = _with_conn(conn, read)
    taken = {}
    for owner in owners:
        level = (levels.get(owner) if owner else None) or LEVELS[0]
        taken[owner] = Take(terms.bp_for(level), True, level)
    return taken


def take_for(conn, owner_user_id: Any, terms: TakeTerms, at: float) -> Take:
    """What a run on a machine owned by ``owner_user_id`` is taken under ``terms`` at ``at``.

    The flat take while the ladder is off; with it on, the take of the owner's
    ladder level at ``at`` (``ladder.tier_at``), operator when no level is
    recorded or the machine names no owner. ``at`` is epoch seconds.
    """
    return takes_for(conn, [owner_user_id], terms, at)[_owner(owner_user_id)]


def take_lookup(
    conn=None,
    *,
    owners: Iterable[Any] = (),
    terms: TakeTerms | None = None,
    at: float | None = None,
) -> Callable[[Any], Take]:
    """:func:`take_for` for one response: the terms read once, ``owners`` read up front.

    For a listing or a snapshot that prices many hosts: every owner it names
    in ``owners`` costs one ladder read in all; any other is read when asked.
    """
    terms = terms if terms is not None else terms_in_force(conn)
    moment = time.time() if at is None else float(at)
    cache: dict[str | None, Take] = dict(takes_for(conn, owners, terms, moment))

    def lookup(owner_user_id: Any) -> Take:
        owner = _owner(owner_user_id)
        if owner not in cache:
            cache.update(takes_for(conn, [owner], terms, moment))
        return cache[owner]

    return lookup
