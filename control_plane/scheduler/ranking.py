"""How a host is ranked, in one place, so two paths cannot rank differently.

`scheduler.allocate_best_host` ranks by **compute efficiency weighted by
reputation** — XCU per unit price, times the host's search boost.
`preference.choose_host` sorted by price and took the first survivor, which is a
**different selection policy**, not a second implementation of the same one.

That difference is invisible and it matters: a user who states
`require_verified` and nothing else has asked for verification. Answering with
*the cheapest* verified host rather than the best one they could have had is
answering a question they did not ask — the same objection `choose_host`'s own
`premium_exceeded` refusal raises about placing over a stated bound.

So the ranker lives here and neither path owns it. The premium is still measured
against the **cheapest eligible** host, because "15% more" has to be 15% more
than a number the user would recognise; what changes is only which survivor is
picked once the constraints have been applied.

## Why this is unit-safe

The legacy path reads `cost_per_hour` in dollars and the preference path reads
`price_cents_per_hour` in cents. Ranking is by `max`, so a constant factor
cannot change the order — but *mixing* the two within one list would, by 100×.
`normalise_price_cents` is therefore the only price reader here, exactly as it
is in the projection.
"""

from __future__ import annotations

import logging

from control_plane.scheduler.host_projection import normalise_price_cents

log = logging.getLogger(__name__)


def host_efficiency_score(host: dict) -> float:
    """Compute per unit price, weighted by reputation. Higher is better.

    The price is the published rate of the host's GPU model, the same on every
    host of that model: among hosts of one model it is a constant and only
    compute and reputation decide, and across models it is what a renter pays.
    A host whose model has no published rate cannot be billed, so it ranks
    below every priced host; no price is made up for it.
    """
    from scheduler import estimate_compute_score

    price = normalise_price_cents(host)
    if not price or price <= 0:
        return 0.0
    compute = host.get("compute_score") or estimate_compute_score(host.get("gpu_model", ""))
    efficiency = compute / price

    boost = 1.0
    try:
        from scheduler import get_reputation_engine

        boost = get_reputation_engine().compute_score(host["host_id"]).search_boost
    except Exception as exc:
        # Unchanged from the original: an unreachable reputation store ranks
        # every host neutrally rather than failing the placement.
        log.debug("reputation boost unavailable for %s: %s", host.get("host_id"), exc)

    return efficiency * boost
