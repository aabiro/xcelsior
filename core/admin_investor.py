"""Investor figures for the admin panel.

One exclusion rule and one conversion. A synthetic-monitor account is
``users.preferences.synthetic`` together with a canary address, and the demo
account is the address in ``demo_account``. Neither is a customer, and neither
one's usage, jobs, or wallet movements enter a customer, revenue, journey, or
adoption figure.

Charged usage is integer micros summed first and converted once with
``money.micros_to_cad``. Wallet deposits and admin credits are not revenue.
A read that fails is ``unavailable`` and carries no number. A real zero is
``empty``.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from typing import Any

from demo_account import DEMO_EMAIL
from money import micros_to_cad
from synthetic_accounts import is_synthetic_address

CHARGED_USAGE_DEFINITION = (
    "Charged usage counts each real-customer charge once, converted once from "
    "integer micros. A charged billing cycle belongs to the window that contains "
    "its period start. A usage meter belongs to the window that contains its "
    "completion, and only when that job has no charged billing cycle: the meter "
    "total is updated in place and is not a second charge. Wallet deposits and "
    "admin credits are not included. Synthetic-monitor accounts and the demo "
    "account are not customers."
)

JOURNEY_DEFINITIONS = (
    {
        "id": "signed_up",
        "label": "Signed up",
        "definition": "Real customer accounts created in this window.",
    },
    {
        "id": "used_product",
        "label": "Used the product",
        "definition": (
            "Signed up in this window, and have a job, a volume, a serverless "
            "endpoint, a usage meter, or a billing cycle."
        ),
    },
    {
        "id": "billed",
        "label": "Billed",
        "definition": "Used the product, and have a usage meter or a charged billing cycle.",
    },
    {
        "id": "paid",
        "label": "Paid",
        "definition": "Billed, and the charges sum to more than zero.",
    },
)

ADOPTION_HISTORY_NOTE = (
    "This is a count of recorded use in the selected window. Periods before "
    "those records existed are unknown, not zero."
)

_PRODUCTS = ("on_demand", "spot", "reserved", "serverless", "storage")


def window_bounds(days: int, now: float | None = None) -> dict[str, float | int]:
    """The selected window and the window of the same length before it."""
    span = max(1, min(int(days), 365))
    end = time.time() if now is None else float(now)
    since = end - span * 86400
    return {"days": span, "since": since, "until": end, "previous_since": since - span * 86400}


def unavailable(note: str) -> dict[str, str]:
    """A supporting read failed. No number, no empty list."""
    return {"status": "unavailable", "note": note}


def _money_series(micros: int, *, definition: str, note: str = "") -> dict[str, Any]:
    if micros == 0:
        return {
            "status": "empty",
            "micros": 0,
            "cad": 0.0,
            "definition": definition,
            "note": note or "No real-customer amount in this window.",
        }
    return {
        "status": "ok",
        "micros": int(micros),
        "cad": micros_to_cad(int(micros)),
        "definition": definition,
        "note": note,
    }


def customer_place(country: str | None, region: str | None) -> tuple[str, str]:
    """Country name, then region name. A code such as ``ca-on`` is never returned."""
    import pycountry

    raw_country = str(country or "").strip()
    raw_region = str(region or "").strip()
    country_code, region_code = _split_place_code(raw_region)
    if country_code is None:
        country_code, region_code = _split_place_code(raw_country)
        if country_code is not None and not raw_region:
            raw_region = ""
    if country_code is None and len(raw_country) == 2 and raw_country.isalpha():
        country_code = raw_country.upper()

    country_name = _country_name(pycountry, raw_country, country_code)
    if country_code is None and country_name != "Unknown":
        try:
            found = pycountry.countries.lookup(country_name)
        except LookupError:
            found = None
        if found is not None:
            country_code = found.alpha_2

    region_name = _region_name(pycountry, country_code, raw_region, region_code)
    return country_name, region_name


def _split_place_code(value: str) -> tuple[str | None, str | None]:
    import re

    match = re.fullmatch(r"([A-Za-z]{2})-([A-Za-z0-9]{1,3})", value.strip())
    if match is None:
        return None, None
    return match.group(1).upper(), match.group(2).upper()


def _country_name(pycountry: Any, raw: str, code: str | None) -> str:
    if code:
        found = pycountry.countries.get(alpha_2=code)
        if found is not None:
            return str(found.name)
        return "Unknown"
    if not raw:
        return "Unknown"
    try:
        return str(pycountry.countries.lookup(raw).name)
    except LookupError:
        if _looks_like_code(raw):
            return "Unknown"
        return raw


def _region_name(pycountry: Any, country_code: str | None, raw: str, code: str | None) -> str:
    import re

    token = (code or raw).strip()
    if not token:
        return "Unknown"
    if country_code:
        subdivision = pycountry.subdivisions.get(code=f"{country_code}-{token.upper()}")
        if subdivision is None and not code:
            for candidate in pycountry.subdivisions.get(country_code=country_code) or []:
                if str(candidate.name).casefold() == token.casefold():
                    subdivision = candidate
                    break
        if subdivision is not None:
            return re.sub(r"\s*\[[^\]]*\]", "", str(subdivision.name)).strip() or "Unknown"
    if _looks_like_code(token) or (len(token) <= 3 and token.isalpha() and token.upper() == token):
        return "Unknown"
    return token


def _looks_like_code(value: str) -> bool:
    import re

    return bool(re.fullmatch(r"[A-Za-z]{2}(?:-[A-Za-z0-9]{1,3})?", value.strip()))


def is_test_account(user: dict[str, Any]) -> str | None:
    """``demo``, ``synthetic``, or None when the account is a real customer.

    Synthetic requires both the preference mark and a canary address. A mark
    on a normal address is not the monitor's account.
    """
    email = str(user.get("email") or "").strip().lower()
    if email and email == str(DEMO_EMAIL or "").strip().lower():
        return "demo"
    preferences = user.get("preferences")
    if isinstance(preferences, str):
        try:
            preferences = json.loads(preferences)
        except json.JSONDecodeError:
            preferences = None
    marked = isinstance(preferences, dict) and preferences.get("synthetic") is True
    if marked and is_synthetic_address(email):
        return "synthetic"
    return None


def owner_keys(user: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for field in ("customer_id", "user_id", "email"):
        value = str(user.get(field) or "").strip()
        if value and value not in keys:
            keys.append(value)
    return keys


def split_population(users: list[dict[str, Any]]) -> dict[str, Any]:
    """Split already-loaded accounts. A key shared with a test account is not real."""
    real: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    real_keys: set[str] = set()
    test_keys: set[str] = set()
    for row in users:
        user = dict(row)
        kind = is_test_account(user)
        keys = owner_keys(user)
        if kind:
            user["test_kind"] = kind
            test.append(user)
            test_keys.update(keys)
        else:
            real.append(user)
            real_keys.update(keys)
    real_keys -= test_keys
    return {
        "real": real,
        "test": test,
        "real_keys": sorted(real_keys),
        "real_user_ids": [str(user["user_id"]) for user in real if user.get("user_id")],
    }


def load_population() -> dict[str, Any]:
    """Every account, split into real customers and test accounts. Raises on failure."""
    with _connection() as conn:
        rows = conn.execute("""SELECT user_id, email, customer_id, country, province, preferences,
                      created_at, role
                 FROM users""").fetchall()
    return split_population([dict(row) for row in rows])


def charged_usage(real_keys: list[str], since: float, until: float) -> dict[str, Any]:
    """Charged usage for real customers in ``[since, until)``. Raises on failure.

    A charged billing cycle is the charge and is dated by ``period_start``.
    A usage meter's total is included only when that job has no charged cycle,
    and then only in the window that contains ``completed_at``. ``created_at``
    is when the meter row was inserted, which is not when it was charged.
    Host location for a cycle is the place recorded on that job's meter. The
    meter's lifetime total is not added again.
    """
    if not real_keys:
        empty = _money_series(0, definition=CHARGED_USAGE_DEFINITION)
        empty.update(
            {
                "daily": [],
                "by_product": _product_rows({}),
                "by_gpu": [],
                "by_host_location": [],
                "top_customers": [],
                "gpu_seconds": 0.0,
                "billed_jobs": 0,
                "paying_keys": [],
            }
        )
        return empty

    daily: dict[str, dict[str, Any]] = {}
    products: dict[str, dict[str, Any]] = {}
    gpus: dict[str, dict[str, Any]] = {}
    hosts: dict[tuple[str, str], dict[str, Any]] = {}
    customers: dict[str, dict[str, Any]] = {}
    job_ids: set[str] = set()
    gpu_seconds = 0.0
    daily_gpu: dict[str, float] = {}

    with _connection() as conn:
        meter_rows = conn.execute(
            """SELECT m.owner AS owner,
                      to_char(to_timestamp(m.completed_at), 'YYYY-MM-DD') AS day,
                      COALESCE(m.total_cost_micros, 0)::bigint AS micros,
                      m.job_id AS job_id,
                      COALESCE(m.gpu_seconds, 0) AS gpu_seconds,
                      COALESCE(m.gpu_model, '') AS gpu_model,
                      COALESCE(m.country, '') AS country,
                      COALESCE(m.province, '') AS province,
                      CASE
                        WHEN j.spec->>'job_type' = 'serverless_worker' THEN 'serverless'
                        WHEN COALESCE(m.pricing_mode, 'on_demand') LIKE 'reserved%%' THEN 'reserved'
                        WHEN COALESCE(m.pricing_mode, 'on_demand') = 'spot' THEN 'spot'
                        ELSE 'on_demand'
                      END AS product
                 FROM usage_meters m
                 LEFT JOIN jobs j ON j.job_id = m.job_id
                WHERE m.completed_at >= %s AND m.completed_at < %s
                  AND COALESCE(m.total_cost_micros, 0) > 0
                  AND m.owner = ANY(%s)
                  AND NOT EXISTS (
                        SELECT 1 FROM billing_cycles b
                         WHERE b.status = 'charged'
                           AND COALESCE(b.amount_micros, 0) > 0
                           AND b.job_id = m.job_id
                           AND b.job_id IS NOT NULL
                           AND b.job_id <> ''
                  )""",
            (since, until, real_keys),
        ).fetchall()
        cycle_rows = conn.execute(
            """SELECT b.customer_id AS owner,
                      to_char(to_timestamp(b.period_start), 'YYYY-MM-DD') AS day,
                      COALESCE(b.amount_micros, 0)::bigint AS micros,
                      COALESCE(b.job_id, '') AS job_id,
                      CASE
                        WHEN b.resource_type IN ('volume', 'storage') THEN 0
                        ELSE COALESCE(b.duration_seconds, 0)
                      END AS gpu_seconds,
                      COALESCE(b.gpu_model, '') AS gpu_model,
                      place.country AS country,
                      place.province AS province,
                      CASE
                        WHEN b.resource_type LIKE 'serverless%%' THEN 'serverless'
                        WHEN b.resource_type IN ('volume', 'storage') THEN 'storage'
                        WHEN COALESCE(b.pricing_mode, 'on_demand') LIKE 'reserved%%' THEN 'reserved'
                        WHEN COALESCE(b.pricing_mode, 'on_demand') = 'spot' THEN 'spot'
                        ELSE 'on_demand'
                      END AS product
                 FROM billing_cycles b
                 LEFT JOIN LATERAL (
                       SELECT m.country, m.province
                         FROM usage_meters m
                        WHERE m.job_id = b.job_id
                          AND b.job_id <> ''
                          AND (
                                COALESCE(m.country, '') <> ''
                                OR COALESCE(m.province, '') <> ''
                          )
                        ORDER BY m.completed_at DESC NULLS LAST
                        LIMIT 1
                 ) place ON TRUE
                WHERE b.status = 'charged'
                  AND b.period_start >= %s AND b.period_start < %s
                  AND COALESCE(b.amount_micros, 0) > 0
                  AND b.customer_id = ANY(%s)""",
            (since, until, real_keys),
        ).fetchall()

    total = 0
    for row in list(meter_rows) + list(cycle_rows):
        micros = int(row["micros"] or 0)
        total += micros
        day = str(row["day"] or "")
        _accumulate(daily, day, micros, _job_token(row["job_id"]))
        product = str(row["product"] or "on_demand")
        if product not in _PRODUCTS:
            product = "on_demand"
        _accumulate(products, product, micros, _job_token(row["job_id"]))
        owner = str(row["owner"] or "")
        _accumulate(customers, owner, micros, _job_token(row["job_id"]))
        token = _job_token(row["job_id"])
        if token:
            job_ids.add(token)
        if "gpu_seconds" in row and row["gpu_seconds"] is not None:
            seconds = float(row["gpu_seconds"] or 0)
            gpu_seconds += seconds
            if day and seconds:
                daily_gpu[day] = daily_gpu.get(day, 0.0) + seconds
        # A cycle with no meter place has NULL country and province. An empty
        # string is a meter that recorded no place, which stays in Unknown.
        if row.get("country") is not None or row.get("province") is not None:
            place = customer_place(row.get("country"), row.get("province"))
            _accumulate(hosts, place, micros, token)
        model = str(row.get("gpu_model") or "").strip() or "Unknown"
        if row.get("product") != "storage":
            _accumulate(gpus, model, micros, token)

    series = _money_series(total, definition=CHARGED_USAGE_DEFINITION)
    series["daily"] = [
        {
            "date": day,
            "micros": slot["micros"],
            "revenue": micros_to_cad(slot["micros"]),
            "jobs": slot["jobs"],
            "gpu_seconds": daily_gpu.get(day, 0.0),
            "gpu_hours": round(daily_gpu.get(day, 0.0) / 3600, 4),
        }
        for day, slot in sorted(daily.items())
        if day
    ]
    series["by_product"] = _product_rows(products)
    series["by_gpu"] = _ranked_rows(gpus, "gpu_model")
    series["by_host_location"] = [
        {
            "country": country,
            "region": region,
            "label": f"{country}, {region}",
            "micros": slot["micros"],
            "revenue": micros_to_cad(slot["micros"]),
            "jobs": slot["jobs"],
        }
        for (country, region), slot in sorted(hosts.items(), key=lambda item: -item[1]["micros"])
    ]
    series["top_customers"] = _ranked_rows(customers, "owner")
    series["gpu_seconds"] = gpu_seconds
    series["billed_jobs"] = len(job_ids)
    series["paying_keys"] = [key for key, slot in customers.items() if slot["micros"] > 0]
    series["host_location_note"] = (
        "Host location is the country and region recorded on the usage meter, "
        "which is where the machine ran. A billing cycle uses that place and "
        "does not add the meter's lifetime total. It is not where the customer is."
    )
    return series


def wallet_movements(real_keys: list[str], since: float, until: float) -> dict[str, Any]:
    """Deposits and admin credits for real customers. These are not revenue."""
    deposits = 0
    credits = 0
    daily: dict[str, int] = {}
    if real_keys:
        with _connection() as conn:
            rows = conn.execute(
                """SELECT tx_type,
                          to_char(to_timestamp(created_at), 'YYYY-MM-DD') AS day,
                          COALESCE(SUM(amount_micros), 0)::bigint AS micros
                     FROM wallet_transactions
                    WHERE created_at >= %s AND created_at < %s
                      AND tx_type IN ('deposit', 'credit')
                      AND customer_id = ANY(%s)
                    GROUP BY tx_type, day""",
                (since, until, real_keys),
            ).fetchall()
        for row in rows:
            micros = int(row["micros"] or 0)
            if row["tx_type"] == "deposit":
                deposits += micros
                daily[str(row["day"])] = daily.get(str(row["day"]), 0) + micros
            elif row["tx_type"] == "credit":
                credits += micros
    return {
        "deposits": _money_series(
            deposits,
            definition="Wallet deposits. Not revenue.",
            note="Money added to a wallet. It is not charged usage.",
        ),
        "credits": _money_series(
            credits,
            definition="Admin credits. Not revenue.",
            note="Credit an operator granted. It is not charged usage.",
        ),
        "daily_deposits": [
            {"date": day, "micros": micros, "deposits": micros_to_cad(micros)}
            for day, micros in sorted(daily.items())
            if day
        ],
    }


def billed_jobs_by_owner() -> dict[str, set[str]]:
    """Distinct charged job ids. A meter row with no charge is not a billed job."""
    found: dict[str, set[str]] = {}
    with _connection() as conn:
        rows = conn.execute("""SELECT owner, job_id FROM usage_meters
                WHERE job_id IS NOT NULL AND job_id <> ''
                  AND COALESCE(total_cost_micros, 0) > 0
                UNION
               SELECT customer_id AS owner, job_id FROM billing_cycles
                WHERE status = 'charged'
                  AND COALESCE(amount_micros, 0) > 0
                  AND job_id IS NOT NULL AND job_id <> ''""").fetchall()
    for row in rows:
        owner = str(row["owner"] or "")
        job_id = str(row["job_id"] or "")
        if owner and job_id:
            found.setdefault(owner, set()).add(job_id)
    return found


def last_billed_at_by_owner() -> dict[str, float]:
    """Latest charge time per owner.

    ``usage_meters.created_at`` is when the row was inserted, which is the
    start of the job, not the charge. A charge is the meter's completion when
    it has a cost, or a charged billing cycle's period start.
    """
    found: dict[str, float] = {}
    with _connection() as conn:
        rows = conn.execute("""SELECT owner, MAX(completed_at) AS last_at
                 FROM usage_meters
                WHERE owner IS NOT NULL AND owner <> ''
                  AND COALESCE(total_cost_micros, 0) > 0
                  AND completed_at IS NOT NULL
                GROUP BY owner
                UNION ALL
               SELECT customer_id AS owner, MAX(period_start) AS last_at
                 FROM billing_cycles
                WHERE status = 'charged'
                  AND COALESCE(amount_micros, 0) > 0
                  AND customer_id IS NOT NULL AND customer_id <> ''
                  AND period_start IS NOT NULL
                GROUP BY customer_id""").fetchall()
    for row in rows:
        owner = str(row["owner"] or "")
        stamp = float(row["last_at"] or 0)
        if owner and stamp > found.get(owner, 0.0):
            found[owner] = stamp
    return found


def journey(real_users: list[dict[str, Any]], since: float, until: float) -> dict[str, Any]:
    """One nested path for the signup cohort. A later stage is a subset. Raises."""
    cohort = [
        user
        for user in real_users
        if isinstance(user.get("created_at"), (int, float))
        and since <= float(user["created_at"]) < until
    ]
    cohort_keys = {key: user for user in cohort for key in owner_keys(user)}
    used: set[str] = set()
    billed: set[str] = set()
    paid_micros: dict[str, int] = {}

    if cohort_keys:
        keys = list(cohort_keys)
        with _connection() as conn:
            for row in conn.execute(
                """SELECT owner_id AS owner FROM jobs
                    WHERE owner_id = ANY(%s)
                    UNION
                   SELECT owner_id FROM serverless_endpoints
                    WHERE deleted_at = 0 AND owner_id = ANY(%s)
                    UNION
                   SELECT owner_id FROM volumes
                    WHERE status <> 'deleted' AND owner_id = ANY(%s)""",
                (keys, keys, keys),
            ).fetchall():
                _mark(used, cohort_keys, row["owner"])
            for row in conn.execute(
                """SELECT owner, COALESCE(SUM(total_cost_micros), 0)::bigint AS micros
                     FROM usage_meters
                    WHERE owner = ANY(%s)
                    GROUP BY owner""",
                (keys,),
            ).fetchall():
                _mark(used, cohort_keys, row["owner"])
                _mark(billed, cohort_keys, row["owner"])
                _add_paid(paid_micros, cohort_keys, row["owner"], int(row["micros"] or 0))
            for row in conn.execute(
                """SELECT customer_id AS owner,
                          COALESCE(SUM(amount_micros), 0)::bigint AS micros
                     FROM billing_cycles
                    WHERE status = 'charged' AND customer_id = ANY(%s)
                    GROUP BY customer_id""",
                (keys,),
            ).fetchall():
                _mark(used, cohort_keys, row["owner"])
                _mark(billed, cohort_keys, row["owner"])
                _add_paid(paid_micros, cohort_keys, row["owner"], int(row["micros"] or 0))

    signed_ids = {str(user.get("user_id") or user.get("email")) for user in cohort}
    used_ids = signed_ids & used
    billed_ids = used_ids & billed
    paid_ids = {user_id for user_id in billed_ids if paid_micros.get(user_id, 0) > 0}
    stages = []
    counts = {
        "signed_up": signed_ids,
        "used_product": used_ids,
        "billed": billed_ids,
        "paid": paid_ids,
    }
    emails_by_id = {
        str(user.get("user_id") or user.get("email")): str(user.get("email") or "")
        for user in cohort
    }
    for spec in JOURNEY_DEFINITIONS:
        members = counts[spec["id"]]
        accounts = sorted(
            email for email in (emails_by_id[user_id] for user_id in members) if email
        )
        stages.append(
            {
                **spec,
                "count": len(members),
                "accounts": accounts,
            }
        )
    signups = stages[0]["count"]
    return {
        "status": "empty" if signups == 0 else "ok",
        "note": (
            "Each stage is a subset of the stage before it."
            if signups
            else "No real customers signed up in this window."
        ),
        "stages": stages,
        "activation_pct": round(stages[2]["count"] / signups * 100, 1) if signups else None,
        "paid_pct": round(stages[3]["count"] / signups * 100, 1) if signups else None,
    }


def segments(
    real_users: list[dict[str, Any]],
    real_keys: list[str],
    paying_keys: list[str],
    since: float,
    until: float,
) -> dict[str, Any]:
    """Host, renter, paying, and product. Raises if a supporting read fails."""
    host_keys: set[str] = set()
    renter_keys: set[str] = set()
    product_keys: dict[str, set[str]] = {product: set() for product in _PRODUCTS}
    if real_keys:
        with _connection() as conn:
            for row in conn.execute(
                """SELECT owner_id, payload->>'owner' AS payload_owner
                     FROM hosts
                    WHERE owner_id = ANY(%s)
                       OR payload->>'owner' = ANY(%s)
                       OR payload->>'owner_id' = ANY(%s)""",
                (real_keys, real_keys, real_keys),
            ).fetchall():
                for value in (row["owner_id"], row["payload_owner"]):
                    if value:
                        host_keys.add(str(value))
            for row in conn.execute(
                """SELECT owner_id AS owner FROM jobs WHERE owner_id = ANY(%s)
                    UNION
                   SELECT owner FROM usage_meters WHERE owner = ANY(%s)
                    UNION
                   SELECT customer_id FROM billing_cycles WHERE customer_id = ANY(%s)
                    UNION
                   SELECT owner_id FROM serverless_endpoints
                    WHERE deleted_at = 0 AND owner_id = ANY(%s)
                    UNION
                   SELECT owner_id FROM volumes
                    WHERE status <> 'deleted' AND owner_id = ANY(%s)""",
                (real_keys, real_keys, real_keys, real_keys, real_keys),
            ).fetchall():
                renter_keys.add(str(row["owner"]))
            for row in conn.execute(
                """SELECT m.owner AS owner,
                          CASE
                            WHEN j.spec->>'job_type' = 'serverless_worker' THEN 'serverless'
                            WHEN COALESCE(m.pricing_mode, 'on_demand') LIKE 'reserved%%' THEN 'reserved'
                            WHEN COALESCE(m.pricing_mode, 'on_demand') = 'spot' THEN 'spot'
                            ELSE 'on_demand'
                          END AS product
                     FROM usage_meters m
                     LEFT JOIN jobs j ON j.job_id = m.job_id
                    WHERE m.completed_at >= %s AND m.completed_at < %s
                      AND COALESCE(m.total_cost_micros, 0) > 0
                      AND m.owner = ANY(%s)
                    UNION
                   SELECT b.customer_id,
                          CASE
                            WHEN b.resource_type LIKE 'serverless%%' THEN 'serverless'
                            WHEN b.resource_type IN ('volume', 'storage') THEN 'storage'
                            WHEN COALESCE(b.pricing_mode, 'on_demand') LIKE 'reserved%%' THEN 'reserved'
                            WHEN COALESCE(b.pricing_mode, 'on_demand') = 'spot' THEN 'spot'
                            ELSE 'on_demand'
                          END
                     FROM billing_cycles b
                    WHERE b.status = 'charged'
                      AND b.period_start >= %s AND b.period_start < %s
                      AND b.customer_id = ANY(%s)""",
                (since, until, real_keys, since, until, real_keys),
            ).fetchall():
                product = str(row["product"])
                if product in product_keys:
                    product_keys[product].add(str(row["owner"]))

    paying = set(paying_keys)
    buckets = {
        "both": [],
        "host_only": [],
        "renter_only": [],
        "neither": [],
        "paying": [],
        "not_paying": [],
    }
    for user in real_users:
        keys = set(owner_keys(user))
        email = str(user.get("email") or "")
        is_host = bool(keys & host_keys)
        is_renter = bool(keys & renter_keys)
        if is_host and is_renter:
            buckets["both"].append(email)
        elif is_host:
            buckets["host_only"].append(email)
        elif is_renter:
            buckets["renter_only"].append(email)
        else:
            buckets["neither"].append(email)
        if keys & paying:
            buckets["paying"].append(email)
        else:
            buckets["not_paying"].append(email)

    def bucket(bucket_id: str, label: str, definition: str) -> dict[str, Any]:
        accounts = sorted(email for email in buckets[bucket_id] if email)
        return {
            "id": bucket_id,
            "label": label,
            "definition": definition,
            "customers": len(accounts),
            "accounts": accounts,
        }

    product_segments = []
    for product in _PRODUCTS:
        accounts = sorted(
            {
                str(user.get("email") or "")
                for user in real_users
                if set(owner_keys(user)) & product_keys[product] and user.get("email")
            }
        )
        product_segments.append(
            {
                "id": product,
                "label": product.replace("_", " "),
                "definition": f"Real customers charged for {product.replace('_', ' ')} in this window.",
                "customers": len(accounts),
                "accounts": accounts,
            }
        )
    return {
        "status": "empty" if not real_users else "ok",
        "note": (
            "Host and renter describe the account as it is now. Paying and product "
            "use the selected window."
        ),
        "role": [
            bucket("both", "Host and renter", "Owns a host and has rented or been billed."),
            bucket("host_only", "Host only", "Owns a host and has not rented."),
            bucket("renter_only", "Renter only", "Has rented or been billed and owns no host."),
            bucket("neither", "Neither yet", "A real customer with no host and no rental."),
        ],
        "paying": [
            bucket("paying", "Paying", "Charged usage in this window is above zero."),
            bucket("not_paying", "Not paying", "No charged usage in this window."),
        ],
        "product": product_segments,
    }


def geography(real_users: list[dict[str, Any]]) -> dict[str, Any]:
    """Where the accounts say they are. Not where their hosts ran."""
    grouped: dict[tuple[str, str], list[str]] = {}
    for user in real_users:
        place = customer_place(user.get("country"), user.get("province"))
        grouped.setdefault(place, []).append(str(user.get("email") or ""))
    places = [
        {
            "country": country,
            "region": region,
            "label": f"{country}, {region}",
            "customers": len([email for email in emails if email]),
            "accounts": sorted(email for email in emails if email),
        }
        for (country, region), emails in sorted(grouped.items(), key=lambda item: -len(item[1]))
    ]
    return {
        "status": "empty" if not places else "ok",
        "note": "Account country and region. An unresolved place is Unknown.",
        "places": places,
    }


def adoption(
    real_user_ids: list[str], real_keys: list[str], since: float, until: float
) -> dict[str, Any]:
    """Worker, CLI, API, and MCP use already stored. No install history is invented."""
    return {
        "worker": _adoption_surface(
            "worker",
            "Hosts owned by real customers with an agent observation or a live agent token in this window.",
            lambda: _worker_accounts(real_keys, since, until),
        ),
        "cli": _adoption_surface(
            "cli",
            "Real customers with a CLI session or CLI refresh token created in this window.",
            lambda: _client_accounts(
                real_user_ids,
                since,
                until,
                ("xcelsior-cli",),
                "cli-skill-connect%",
            ),
        ),
        "api": _adoption_surface(
            "api",
            "Real customers whose API key was used in this window.",
            lambda: _api_accounts(real_user_ids, since, until),
        ),
        "mcp": _adoption_surface(
            "mcp",
            "Real customers with an MCP or connector session created in this window.",
            lambda: _mcp_accounts(real_user_ids, since, until),
        ),
        "history": "unknown",
        "note": ADOPTION_HISTORY_NOTE,
    }


def marketplace_settlement(real_keys: list[str], since: float, until: float) -> dict[str, Any]:
    """Provider settlement. This is not charged usage and not a product-mix sum."""
    with _connection() as conn:
        row = conn.execute(
            """SELECT COALESCE(SUM(p.amount_micros), 0)::bigint AS gross,
                      COALESCE(SUM(p.provider_payout_micros), 0)::bigint AS payout,
                      COALESCE(SUM(p.platform_fee_micros), 0)::bigint AS margin,
                      COUNT(*) AS payouts
                 FROM payout_ledger p
                 LEFT JOIN jobs j ON j.job_id = p.job_id
                WHERE p.created_at >= %s AND p.created_at < %s
                  AND (j.owner_id IS NULL OR j.owner_id = '' OR j.owner_id = ANY(%s))""",
            (since, until, real_keys or [""]),
        ).fetchone()
    gross = int(row["gross"] or 0) if row else 0
    payout = int(row["payout"] or 0) if row else 0
    margin = int(row["margin"] or 0) if row else 0
    payouts = int(row["payouts"] or 0) if row else 0
    if payouts == 0 and gross == 0:
        status = "empty"
    else:
        status = "ok"
    return {
        "status": status,
        "definition": (
            "Platform fee on settled marketplace jobs for real customers, plus "
            "settlements whose job has no owner. Not charged usage, and not the "
            "sum of on-demand, spot, reserved, serverless, and storage."
        ),
        "gross_cad": micros_to_cad(gross),
        "provider_payout_cad": micros_to_cad(payout),
        "platform_margin_cad": micros_to_cad(margin),
        "margin_pct": round(margin / gross * 100, 1) if gross else None,
        "payouts": payouts,
        "gross_micros": gross,
    }


def change_pct(current: int, previous: int) -> float | None:
    """Percent change. No previous amount is not a 100% increase."""
    if previous == 0:
        return None
    return round((current - previous) / previous * 100, 1)


def arpu(charged_micros: int, paying_customers: int) -> dict[str, Any]:
    """Charged usage divided by the paying customers in the same window."""
    if paying_customers <= 0:
        return {
            "status": "empty",
            "definition": "Charged usage in this window divided by real customers who were charged.",
            "denominator": "paying_customers_in_window",
            "denominator_count": 0,
            "note": "No paying customers in this window.",
        }
    cad = micros_to_cad(charged_micros) / paying_customers
    return {
        "status": "ok",
        "cad": cad,
        "definition": "Charged usage in this window divided by real customers who were charged.",
        "denominator": "paying_customers_in_window",
        "denominator_count": paying_customers,
        "note": "",
    }


def paying_customer_count(real_users: list[dict[str, Any]], paying_keys: list[str]) -> int:
    paying = set(paying_keys)
    return sum(1 for user in real_users if set(owner_keys(user)) & paying)


def users_in_window(
    users: list[dict[str, Any]], since: float, until: float
) -> list[dict[str, Any]]:
    return [
        user
        for user in users
        if isinstance(user.get("created_at"), (int, float))
        and since <= float(user["created_at"]) < until
    ]


def signups(real_users: list[dict[str, Any]], since: float, until: float) -> dict[str, Any]:
    """Real customer accounts created in the window."""
    from datetime import datetime, timezone

    cohort = users_in_window(real_users, since, until)
    daily: dict[str, int] = {}
    for user in cohort:
        day = datetime.fromtimestamp(float(user["created_at"]), tz=timezone.utc).strftime(
            "%Y-%m-%d"
        )
        daily[day] = daily.get(day, 0) + 1
    count = len(cohort)
    return {
        "status": "empty" if count == 0 else "ok",
        "count": count,
        "definition": "Real customer accounts created in this window.",
        "note": "" if count else "No real customers signed up in this window.",
        "daily": [{"date": day, "signups": n} for day, n in sorted(daily.items())],
        "accounts": sorted(str(user.get("email") or "") for user in cohort if user.get("email")),
    }


def with_previous(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """Attach the previous window. Zero there is not a 100% increase."""
    if current.get("status") == "unavailable":
        return current
    attached = dict(current)
    if previous.get("status") == "unavailable" or "micros" not in previous:
        attached["previous"] = unavailable(
            str(previous.get("note") or "The previous window could not be read.")
        )
        return attached
    current_micros = int(current.get("micros") or 0)
    previous_micros = int(previous.get("micros") or 0)
    note = ""
    if previous_micros == 0:
        note = "The previous window has no amount, so there is no percent change."
    attached["previous"] = {
        "status": previous.get("status"),
        "micros": previous_micros,
        "cad": previous.get("cad", 0.0),
        "billed_jobs": previous.get("billed_jobs"),
        "change_pct": change_pct(current_micros, previous_micros),
        "note": note,
        "top_customers": list(previous.get("top_customers") or []),
    }
    return attached


def customers_by_spend(
    real_users: list[dict[str, Any]], owner_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge owner-key rows onto real customer emails."""
    index: dict[str, dict[str, Any]] = {}
    for user in real_users:
        for key in owner_keys(user):
            index.setdefault(key, user)
    merged: dict[str, dict[str, Any]] = {}
    for row in owner_rows:
        user = index.get(str(row.get("owner") or ""))
        if user is None or not user.get("email"):
            continue
        email = str(user["email"])
        slot = merged.setdefault(
            email,
            {
                "email": email,
                "micros": 0,
                "jobs": 0,
                "country": user.get("country"),
                "province": user.get("province"),
            },
        )
        slot["micros"] += int(row.get("micros") or 0)
        slot["jobs"] += int(row.get("jobs") or 0)
    ranked = sorted(merged.values(), key=lambda item: -int(item["micros"]))
    customers = []
    for slot in ranked:
        country, region = customer_place(slot["country"], slot["province"])
        customers.append(
            {
                "email": slot["email"],
                "micros": int(slot["micros"]),
                "total_spend": micros_to_cad(int(slot["micros"])),
                "billed_jobs": int(slot["jobs"]),
                "country": country,
                "region": region,
                "label": f"{country}, {region}",
            }
        )
    return customers


def weekly_from_daily(daily: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bucket charged-usage days into ISO weeks. Same micros, not a second query."""
    from datetime import datetime, timezone

    weeks: dict[str, dict[str, float]] = {}
    for row in daily:
        try:
            stamp = datetime.strptime(str(row["date"]), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        week = stamp.strftime("%G-W%V")
        slot = weeks.setdefault(week, {"micros": 0, "jobs": 0, "gpu_seconds": 0.0})
        slot["micros"] += int(row.get("micros") or 0)
        slot["jobs"] += int(row.get("jobs") or 0)
        slot["gpu_seconds"] += float(row.get("gpu_seconds") or 0)
    return [
        {
            "week": week,
            "micros": int(slot["micros"]),
            "revenue": micros_to_cad(int(slot["micros"])),
            "jobs": int(slot["jobs"]),
            "gpu_hours": round(slot["gpu_seconds"] / 3600, 1),
        }
        for week, slot in sorted(weeks.items())
    ]


def spot_share(by_product: list[dict[str, Any]]) -> dict[str, Any]:
    """Spot's share of charged usage. No usage is empty, not 0%."""
    definition = "Spot charged usage divided by all charged usage in this window."
    spot = 0
    total = 0
    for row in by_product:
        micros = int(row.get("micros") or 0)
        total += micros
        if row.get("product") == "spot":
            spot += micros
    if total <= 0:
        return {
            "status": "empty",
            "definition": definition,
            "note": "No charged usage in this window.",
        }
    return {
        "status": "ok",
        "definition": definition,
        "pct": round(spot / total * 100, 1),
        "note": "",
    }


def wallet_balances() -> dict[str, float]:
    """Wallet balances by customer id. Raises on failure."""
    with _connection() as conn:
        rows = conn.execute("SELECT customer_id, balance_micros FROM wallets").fetchall()
    return {str(row["customer_id"]): micros_to_cad(row["balance_micros"] or 0) for row in rows}


def provider_earnings(real_keys: list[str], since: float, until: float) -> list[dict[str, Any]]:
    """Provider settlement for real-customer jobs, plus jobs with no owner. Raises."""
    with _connection() as conn:
        rows = conn.execute(
            """SELECT p.provider_id AS provider_id,
                      COALESCE(SUM(p.provider_payout_micros), 0)::bigint AS micros,
                      COUNT(DISTINCT p.job_id) AS jobs
                 FROM payout_ledger p
                 LEFT JOIN jobs j ON j.job_id = p.job_id
                WHERE p.created_at >= %s AND p.created_at < %s
                  AND (j.owner_id IS NULL OR j.owner_id = '' OR j.owner_id = ANY(%s))
                GROUP BY p.provider_id
                ORDER BY micros DESC
                LIMIT 10""",
            (since, until, real_keys or [""]),
        ).fetchall()
    return [
        {
            "provider_id": row["provider_id"],
            "micros": int(row["micros"] or 0),
            "earnings": micros_to_cad(int(row["micros"] or 0)),
            "jobs": int(row["jobs"] or 0),
        }
        for row in rows
        if row["provider_id"]
    ]


_SERVERLESS_DEFINITION = (
    "Serverless billing cycles for real customers in this window. Cycles that "
    "already have a usage meter are already inside charged usage, and unmetered "
    "cycles are inside charged usage too, so this is a comparison, not a second "
    "total. Token cost is not extra revenue and is not added to marketplace margin."
)
_SIZE_BANDS = ["≤9B", "10–34B", "35–80B", "80B+ / MoE"]


def serverless_detail(real_keys: list[str], since: float, until: float) -> dict[str, Any]:
    """Serverless cycles and the model-size comparison. Raises on failure."""
    if not real_keys:
        return {
            "status": "empty",
            "definition": _SERVERLESS_DEFINITION,
            "revenue_cad": 0.0,
            "revenue_micros": 0,
            "token_revenue_cad": 0.0,
            "gpu_seconds": 0,
            "gpu_hours": 0.0,
            "billed_cycles": 0,
            "by_model_size": [],
            "note": "No real customers.",
        }
    with _connection() as conn:
        rows = conn.execute(
            """SELECT COALESCE(model_ref, '') AS model_ref,
                      COALESCE(resource_type, '') AS resource_type,
                      COALESCE(amount_micros, 0)::bigint AS amount_micros,
                      COALESCE(token_cost_micros, 0)::bigint AS token_micros,
                      COALESCE(duration_seconds, 0) AS gpu_seconds
                 FROM billing_cycles
                WHERE period_start >= %s AND period_start < %s
                  AND status = 'charged'
                  AND resource_type LIKE 'serverless%%'
                  AND customer_id = ANY(%s)""",
            (since, until, real_keys),
        ).fetchall()
    from serverless.metering import infer_model_params_b

    amount = 0
    tokens = 0
    seconds = 0
    bands: dict[str, dict[str, int]] = {}
    for row in rows:
        amount += int(row["amount_micros"] or 0)
        tokens += int(row["token_micros"] or 0)
        seconds += int(row["gpu_seconds"] or 0)
        if row["resource_type"] != "serverless_gpu" or not str(row["model_ref"]).strip():
            continue
        params_b = infer_model_params_b(row["model_ref"])
        if params_b is None:
            label = "unknown"
        elif params_b <= 9.0:
            label = _SIZE_BANDS[0]
        elif params_b <= 34.0:
            label = _SIZE_BANDS[1]
        elif params_b <= 80.0:
            label = _SIZE_BANDS[2]
        else:
            label = _SIZE_BANDS[3]
        bucket = bands.setdefault(
            label,
            {"gpu_micros": 0, "token_micros": 0, "gpu_seconds": 0, "billed_cycles": 0},
        )
        bucket["gpu_micros"] += int(row["amount_micros"] or 0)
        bucket["token_micros"] += int(row["token_micros"] or 0)
        bucket["gpu_seconds"] += int(row["gpu_seconds"] or 0)
        bucket["billed_cycles"] += 1
    by_model_size = [
        {
            "band": label,
            "gpu_revenue_cad": micros_to_cad(bands[label]["gpu_micros"]),
            "token_revenue_cad": micros_to_cad(bands[label]["token_micros"]),
            "gpu_seconds": bands[label]["gpu_seconds"],
            "billed_cycles": bands[label]["billed_cycles"],
        }
        for label in _SIZE_BANDS + ["unknown"]
        if label in bands
    ]
    cycles = len(rows)
    return {
        "status": "empty" if cycles == 0 else "ok",
        "definition": _SERVERLESS_DEFINITION,
        "revenue_cad": micros_to_cad(amount),
        "revenue_micros": amount,
        "token_revenue_cad": micros_to_cad(tokens),
        "gpu_seconds": seconds,
        "gpu_hours": round(seconds / 3600, 1),
        "billed_cycles": cycles,
        "by_model_size": by_model_size,
        "note": "" if cycles else "No charged serverless cycles for real customers in this window.",
    }


def fleet_liquidity(real_keys: list[str], since: float, until: float) -> dict[str, Any]:
    """Jobs that got a host. Ownerless jobs count. Test-account jobs do not. Raises."""
    definition = (
        "Fleet supply: submitted jobs that were assigned a host. Jobs with no owner "
        "are included. Jobs owned by a synthetic-monitor or demo account are not. "
        "This is not a customer count."
    )
    with _connection() as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS requested,
                      COUNT(*) FILTER (WHERE host_id IS NOT NULL AND host_id <> '') AS fulfilled
                 FROM jobs
                WHERE submitted_at >= %s AND submitted_at < %s
                  AND (owner_id IS NULL OR owner_id = '' OR owner_id = ANY(%s))""",
            (since, until, real_keys or [""]),
        ).fetchone()
    requested = int(row["requested"] or 0) if row else 0
    fulfilled = int(row["fulfilled"] or 0) if row else 0
    if requested == 0:
        return {
            "status": "empty",
            "definition": definition,
            "requested": 0,
            "fulfilled": 0,
            "liquidity_pct": None,
            "note": "No fleet jobs in this window.",
        }
    return {
        "status": "ok",
        "definition": definition,
        "requested": requested,
        "fulfilled": fulfilled,
        "liquidity_pct": round(fulfilled / requested * 100, 1),
        "note": "",
    }


def _worker_accounts(real_keys: list[str], since: float, until: float) -> int:
    if not real_keys:
        return 0
    with _connection() as conn:
        row = conn.execute(
            """SELECT COUNT(DISTINCT h.host_id) AS n
                 FROM hosts h
                WHERE (h.owner_id = ANY(%s)
                       OR h.payload->>'owner' = ANY(%s)
                       OR h.payload->>'owner_id' = ANY(%s))
                  AND (
                        EXISTS (
                          SELECT 1 FROM host_observations o
                           WHERE o.host_id = h.host_id
                             AND o.received_at >= to_timestamp(%s)
                             AND o.received_at < to_timestamp(%s)
                             AND COALESCE(o.agent_version, '') <> ''
                        )
                        OR EXISTS (
                          SELECT 1 FROM host_agent_tokens t
                           WHERE t.host_id = h.host_id
                             AND t.last_used_at >= to_timestamp(%s)
                             AND t.last_used_at < to_timestamp(%s)
                        )
                  )""",
            (real_keys, real_keys, real_keys, since, until, since, until),
        ).fetchone()
    return int(row["n"] or 0) if row else 0


def _client_accounts(
    real_user_ids: list[str],
    since: float,
    until: float,
    client_ids: tuple[str, ...],
    name_like: str,
) -> int:
    if not real_user_ids:
        return 0
    with _connection() as conn:
        row = conn.execute(
            """SELECT COUNT(DISTINCT user_id) AS n FROM (
                    SELECT s.user_id
                      FROM sessions s
                     WHERE s.created_at >= %s AND s.created_at < %s
                       AND s.user_id = ANY(%s)
                       AND (
                            s.client_id = ANY(%s)
                            OR s.client_id IN (
                                SELECT client_id FROM oauth_clients
                                 WHERE client_name LIKE %s
                            )
                       )
                    UNION
                    SELECT t.user_id
                      FROM oauth_refresh_tokens t
                     WHERE t.created_at >= %s AND t.created_at < %s
                       AND t.user_id = ANY(%s)
                       AND (
                            t.client_id = ANY(%s)
                            OR t.client_id IN (
                                SELECT client_id FROM oauth_clients
                                 WHERE client_name LIKE %s
                            )
                       )
               ) AS accounts""",
            (
                since,
                until,
                real_user_ids,
                list(client_ids),
                name_like,
                since,
                until,
                real_user_ids,
                list(client_ids),
                name_like,
            ),
        ).fetchone()
    return int(row["n"] or 0) if row else 0


def _mcp_accounts(real_user_ids: list[str], since: float, until: float) -> int:
    if not real_user_ids:
        return 0
    with _connection() as conn:
        row = conn.execute(
            """SELECT COUNT(DISTINCT user_id) AS n FROM (
                    SELECT s.user_id
                      FROM sessions s
                     WHERE s.created_at >= %s AND s.created_at < %s
                       AND s.user_id = ANY(%s)
                       AND s.client_id IN (
                            SELECT client_id FROM oauth_clients
                             WHERE client_id = 'xcelsior-connector'
                                OR registration_source IN ('connector', 'dcr', 'cimd')
                                OR client_name LIKE 'mcp-quick-connect%%'
                                OR COALESCE(resource_audience, '') LIKE '%%/mcp%%'
                       )
                    UNION
                    SELECT s.user_id
                      FROM sessions s
                     WHERE s.created_at >= %s AND s.created_at < %s
                       AND s.user_id = ANY(%s)
                       AND s.client_id = 'xcelsior-connector'
               ) AS accounts""",
            (since, until, real_user_ids, since, until, real_user_ids),
        ).fetchone()
    return int(row["n"] or 0) if row else 0


def _api_accounts(real_user_ids: list[str], since: float, until: float) -> int:
    if not real_user_ids:
        return 0
    with _connection() as conn:
        row = conn.execute(
            """SELECT COUNT(DISTINCT user_id) AS n
                 FROM api_keys
                WHERE last_used >= %s AND last_used < %s
                  AND user_id = ANY(%s)""",
            (since, until, real_user_ids),
        ).fetchone()
    return int(row["n"] or 0) if row else 0


def _adoption_surface(surface_id: str, definition: str, read: Any) -> dict[str, Any]:
    try:
        count = int(read())
    except Exception:
        return unavailable(f"{surface_id} use could not be read.") | {
            "id": surface_id,
            "definition": definition,
            "history": "unknown",
        }
    return {
        "status": "empty" if count == 0 else "ok",
        "id": surface_id,
        "accounts": count,
        "definition": definition,
        "history": "unknown",
        "note": ADOPTION_HISTORY_NOTE,
    }


def _mark(bucket: set[str], cohort_keys: dict[str, dict[str, Any]], owner: Any) -> None:
    user = cohort_keys.get(str(owner or ""))
    if user is not None:
        bucket.add(str(user.get("user_id") or user.get("email")))


def _add_paid(
    paid: dict[str, int],
    cohort_keys: dict[str, dict[str, Any]],
    owner: Any,
    micros: int,
) -> None:
    user = cohort_keys.get(str(owner or ""))
    if user is None:
        return
    user_id = str(user.get("user_id") or user.get("email"))
    paid[user_id] = paid.get(user_id, 0) + micros


def _job_token(job_id: Any) -> str:
    token = str(job_id or "").strip()
    return token


def _accumulate(bucket: dict[Any, dict[str, Any]], key: Any, micros: int, job_id: str) -> None:
    slot = bucket.setdefault(key, {"micros": 0, "jobs": 0, "_ids": set()})
    slot["micros"] = int(slot["micros"]) + micros
    seen: set[str] = slot["_ids"]
    if job_id and job_id not in seen:
        seen.add(job_id)
        slot["jobs"] = int(slot["jobs"]) + 1


def _product_rows(products: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for product in _PRODUCTS:
        slot = products.get(product) or {"micros": 0, "jobs": 0}
        rows.append(
            {
                "product": product,
                "label": product.replace("_", " "),
                "micros": int(slot["micros"]),
                "revenue": micros_to_cad(int(slot["micros"])),
                "jobs": int(slot["jobs"]),
            }
        )
    return rows


def _ranked_rows(bucket: dict[Any, dict[str, Any]], key_name: str) -> list[dict[str, Any]]:
    ranked = sorted(bucket.items(), key=lambda item: -int(item[1]["micros"]))
    rows = []
    for key, slot in ranked:
        if not key:
            continue
        rows.append(
            {
                key_name: key if not isinstance(key, tuple) else key,
                "micros": int(slot["micros"]),
                "revenue": micros_to_cad(int(slot["micros"])),
                "jobs": int(slot["jobs"]),
            }
        )
    return rows


def connect():
    """A read that rolls back, so a failed statement does not poison the next one."""
    return _connection()


@contextmanager
def _connection():
    from psycopg.rows import dict_row

    from db import _get_pg_pool

    pool = _get_pg_pool()
    with pool.connection() as conn:
        previous = conn.row_factory
        conn.row_factory = dict_row
        try:
            yield conn
        finally:
            conn.rollback()
            conn.row_factory = previous
