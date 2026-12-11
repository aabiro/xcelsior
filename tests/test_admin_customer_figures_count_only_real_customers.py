"""Admin customer, revenue, journey, and adoption figures count only real customers.

A synthetic-monitor account is the preference mark together with a canary
address. The demo account is the demo address. A synthetic mark on an ordinary
address is a real customer. Wallet deposits and admin credits are not revenue.
A failed read is unavailable and has no number.
"""

from __future__ import annotations

import json
import os
import time
import uuid

import pytest
from fastapi.testclient import TestClient
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

os.environ.setdefault("XCELSIOR_ENV", "test")

import admin_investor
from api import app
from db import _get_pg_pool
from demo_account import DEMO_EMAIL
from money import micros_to_cad
from tests._db_helpers import db_now, insert_host_row

client = TestClient(app)

REAL_METER_MICROS = 5_000_000
STORAGE_MICROS = 2_000_000
MARKED_MICROS = 1_000_000
SYNTHETIC_MICROS = 9_000_000
DEMO_MICROS = 8_000_000
DEPOSIT_MICROS = 50_000_000
CREDIT_MICROS = 3_000_000
EXPECTED_MICROS = REAL_METER_MICROS + STORAGE_MICROS + MARKED_MICROS


def _admin_headers() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


def _get(path: str, days: int = 30) -> dict:
    response = client.get(path, params={"days": days}, headers=_admin_headers())
    assert response.status_code == 200, response.text[:500]
    return response.json()


def _money(series: dict) -> int:
    assert series.get("status") != "unavailable", series
    assert "micros" in series, series
    assert series["cad"] == pytest.approx(micros_to_cad(series["micros"]))
    return int(series["micros"])


def _adoption_count(adoption: dict, surface: str) -> int:
    assert surface in adoption, adoption
    assert "apk" not in adoption
    series = adoption[surface]
    assert series.get("status") != "unavailable", series
    assert series.get("history") == "unknown"
    assert "accounts" in series
    return int(series["accounts"])


def _snapshot() -> dict:
    overview = _get("/api/admin/overview")
    revenue = _get("/api/admin/revenue")
    unit = _get("/api/admin/unit-economics")
    users = _get("/api/admin/users")
    return {"overview": overview, "revenue": revenue, "unit": unit, "users": users}


def _insert(conn, now: float) -> dict:
    token = uuid.uuid4().hex
    stamp = now - 60
    real_email = f"invreal{token[:12]}@example.com"
    marked_email = f"invmarked{token[:12]}@example.com"
    synthetic_email = f"synthetic-canary+{token[:20]}@example.com"
    real_customer = f"cust-real-{token[:12]}"
    marked_customer = f"cust-marked-{token[:12]}"
    synthetic_customer = f"cust-syn-{token[:12]}"
    real_user = f"user-real-{token[:12]}"
    marked_user = f"user-marked-{token[:12]}"
    synthetic_user = f"user-syn-{token[:12]}"
    job_id = f"job-real-{token[:12]}"
    host_id = f"host-real-{token[:12]}"
    synthetic_host = f"host-syn-{token[:12]}"
    cycle_id = f"cycle-real-{token[:12]}"
    made = {
        "real_email": real_email,
        "marked_email": marked_email,
        "synthetic_email": synthetic_email,
        "real_customer": real_customer,
        "marked_customer": marked_customer,
        "synthetic_customer": synthetic_customer,
        "real_user": real_user,
        "marked_user": marked_user,
        "synthetic_user": synthetic_user,
        "job_id": job_id,
        "host_ids": [host_id, synthetic_host],
        "meter_ids": [],
        "cycle_id": cycle_id,
        "tx_ids": [f"tx-dep-{token[:12]}", f"tx-cr-{token[:12]}"],
        "session_tokens": [],
        "api_key": f"key-real-{token}",
        "created_demo": False,
        "demo_email": None,
    }

    def add_user(email, user_id, customer_id, country, province, preferences):
        conn.execute(
            """INSERT INTO users (
                   email, user_id, name, password_hash, salt, role, is_admin,
                   customer_id, country, province, created_at, preferences
               ) VALUES (%s, %s, '', 'x', 'y', 'submitter', 0, %s, %s, %s, %s, %s)""",
            (email, user_id, customer_id, country, province, stamp, Jsonb(preferences)),
        )

    add_user(real_email, real_user, real_customer, "CA", "ON", {})
    add_user(marked_email, marked_user, marked_customer, "", "ca-on", {"synthetic": True})
    add_user(
        synthetic_email,
        synthetic_user,
        synthetic_customer,
        "CA",
        "QC",
        {"synthetic": True},
    )

    existing = conn.execute(
        "SELECT user_id, customer_id, email FROM users WHERE lower(email) = lower(%s)",
        (DEMO_EMAIL,),
    ).fetchone()
    if existing is None:
        demo_customer = f"cust-demo-{token[:12]}"
        demo_user = f"user-demo-{token[:12]}"
        add_user(DEMO_EMAIL, demo_user, demo_customer, "CA", "QC", {})
        made["created_demo"] = True
        made["demo_email"] = DEMO_EMAIL
        made["demo_customer"] = demo_customer
        made["demo_user"] = demo_user
    else:
        made["demo_customer"] = existing["customer_id"] or existing["email"]
        made["demo_user"] = existing["user_id"]
        made["demo_email"] = existing["email"]

    # Each host is owned by the account of the customer it is labelled with:
    # hosts.owner_user_id names an account, and the database refuses a host
    # without one (migration 185).
    for host, owner, owner_user in (
        (host_id, real_customer, real_user),
        (synthetic_host, synthetic_customer, synthetic_user),
    ):
        insert_host_row(
            conn,
            host,
            owner_user_id=owner_user,
            registered_at=stamp,
            payload={"owner": owner, "owner_id": owner},
            admission_state="admitted",
            administrative_state="admitted",
            availability_state="ready",
            capabilities={"egress_isolation": True},
            last_observed_at=db_now(),
            owner_id=owner,
        )
        conn.execute(
            """INSERT INTO host_observations (
                   host_id, session_id, inventory_generation, agent_version, received_at
               ) VALUES (%s, %s, 1, '1.2.3', clock_timestamp())""",
            (host, f"sess-{host}"),
        )

    conn.execute(
        """INSERT INTO jobs (
               job_id, status, priority, submitted_at, host_id, payload,
               tenant_id, owner_id, desired_state, phase, effective_priority, queued_at
           ) VALUES (
               %s, 'running', 0, %s, %s, %s::jsonb, %s, %s, 'running', 'running', 0,
               to_timestamp(%s)
           )""",
        (
            job_id,
            stamp,
            host_id,
            json.dumps({"owner": real_customer}),
            real_customer,
            real_customer,
            stamp,
        ),
    )

    def add_meter(owner, micros, country, province, job=None):
        meter_id = f"meter-{uuid.uuid4().hex[:12]}"
        made["meter_ids"].append(meter_id)
        conn.execute(
            """INSERT INTO usage_meters (
                   meter_id, job_id, host_id, owner, started_at, completed_at,
                   duration_sec, gpu_seconds, total_cost_micros, created_at,
                   country, province, pricing_mode, gpu_model
               ) VALUES (%s, %s, %s, %s, %s, %s, 60, 60, %s, %s, %s, %s, 'on_demand', 'RTX 4090')""",
            (
                meter_id,
                job if job is not None else f"job-{meter_id}",
                host_id,
                owner,
                stamp,
                now,
                micros,
                stamp,
                country,
                province,
            ),
        )

    add_meter(real_customer, 3_000_000, "CA", "QC", job_id)
    add_meter(real_customer, 2_000_000, "CA", "QC", job_id)
    add_meter(marked_customer, MARKED_MICROS, "", "")
    add_meter(synthetic_customer, SYNTHETIC_MICROS, "CA", "QC")
    add_meter(made["demo_customer"], DEMO_MICROS, "CA", "QC")

    conn.execute(
        """INSERT INTO billing_cycles (
               cycle_id, job_id, customer_id, host_id, resource_type, period_start,
               period_end, duration_seconds, rate_per_hour, gpu_model, tier,
               amount_micros, status, created_at, pricing_mode
           ) VALUES (
               %s, '', %s, NULL, 'volume', %s, %s, 3600, 1, 'storage', 'volume',
               %s, 'charged', %s, 'on_demand'
           )""",
        (cycle_id, real_customer, stamp, stamp + 3600, STORAGE_MICROS, stamp),
    )
    conn.execute(
        """INSERT INTO wallet_transactions (
               tx_id, customer_id, tx_type, amount_micros, balance_after_micros,
               description, job_id, created_at
           ) VALUES (%s, %s, 'deposit', %s, %s, 'fixture deposit', '', %s)""",
        (made["tx_ids"][0], real_customer, DEPOSIT_MICROS, DEPOSIT_MICROS, stamp),
    )
    conn.execute(
        """INSERT INTO wallet_transactions (
               tx_id, customer_id, tx_type, amount_micros, balance_after_micros,
               description, job_id, created_at
           ) VALUES (%s, %s, 'credit', %s, %s, 'fixture credit', '', %s)""",
        (made["tx_ids"][1], real_customer, CREDIT_MICROS, CREDIT_MICROS, stamp),
    )

    def add_session(user_id, client_id):
        session_token = f"sess-{uuid.uuid4().hex}"
        made["session_tokens"].append(session_token)
        conn.execute(
            """INSERT INTO sessions (
                   token, user_id, created_at, expires_at, ip_address, user_agent,
                   last_active, session_type, client_id
               ) VALUES (%s, %s, %s, %s, '', '', %s, 'legacy', %s)""",
            (session_token, user_id, stamp, stamp + 86400, stamp, client_id),
        )

    add_session(real_user, "xcelsior-cli")
    add_session(real_user, "xcelsior-connector")
    add_session(synthetic_user, "xcelsior-cli")
    conn.execute(
        """INSERT INTO api_keys (key, name, user_id, scope, created_at, last_used)
           VALUES (%s, 'fixture', %s, 'read', %s, %s)""",
        (made["api_key"], real_user, stamp, stamp),
    )
    return made


def _cleanup(conn, made: dict) -> None:
    conn.execute("DELETE FROM host_observations WHERE host_id = ANY(%s)", (made["host_ids"],))
    conn.execute("DELETE FROM sessions WHERE token = ANY(%s)", (made["session_tokens"],))
    conn.execute("DELETE FROM api_keys WHERE key = %s", (made["api_key"],))
    conn.execute("DELETE FROM usage_meters WHERE meter_id = ANY(%s)", (made["meter_ids"],))
    conn.execute("DELETE FROM billing_cycles WHERE cycle_id = %s", (made["cycle_id"],))
    conn.execute("DELETE FROM wallet_transactions WHERE tx_id = ANY(%s)", (made["tx_ids"],))
    conn.execute("DELETE FROM jobs WHERE job_id = %s", (made["job_id"],))
    conn.execute("DELETE FROM hosts WHERE host_id = ANY(%s)", (made["host_ids"],))
    emails = [made["real_email"], made["marked_email"], made["synthetic_email"]]
    if made["created_demo"] and made["demo_email"]:
        emails.append(made["demo_email"])
    conn.execute("DELETE FROM users WHERE email = ANY(%s)", (emails,))


def _user(body: dict, email: str) -> dict:
    for user in body["users"]:
        if user["email"] == email:
            return user
    raise AssertionError(f"{email} missing from the directory")


def _bucket(segments: dict, group: str, bucket_id: str) -> dict:
    for item in segments[group]:
        if item["id"] == bucket_id:
            return item
    raise AssertionError(f"{group}/{bucket_id} missing")


def _place_micros(revenue: dict, country: str, region: str) -> int:
    block = revenue["by_host_location"]
    assert block.get("status") != "unavailable", block
    for place in block.get("places") or []:
        assert place["region"] != "ca-on"
        assert "ca-on" not in str(place["label"]).lower()
        if place["country"] == country and place["region"] == region:
            return int(place["micros"])
    return 0


def _product_micros(usage: dict, product: str) -> int:
    for row in usage.get("by_product") or []:
        if row["product"] == product:
            return int(row["micros"])
    return 0


@pytest.fixture
def known_customers():
    before = _snapshot()
    made = None
    with _get_pg_pool().connection() as conn:
        conn.row_factory = dict_row
        try:
            made = _insert(conn, time.time())
            conn.commit()
            yield {"before": before, "made": made}
        finally:
            if made is not None:
                _cleanup(conn, made)
                conn.commit()


def test_admin_customer_revenue_journey_and_adoption_count_only_real_customers(known_customers):
    before = known_customers["before"]
    made = known_customers["made"]
    after = _snapshot()

    for side in ("overview", "revenue", "unit"):
        assert (
            _money(after[side]["charged_usage"]) - _money(before[side]["charged_usage"])
            == EXPECTED_MICROS
        )
        assert after[side]["charged_usage"]["definition"] == admin_investor.CHARGED_USAGE_DEFINITION
        previous = after[side]["charged_usage"]["previous"]
        assert previous.get("status") != "unavailable", previous
        assert (
            int(previous["micros"]) - int(before[side]["charged_usage"]["previous"]["micros"]) == 0
        )
        if int(previous["micros"]) == 0:
            assert previous["change_pct"] is None
    assert (
        after["overview"]["charged_usage"]["micros"]
        == after["revenue"]["charged_usage"]["micros"]
        == after["unit"]["charged_usage"]["micros"]
    )

    overview = after["overview"]
    assert "gpu_utilization" not in overview["kpis"]
    assert "job_failure_rate" in overview["kpis"]
    assert overview["kpis"]["job_failure_rate"] is None or isinstance(
        overview["kpis"]["job_failure_rate"], (int, float)
    )
    assert "apk" not in overview["series"]["adoption"]
    assert overview["series"]["adoption"]["history"] == "unknown"

    deposits = overview["series"]["deposits"]
    credits = overview["series"]["credits"]
    assert _money(deposits) - _money(before["overview"]["series"]["deposits"]) == DEPOSIT_MICROS
    assert _money(credits) - _money(before["overview"]["series"]["credits"]) == CREDIT_MICROS
    assert (
        "not revenue" in deposits["definition"].lower() or "not revenue" in deposits["note"].lower()
    )
    assert "not" in credits["definition"].lower()

    usage = overview["charged_usage"]
    assert (
        _product_micros(usage, "on_demand")
        - _product_micros(before["overview"]["charged_usage"], "on_demand")
        == REAL_METER_MICROS + MARKED_MICROS
    )
    assert (
        _product_micros(usage, "storage")
        - _product_micros(before["overview"]["charged_usage"], "storage")
        == STORAGE_MICROS
    )
    assert (
        sum(
            _product_micros(usage, product)
            for product in ("on_demand", "spot", "reserved", "serverless", "storage")
        )
        == usage["micros"]
    )

    assert (
        _place_micros(after["revenue"], "Canada", "Quebec")
        - _place_micros(before["revenue"], "Canada", "Quebec")
        == REAL_METER_MICROS
    )

    signups = overview["series"]["signups"]
    assert signups["count"] - before["overview"]["series"]["signups"]["count"] == 2
    assert made["real_email"] in signups["accounts"]
    assert made["marked_email"] in signups["accounts"]
    assert made["synthetic_email"] not in signups["accounts"]
    if made["demo_email"]:
        assert made["demo_email"] not in signups["accounts"]

    arpu = overview["series"]["arpu"]
    assert arpu["denominator"] == "paying_customers_in_window"
    assert (
        arpu["denominator_count"] - before["overview"]["series"]["arpu"]["denominator_count"] == 2
    )
    assert arpu["status"] == "ok"
    assert arpu["cad"] == pytest.approx(micros_to_cad(usage["micros"]) / arpu["denominator_count"])

    adoption = overview["series"]["adoption"]
    before_adoption = before["overview"]["series"]["adoption"]
    for surface in ("worker", "cli", "api", "mcp"):
        assert _adoption_count(adoption, surface) - _adoption_count(before_adoption, surface) == 1

    users = after["users"]
    assert users["headline"]["real_customers"] - before["users"]["headline"]["real_customers"] == 2
    added_test_accounts = 1 + (1 if made["created_demo"] else 0)
    assert (
        users["headline"]["test_accounts"] - before["users"]["headline"]["test_accounts"]
        == added_test_accounts
    )

    real = _user(users, made["real_email"])
    marked = _user(users, made["marked_email"])
    synthetic = _user(users, made["synthetic_email"])
    demo = _user(users, made["demo_email"])
    assert real["is_test"] is False and real["total_jobs"] == 1
    assert marked["is_test"] is False and marked["total_jobs"] == 1
    assert synthetic["is_test"] is True and synthetic["test_kind"] == "synthetic"
    assert demo["is_test"] is True and demo["test_kind"] == "demo"
    assert real["country_name"] == "Canada" and real["region_name"] == "Ontario"
    assert marked["country_name"] == "Canada" and marked["region_name"] == "Ontario"
    assert "ca-on" not in marked["region_name"].lower()
    for place in users["geography"]["places"]:
        assert place["region"].lower() != "ca-on"
        assert "ca-on" not in place["label"].lower()
        if made["real_email"] in place["accounts"]:
            assert place["country"] == "Canada" and place["region"] == "Ontario"

    segments = users["segments"]
    assert segments["status"] != "unavailable", segments
    assert made["real_email"] in _bucket(segments, "role", "both")["accounts"]
    assert made["marked_email"] in _bucket(segments, "role", "renter_only")["accounts"]
    assert made["real_email"] in _bucket(segments, "paying", "paying")["accounts"]
    assert made["marked_email"] in _bucket(segments, "paying", "paying")["accounts"]
    assert made["synthetic_email"] not in _bucket(segments, "paying", "paying")["accounts"]
    assert made["real_email"] in _bucket(segments, "product", "on_demand")["accounts"]
    assert made["real_email"] in _bucket(segments, "product", "storage")["accounts"]
    assert made["marked_email"] in _bucket(segments, "product", "on_demand")["accounts"]

    journey = after["unit"]["journey"]
    assert journey["status"] != "unavailable", journey
    stages = journey["stages"]
    assert [stage["id"] for stage in stages] == ["signed_up", "used_product", "billed", "paid"]
    counts = [stage["count"] for stage in stages]
    assert counts[0] >= counts[1] >= counts[2] >= counts[3]
    for stage in stages:
        assert stage["definition"]
        assert made["real_email"] in stage["accounts"]
        assert made["marked_email"] in stage["accounts"]
        assert made["synthetic_email"] not in stage["accounts"]
        assert made["demo_email"] not in stage["accounts"]
    assert journey["activation_pct"] == pytest.approx(counts[2] / counts[0] * 100, abs=0.15)

    weekly = after["unit"]["weekly"]
    assert weekly["status"] != "unavailable"
    week_micros = sum(int(row["micros"]) for row in weekly["weeks"])
    assert week_micros == usage["micros"]

    marketplace = after["unit"]["marketplace"]
    assert marketplace.get("status") != "unavailable", marketplace
    assert "not charged usage" in marketplace["definition"].lower()


def test_a_failed_charged_usage_read_is_unavailable_not_zero(monkeypatch):
    def explode(*_args, **_kwargs):
        raise RuntimeError("charged usage unavailable")

    monkeypatch.setattr(admin_investor, "charged_usage", explode)
    overview = _get("/api/admin/overview")
    revenue = _get("/api/admin/revenue")
    unit = _get("/api/admin/unit-economics")
    for body in (overview, revenue, unit):
        series = body["charged_usage"]
        assert series["status"] == "unavailable", series
        assert "micros" not in series
        assert "cad" not in series
        assert 0 not in series.values()
    assert overview["daily_revenue"] is None
    assert "charged_usage_cad" not in overview["kpis"]
    assert revenue["daily"] is None
    assert unit["weekly"]["status"] == "unavailable"
    assert "weeks" not in unit["weekly"]
    assert "micros" not in unit["weekly"]
    assert "job_failure_rate" in overview["kpis"]


_CHARGE_PATHS = ("/api/admin/overview", "/api/admin/revenue", "/api/admin/unit-economics")
CYCLE_WINDOW_MICROS = 1_500_000
METER_LIFETIME_MICROS = 4_000_000
METER_ONLY_MICROS = 2_000_000


def _insert_split_window_charge(conn, now: float) -> dict:
    """A meter that starts before the window, and the charge that lands inside it.

    The cycle-backed meter keeps a lifetime total larger than the cycle. That
    total must not be added on top of the cycle, and it must not fall in the
    earlier window that only contains ``created_at``. The meter with no cycle
    is dated by completion, which is inside the window.
    """
    token = uuid.uuid4().hex[:12]
    email = f"invwindow{token}@example.com"
    user_id = f"user-window-{token}"
    customer_id = f"cust-window-{token}"
    started = now - 10 * 86400
    charged_at = now - 86400
    completed_only = now - 2 * 86400
    cycle_job = f"job-cycle-{token}"
    only_job = f"job-meter-{token}"
    cycle_meter = f"meter-cycle-{token}"
    only_meter = f"meter-only-{token}"
    cycle_id = f"cycle-window-{token}"
    conn.execute(
        """INSERT INTO users (
               email, user_id, name, password_hash, salt, role, is_admin,
               customer_id, country, province, created_at, preferences
           ) VALUES (%s, %s, '', 'x', 'y', 'submitter', 0, %s, 'CA', 'ON', %s, %s)""",
        (email, user_id, customer_id, now, Jsonb({})),
    )
    conn.execute(
        """INSERT INTO usage_meters (
               meter_id, job_id, host_id, owner, started_at, completed_at,
               duration_sec, gpu_seconds, total_cost_micros, created_at,
               country, province, pricing_mode, gpu_model
           ) VALUES (%s, %s, %s, %s, %s, %s, 3600, 3600, %s, %s, 'CA', 'QC', 'on_demand', 'RTX 4090')""",
        (
            cycle_meter,
            cycle_job,
            f"host-window-{token}",
            customer_id,
            started,
            charged_at,
            METER_LIFETIME_MICROS,
            started,
        ),
    )
    conn.execute(
        """INSERT INTO usage_meters (
               meter_id, job_id, host_id, owner, started_at, completed_at,
               duration_sec, gpu_seconds, total_cost_micros, created_at,
               country, province, pricing_mode, gpu_model
           ) VALUES (%s, %s, %s, %s, %s, %s, 60, 60, %s, %s, 'CA', 'QC', 'on_demand', 'RTX 4090')""",
        (
            only_meter,
            only_job,
            f"host-window-{token}",
            customer_id,
            started,
            completed_only,
            METER_ONLY_MICROS,
            started,
        ),
    )
    conn.execute(
        """INSERT INTO billing_cycles (
               cycle_id, job_id, customer_id, host_id, resource_type, period_start,
               period_end, duration_seconds, rate_per_hour, gpu_model, tier,
               amount_micros, status, created_at, pricing_mode
           ) VALUES (
               %s, %s, %s, NULL, 'gpu', %s, %s, 3600, 1, 'RTX 4090', 'on_demand',
               %s, 'charged', %s, 'on_demand'
           )""",
        (cycle_id, cycle_job, customer_id, charged_at, charged_at + 3600, CYCLE_WINDOW_MICROS, now),
    )
    return {
        "email": email,
        "customer_id": customer_id,
        "meter_ids": [cycle_meter, only_meter],
        "cycle_id": cycle_id,
    }


def _owner_micros(usage: dict, owner: str) -> int:
    for row in usage.get("top_customers") or []:
        if row.get("owner") == owner:
            return int(row["micros"])
    return 0


def _cleanup_split_window_charge(conn, made: dict) -> None:
    conn.execute("DELETE FROM billing_cycles WHERE cycle_id = %s", (made["cycle_id"],))
    conn.execute("DELETE FROM usage_meters WHERE meter_id = ANY(%s)", (made["meter_ids"],))
    conn.execute("DELETE FROM users WHERE email = %s", (made["email"],))


def test_a_charge_lands_in_its_window_once_and_not_on_the_meter_insert():
    now = time.time()
    before_7 = {path: _get(path, 7) for path in _CHARGE_PATHS}
    before_30 = {path: _get(path, 30) for path in _CHARGE_PATHS}
    made = None
    with _get_pg_pool().connection() as conn:
        conn.row_factory = dict_row
        try:
            made = _insert_split_window_charge(conn, now)
            conn.commit()
            after_7 = {path: _get(path, 7) for path in _CHARGE_PATHS}
            after_30 = {path: _get(path, 30) for path in _CHARGE_PATHS}
        finally:
            if made is not None:
                _cleanup_split_window_charge(conn, made)
                conn.commit()

    assert made is not None
    expected = CYCLE_WINDOW_MICROS + METER_ONLY_MICROS
    owner = made["customer_id"]
    for path in _CHARGE_PATHS:
        current = after_7[path]["charged_usage"]
        earlier = current["previous"]
        wide = after_30[path]["charged_usage"]
        assert earlier.get("status") != "unavailable", earlier
        assert "top_customers" in earlier
        assert _owner_micros(current, owner) == expected, path
        assert _owner_micros(earlier, owner) == 0, (path, earlier.get("top_customers"))
        assert _owner_micros(wide, owner) == expected, path
        assert _owner_micros(before_7[path]["charged_usage"], owner) == 0
        assert _owner_micros(current, owner) != METER_LIFETIME_MICROS
        assert _owner_micros(wide, owner) != METER_LIFETIME_MICROS + CYCLE_WINDOW_MICROS
        assert (
            _owner_micros(current, owner)
            == _owner_micros(after_7["/api/admin/overview"]["charged_usage"], owner)
            == _owner_micros(after_7["/api/admin/revenue"]["charged_usage"], owner)
            == _owner_micros(after_7["/api/admin/unit-economics"]["charged_usage"], owner)
        )

    quebec = _place_micros(after_7["/api/admin/revenue"], "Canada", "Quebec") - _place_micros(
        before_7["/api/admin/revenue"], "Canada", "Quebec"
    )
    assert quebec == expected, quebec
    assert quebec != METER_ONLY_MICROS
    assert quebec != METER_LIFETIME_MICROS + METER_ONLY_MICROS


def _insert_user(conn, email: str, user_id: str, customer_id: str, now: float) -> None:
    conn.execute(
        """INSERT INTO users (
               email, user_id, name, password_hash, salt, role, is_admin,
               customer_id, country, province, created_at, preferences
           ) VALUES (%s, %s, '', 'x', 'y', 'submitter', 0, %s, 'CA', 'ON', %s, %s)""",
        (email, user_id, customer_id, now, Jsonb({})),
    )


def _insert_activity_cases(conn, now: float) -> dict:
    """Three customers whose insert time and charge time disagree.

    The charged meter was inserted 40 days ago and completed yesterday.
    The idle meter was inserted yesterday and has no charge. The storage
    customer has only a billing cycle, charged yesterday, inserted 40 days ago.
    """
    token = uuid.uuid4().hex[:12]
    day = 86400
    charged_email = f"invact{token}@example.com"
    idle_email = f"invidle{token}@example.com"
    storage_email = f"invstore{token}@example.com"
    charged_customer = f"cust-act-{token}"
    idle_customer = f"cust-idle-{token}"
    storage_customer = f"cust-store-{token}"
    charged_meter = f"meter-act-{token}"
    idle_meter = f"meter-idle-{token}"
    cycle_id = f"cycle-act-{token}"
    _insert_user(conn, charged_email, f"user-act-{token}", charged_customer, now)
    _insert_user(conn, idle_email, f"user-idle-{token}", idle_customer, now)
    _insert_user(conn, storage_email, f"user-store-{token}", storage_customer, now)
    conn.execute(
        """INSERT INTO usage_meters (
               meter_id, job_id, host_id, owner, started_at, completed_at,
               duration_sec, gpu_seconds, total_cost_micros, created_at,
               country, province, pricing_mode, gpu_model
           ) VALUES (%s, %s, NULL, %s, %s, %s, 3600, 3600, %s, %s, 'CA', 'QC', 'on_demand', 'RTX 4090')""",
        (
            charged_meter,
            f"job-act-{token}",
            charged_customer,
            now - 40 * day,
            now - day,
            1_000_000,
            now - 40 * day,
        ),
    )
    conn.execute(
        """INSERT INTO usage_meters (
               meter_id, job_id, host_id, owner, started_at, completed_at,
               duration_sec, gpu_seconds, total_cost_micros, created_at,
               country, province, pricing_mode, gpu_model
           ) VALUES (%s, %s, NULL, %s, %s, %s, 60, 0, 0, %s, '', '', 'on_demand', '')""",
        (
            idle_meter,
            f"job-idle-{token}",
            idle_customer,
            now - day,
            now - day,
            now - day,
        ),
    )
    conn.execute(
        """INSERT INTO billing_cycles (
               cycle_id, job_id, customer_id, host_id, resource_type, period_start,
               period_end, duration_seconds, rate_per_hour, gpu_model, tier,
               amount_micros, status, created_at, pricing_mode
           ) VALUES (
               %s, %s, %s, NULL, 'volume', %s, %s, 3600, 1, 'storage', 'volume',
               %s, 'charged', %s, 'on_demand'
           )""",
        (
            cycle_id,
            f"job-store-{token}",
            storage_customer,
            now - day,
            now,
            500_000,
            now - 40 * day,
        ),
    )
    return {
        "charged_email": charged_email,
        "idle_email": idle_email,
        "storage_email": storage_email,
        "meter_ids": [charged_meter, idle_meter],
        "cycle_id": cycle_id,
        "emails": [charged_email, idle_email, storage_email],
    }


def _cleanup_activity_cases(conn, made: dict) -> None:
    conn.execute("DELETE FROM billing_cycles WHERE cycle_id = %s", (made["cycle_id"],))
    conn.execute("DELETE FROM usage_meters WHERE meter_id = ANY(%s)", (made["meter_ids"],))
    conn.execute("DELETE FROM users WHERE email = ANY(%s)", (made["emails"],))


def test_recent_billing_follows_the_charge_not_when_the_meter_was_inserted():
    now = time.time()
    made = None
    with _get_pg_pool().connection() as conn:
        conn.row_factory = dict_row
        try:
            made = _insert_activity_cases(conn, now)
            conn.commit()
            users = _get("/api/admin/users")
        finally:
            if made is not None:
                _cleanup_activity_cases(conn, made)
                conn.commit()

    assert made is not None
    charged = _user(users, made["charged_email"])
    idle = _user(users, made["idle_email"])
    storage = _user(users, made["storage_email"])
    assert charged["is_test"] is False and charged["is_active"] is True
    assert charged["total_jobs"] == 1
    assert idle["is_test"] is False and idle["is_active"] is False
    assert idle["total_jobs"] == 0
    assert storage["is_test"] is False and storage["is_active"] is True
    assert storage["total_jobs"] == 1
