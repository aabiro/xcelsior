"""A host registers its machine, never a price: every host of a GPU model shows its published rate.

Xcelsior publishes one rate per GPU model, the same on any host, and the host
keeps 80% of it. A registration, heartbeat or offer that still sends a rate
(an old agent, an old script) has it dropped, the way the API drops any key
it does not take. Nothing a host sends is stored as a price, and what every
reader shows is the published rate.
"""

from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from api import app
from db import _get_pg_pool
from rate_quote import listed_rate_micros
from money import micros_to_cad
from tests.test_hosts_endpoints_coverage import (  # noqa: F401  (fixture)
    _machine_token_for_user,
    user_headers,
)

client = TestClient(app)


def _stored_payload(host_id: str) -> dict:
    with _get_pg_pool().connection() as conn:
        return conn.execute("SELECT payload FROM hosts WHERE host_id=%s", (host_id,)).fetchone()[0]


def test_a_registration_and_a_heartbeat_that_send_a_rate_store_none(user_headers):
    reg = client.post(
        "/api/hosts/register",
        json={
            "hostname": f"no-price-{uuid.uuid4().hex[:6]}",
            "gpu_model": "RTX 4090",
            "vram_gb": 24,
            "cost_per_hour": 0.01,
            "country": "CA",
            "province": "ON",
        },
        headers=user_headers["headers"],
    )
    assert reg.status_code == 200, reg.text
    host_id = reg.json()["host"]["host_id"]
    assert "cost_per_hour" not in _stored_payload(host_id)

    heartbeat = client.put(
        "/host",
        json={
            "host_id": host_id,
            "ip": "192.0.2.50",
            "gpu_model": "RTX 4090",
            "total_vram_gb": 24,
            "free_vram_gb": 24,
            "cost_per_hour": 0.01,
        },
        headers={"Authorization": f"Bearer {_machine_token_for_user(user_headers)}"},
    )
    assert heartbeat.status_code == 200, heartbeat.text
    stored = _stored_payload(host_id)
    assert not {"cost_per_hour", "price_per_hour", "renter_rate_per_hour"} & set(stored)

    published = micros_to_cad(listed_rate_micros("RTX 4090", 24))
    listed = client.get(f"/host/{host_id}", headers=user_headers["headers"]).json()["host"]
    assert listed["cost_per_hour"] == listed["renter_rate_per_hour"] == published


def test_an_offer_takes_no_ask_and_is_shown_at_the_published_rate():
    from routes.marketplace import GPUOfferCreate, _with_listed_price

    assert not [f for f in GPUOfferCreate.model_fields if "cents" in f or "price" in f]
    offers = [{"gpu_model": "RTX 4090", "vram_gb": 24}]
    _with_listed_price(offers)
    assert offers[0]["rate_micros_per_hour"] == listed_rate_micros("RTX 4090", 24)
    assert "price_source" not in offers[0]


def test_migration_208_strips_every_price_key_the_host_writer_refuses():
    """The migration keeps its own copy of the keys; it must name the writer's set."""
    import importlib.util
    from pathlib import Path

    from host_metadata import HOST_PRICE_KEYS

    path = (
        Path(__file__).resolve().parents[1] / "api/migrations/versions/208_a_host_sets_no_price.py"
    )
    spec = importlib.util.spec_from_file_location("migration_208", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert set(module._HOST_PRICE_KEYS) == set(HOST_PRICE_KEYS)
