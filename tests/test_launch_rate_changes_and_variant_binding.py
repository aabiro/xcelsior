"""Rate changes are refused at every funding lookup, and plans bind GPU variants."""

from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException


def _price_book(monkeypatch, rates):
    import rate_quote

    calls = []

    def gpu_rate(model, mode, **kwargs):
        calls.append((model, mode, kwargs))
        amount = rates[len(calls) - 1]
        return {
            "gpu_model": model,
            "vram_gb": 80,
            "form_factor": "sxm",
            "high_frequency": False,
            "gpu_type_id": 123,
            "tier": "standard",
            "price_book_version": 1,
            "unit_amount_micros": amount,
            "rate_per_gpu_cad": amount / 1_000_000,
        }

    monkeypatch.setattr(rate_quote, "gpu_rate", gpu_rate)
    return calls


def _billing(monkeypatch):
    import billing

    class Billing:
        estimate_launch_hold_cad = billing.BillingEngine.estimate_launch_hold_cad

        def get_wallet(self, _customer_id):
            return {"status": "active", "available_cad": 10}

        def create_wallet_hold(self, *args, **kwargs):
            pytest.fail("a rate increase must not create a wallet hold")

    monkeypatch.setattr(billing, "get_billing_engine", lambda: Billing())


@pytest.mark.parametrize("increase_at", [2, 3], ids=["spend-cap", "wallet-hold"])
def test_direct_launch_refuses_a_rate_increase_during_each_preflight(monkeypatch, increase_at):
    import abuse_policy
    from routes import instances

    calls = _price_book(monkeypatch, [490_000] * (increase_at - 1) + [550_000])
    _billing(monkeypatch)
    user = {"user_id": "test-user", "customer_id": "test-user", "role": "user"}
    monkeypatch.setattr(instances, "_require_auth", lambda request: user)
    monkeypatch.setattr(instances, "_require_scope", lambda *args: None)
    monkeypatch.setattr(instances, "_require_team_instance_write", lambda *args: None)
    monkeypatch.setattr(instances, "_launch_plan_required", lambda user: False)
    monkeypatch.setattr(instances, "_effective_billing_customer_id", lambda user: "test-user")
    monkeypatch.setattr(abuse_policy, "account_suspended", lambda user: False)
    monkeypatch.setattr(
        instances,
        "submit_job",
        lambda *args, **kwargs: pytest.fail("a rate increase must not submit a job"),
    )
    job = instances.JobIn(
        name="rate-change", gpu_model="A100", vram_needed_gb=80, max_runtime_minutes=60
    )

    with pytest.raises(HTTPException) as exc:
        instances.api_submit_instance(job, MagicMock())

    assert exc.value.status_code == 409
    assert exc.value.detail["error"]["code"] == "rate_above_max"
    assert exc.value.detail["error"]["rate_micros"] == 550_000
    assert exc.value.detail["error"]["max_rate_micros"] == 490_000
    assert len(calls) == increase_at
    assert all(call[2]["gpu_type_id"] == 123 for call in calls[1:])


def test_plan_pricing_refuses_an_increase_between_its_two_book_reads(monkeypatch):
    from control_plane.launch import service

    calls = _price_book(monkeypatch, [490_000, 550_000])
    _billing(monkeypatch)
    priced, refusal = service._price_request(
        {"name": "variant", "gpu_model": "A100", "interactive": True, "vram_needed_gb": 80},
        runway_hours=1,
    )

    assert priced is None
    assert refusal["problems"][0]["code"] == "rate_above_max"
    assert refusal["problems"][0]["rate_micros"] == 550_000
    assert len(calls) == 2
    assert calls[0][2]["min_vram_gb"] == 80
    assert calls[1][2]["gpu_type_id"] == 123


def test_approved_interactive_variant_reaches_scheduler_submission(monkeypatch):
    import scheduler
    from control_plane.launch import service
    from control_plane.launch.canonicalize import canonicalize, spec_hash

    calls = _price_book(monkeypatch, [490_000, 490_000])
    _billing(monkeypatch)
    simulated = {}

    def simulate(spec):
        simulated.update(spec)
        return {}

    monkeypatch.setattr(service, "simulate_placement", simulate)
    submitted = {}

    def submit_job(*args, **kwargs):
        submitted.update(kwargs)
        submitted["vram_needed_gb"] = args[1]
        return {"job_id": kwargs["job_id"]}

    monkeypatch.setattr(scheduler, "submit_job", submit_job)
    priced, refusal = service._price_request(
        {"name": "variant", "gpu_model": "A100", "interactive": True, "vram_needed_gb": 80},
        runway_hours=1,
    )

    assert refusal is None
    spec = priced.spec
    assert spec["gpu_type_id"] == 123
    assert spec["vram_needed_gb"] == 0
    assert "service_tier_quote" not in spec
    assert simulated["service_tier_quote"]["gpu_type_id"] == 123
    assert simulated["service_tier_quote"]["vram_gb"] == 80
    assert canonicalize(spec) == spec
    assert priced.spec_hash == spec_hash(spec)
    assert calls[0][2]["min_vram_gb"] == 80
    assert calls[1][2]["gpu_type_id"] == 123

    service._submit_from_spec(spec, job_id="job-test", owner="test-user")
    assert submitted["gpu_type_id"] == 123
    assert submitted["vram_needed_gb"] == 0
    assert submitted["admitted_launch_spec"] == spec
