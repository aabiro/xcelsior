"""A stored platform cut of 0% is 0%. The host keeps the whole charge."""

import scheduler


def test_a_zero_cut_is_not_replaced_by_the_base_cut():
    assert scheduler._listed_platform_cut(0.0, 0.15) == 0.0
    assert scheduler._listed_platform_cut(None, 0.15) == 0.15
    fee, host = scheduler._fee_split_micros(12.5, 0.0)
    assert fee == 0
    assert host == 12_500_000


def test_a_marketplace_job_on_a_zero_cut_pays_the_host_the_whole_charge(monkeypatch):
    job = {
        "job_id": "job-intro",
        "host_id": "host-intro",
        "started_at": 1_000,
        "completed_at": 4_600,
    }
    listing = {
        "host_id": "host-intro",
        "platform_cut": 0.0,
        "platform_cut_source": "manual",
        "total_platform_fees": 0,
        "price_per_hour": 2.0,
        "active": True,
        "total_jobs": 0,
        "total_earned": 0,
    }
    monkeypatch.setattr(scheduler, "load_jobs", lambda: [job])
    monkeypatch.setattr(scheduler, "load_marketplace", lambda: [listing])
    monkeypatch.setattr(scheduler, "save_marketplace", lambda _listings: None)
    monkeypatch.setattr(
        scheduler, "_sync_marketplace_listings", lambda listings, persist=True: listings
    )

    class _Down:
        def _conn(self):
            raise RuntimeError("no allocation")

    import billing
    import marketplace

    monkeypatch.setattr(marketplace, "get_marketplace_engine", lambda: _Down())
    monkeypatch.setattr(billing, "resolve_compute_rate_cad", lambda _job, _host: (2.0, "on_demand"))
    monkeypatch.setattr(
        scheduler, "load_hosts", lambda active_only=False: [{"host_id": "host-intro"}]
    )
    result = scheduler.marketplace_bill("job-intro")
    assert result["platform_fee"] == 0
    assert result["host_payout"] == result["total_cost"]
    assert result["total_cost"] == 2.0
