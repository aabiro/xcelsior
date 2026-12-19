"""Guards the provider-facing messaging against drift from the real engine.

provider_expectations.py is the single source of truth behind the signup email,
the inbox notification, the Earn docs page, and the onboarding wizard. If any
number here stops matching reputation.py, we are making promises to providers the
code doesn't keep — so these tests fail loudly instead.
"""

import os
import tempfile

_tmp_ctx = tempfile.TemporaryDirectory(prefix="xcelsior_provexp_test_")
os.environ.setdefault("XCELSIOR_API_TOKEN", "")
os.environ.setdefault("XCELSIOR_ENV", "test")

import provider_expectations as pe
from reputation import (
    PENALTY_POINTS,
    RELIABILITY_WEIGHTS,
    TIER_SEARCH_BOOST,
    TIER_THRESHOLDS,
    PenaltyType,
    ReputationTier,
)


def test_tier_table_matches_engine_exactly():
    """Every row in the human-facing table must equal the engine constants."""
    rows = {r["tier"]: r for r in pe.tier_reward_table()}
    # All six tiers present.
    assert set(rows) == {t.value for t in ReputationTier}
    for tier in ReputationTier:
        row = rows[tier.value]
        # A tier changes visibility only: no cut and no price of its own.
        assert set(row) == {"tier", "label", "min_score", "search_boost"}
        assert row["min_score"] == TIER_THRESHOLDS[tier]
        assert row["search_boost"] == TIER_SEARCH_BOOST[tier]


def test_a_reputation_tier_states_no_cut_of_its_own():
    """What a host keeps is the ladder's; the reputation table does not repeat it."""
    for row in pe.tier_reward_table():
        assert "keep_pct" not in row and "commission_pct" not in row


def test_reliability_breakdown_sums_to_100_and_matches_weights():
    breakdown = {c["key"]: c["weight_pct"] for c in pe.reliability_breakdown()}
    assert breakdown == {k: round(v * 100, 1) for k, v in RELIABILITY_WEIGHTS.items()}
    assert abs(sum(breakdown.values()) - 100.0) < 1e-6


def test_key_penalties_match_engine_and_are_negative():
    penalties = {p["type"]: p["points"] for p in pe.key_penalties()}
    assert penalties[PenaltyType.SLA_BREACH.value] == PENALTY_POINTS[PenaltyType.SLA_BREACH]
    for pts in penalties.values():
        assert pts < 0


def test_weekly_goals_are_ordered_and_recommended_is_present():
    hours = [g["hours_per_week"] for g in pe.weekly_uptime_goals()]
    assert hours == sorted(hours)  # ascending: casual -> pro
    assert pe.MINIMUM_WEEKLY_HOURS == hours[0]
    assert pe.RECOMMENDED_WEEKLY_HOURS in hours
    # Recommended must be less than a 24/7 week — we never ask for always-on.
    assert pe.RECOMMENDED_WEEKLY_HOURS < 168


def test_ladder_table_is_the_ladder_s_own_numbers():
    """How often each tier is paid and what reaches it; no tier states a share."""
    import ladder

    rows = {r["tier"]: r for r in pe.ladder_table()}
    assert list(rows) == list(ladder.TIER_KEYS)
    for key, row in rows.items():
        assert "keep_pct" not in row and "commission_pct" not in row
        assert row["payout_days"] == list(ladder.PAYOUT_WEEKDAYS[key])
        criteria = ladder.CRITERIA.get(key)
        if criteria is None:
            assert row["days_hosted"] == 0 and row["counted_jobs"] == 0
            continue
        assert row["days_hosted"] == criteria.days_hosted
        assert row["counted_jobs"] == criteria.counted_jobs
        assert row["success_pct"] == criteria.success_pct
        assert row["uptime_pct"] == criteria.uptime_pct
        assert row["no_drops_days"] == criteria.no_drops_days


def test_email_states_the_one_share_and_every_tier_s_terms_from_the_ladder():
    body = pe.provider_welcome_email_text("Dana")
    assert "Dana" in body
    assert f"Every host keeps {pe.host_keep_pct()} of every rental, from the first one." in body
    assert "Moving up the ladder gets you paid more often and raises your standing" in body
    for row in pe.ladder_table():
        assert f"{row['label']}" in body
        assert f"paid {row['payout_plain']}" in body
        if row["counted_jobs"]:
            assert f"{row['counted_jobs']:,} counted jobs" in body
    for other in ("85%", "87%", "90%"):
        assert other not in body
    # The reliability warning must state the real SLA penalty magnitude.
    assert str(abs(PENALTY_POINTS[PenaltyType.SLA_BREACH])) in body
    # It must reference the recommended weekly target.
    assert str(pe.RECOMMENDED_WEEKLY_HOURS) in body


def _take_in_force(monkeypatch, flat: int, ladder_on: bool = False, ladder=None) -> None:
    """Copy quotes the take in force through its written copy; this swaps that copy."""
    import release_facts
    from take_terms import InForceCopy, TakeTerms

    levels = ("operator", "veteran", "elite", "zenith")
    terms = TakeTerms(flat, ladder_on, dict(ladder or dict.fromkeys(levels, flat)))
    monkeypatch.setattr(release_facts, "take_in_force", lambda: InForceCopy(terms, 99))


def test_copy_follows_a_change_to_the_take_in_force(monkeypatch):
    _take_in_force(monkeypatch, 1200)
    body = pe.provider_welcome_email_text("Dana")
    assert "Every host keeps 88% of every rental" in body
    assert "80%" not in body
    assert pe.provider_expectations_summary()["host_keep_pct"] == 88
    rows = {row["tier"]: row for row in pe.ladder_table()}
    goals = {goal["key"]: goal["unlocks"] for goal in pe.weekly_uptime_goals()}
    assert f"paid {rows['veteran']['payout_plain']}" in goals["reliable"]
    assert f"paid {rows['elite']['payout_plain']}" in goals["pro"]


def test_copy_names_each_level_s_share_while_the_ladder_s_takes_differ(monkeypatch):
    ladder = {"operator": 2000, "veteran": 1800, "elite": 1500, "zenith": 1200}
    _take_in_force(monkeypatch, 2000, ladder_on=True, ladder=ladder)
    assert pe.host_share() is None
    assert pe.host_share_by_level() == {"operator": 80, "veteran": 82, "elite": 85, "zenith": 88}
    assert pe.host_keep_pct() == "80% to 88%"
    sentence = (
        "What a host keeps of every rental rises with its ladder level: 80% as an Operator, "
        "82% as a Veteran, 85% as an Elite and 88% as a Zenith."
    )
    assert pe.host_keep_sentence() == sentence
    body = pe.provider_welcome_email_text("Dana")
    assert sentence in body
    assert "keeps you more of every rental" in body
    assert "Every host keeps" not in body
    summary = pe.provider_expectations_summary()
    assert summary["host_keep_pct"] is None
    assert summary["host_keep_pct_by_level"]["zenith"] == 88


def test_no_copy_promises_what_the_code_does_not_do():
    """A reputation tier changes no cut and no price; the ladder is what pays."""
    text = " ".join(
        [
            pe.provider_welcome_email_text("Dana"),
            *pe.provider_welcome_notification(),
            *(g["unlocks"] for g in pe.weekly_uptime_goals()),
        ]
    ).lower()
    for claim in (
        "gold host",
        "diamond",
        "platinum",
        "premium",
        "92%",
        "smaller cut",
        "keep more",
        "fee-free",
        "introductory",
    ):
        assert claim not in text, claim


def test_summary_is_serializable_and_complete():
    import json

    summary = pe.provider_expectations_summary()
    json.dumps(summary)  # must be JSON-safe for any endpoint/frontend use
    for key in (
        "recommended_weekly_hours",
        "weekly_goals",
        "tier_rewards",
        "reliability_components",
        "key_penalties",
        "host_ladder",
        "host_keep_pct",
    ):
        assert key in summary


def test_notification_copy_is_provider_oriented():
    title, body = pe.provider_welcome_notification()
    assert "earn" in title.lower()
    assert str(pe.RECOMMENDED_WEEKLY_HOURS) in body
    assert "mid-job" in body.lower()
