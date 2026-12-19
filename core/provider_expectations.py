# Xcelsior Provider Expectations — single source of truth for what we tell
# providers about scoring, incentives, and reliability.
#
# WHY THIS FILE EXISTS
# --------------------
# We say a lot of things to providers ("stay online X hours a week and you are
# paid more often", "dropping a job costs you a tier"). Those promises live in three
# places at once: the signup email, the public docs (fern/pages/earn.mdx +
# trust.mdx), and the onboarding wizard. If any of them drifts from what
# reputation.py *actually does*, we are lying to the people whose GPUs we depend
# on — the fastest way to lose providers.
#
# So every human-facing number here is DERIVED from the code that decides it:
# the reputation engine's constants (core/reputation.py) for scoring, the take
# in the pricing config in force (core/release_facts.py, from its written copy
# core/take_in_force.json) for what a host keeps, and the host ladder
# (hosts/ladder.py) for how often a host is paid.
# tests/test_provider_expectations.py fails if the code and the messaging
# disagree. Change either and this file (and every surface that reads it)
# updates with it.
#
# DESIGN PRINCIPLE — the incentives cannot bankrupt the platform
# --------------------------------------------------------------
# Every reward a provider unlocks is self-funding:
#   * Every host keeps the same share of every rental from the first one: one
#     take rate for every host, unless the take ladder is switched on in the
#     pricing config, and then a higher ladder level keeps more. Reputation
#     tiers (Bronze to Diamond) never set a share or a price.
#   * The host ladder pays reliable hosting more often and raises its standing.
#   * Higher search boost = more matched, billable hours — allocation, not cash.
# There is no flat cash bonus to subsidize. "Earn more" always means "you became
# more valuable to the network," never "we paid you to show up."

from __future__ import annotations

from reputation import (
    DECAY_GRACE_DAYS,
    MAX_VERIFICATION_POINTS,
    PENALTY_POINTS,
    POINTS_PER_COMPLETED_JOB,
    POINTS_PER_HOSTING_DAY,
    RELIABILITY_WEIGHTS,
    TIER_SEARCH_BOOST,
    TIER_THRESHOLDS,
    PenaltyType,
    ReputationTier,
)

# ── Concrete weekly uptime goals ──────────────────────────────────────
# These are the behavioural targets we ask providers to aim for. They are the
# *messaging* layer — reputation.py rewards continuous availability
# (POINTS_PER_HOSTING_DAY) and measured uptime (RELIABILITY_WEIGHTS["uptime_pct"])
# on a continuous basis; these buckets just give a human a number to hit.
#
# A 24/7 rig is 168 h/week. We deliberately do NOT ask for 24/7 — predictable
# part-time availability is worth more to the network than erratic full-time,
# and asking for the impossible just makes people churn.

_WEEKLY_GOAL_FACTS = [
    {
        "key": "casual",
        "label": "Casual",
        "hours_per_week": 20,
        "plain": "~3 hrs a day, or a weekend rig",
    },
    {
        "key": "reliable",
        "label": "Reliable",
        "hours_per_week": 40,
        "plain": "evenings + weekends, or an always-on desktop overnight",
    },
    {
        "key": "pro",
        "label": "Pro",
        "hours_per_week": 100,
        "plain": "a mostly-on dedicated rig",
    },
]


def weekly_uptime_goals() -> list[dict]:
    """Uptime goals, with each tier's payout days read from the host ladder.

    Every tier keeps the same share, so the goals name what climbing changes:
    how often a host is paid. The words follow ``ladder_table``, the same way
    the welcome email does.
    """
    rows = {row["tier"]: row for row in ladder_table()}
    veteran = rows["veteran"]["payout_plain"]
    top = rows["zenith"]["payout_plain"]
    unlocks = {
        "casual": (
            "Stay listed and outrun activity decay. You keep earning hosting "
            "points instead of bleeding them."
        ),
        "reliable": (
            "A strong reliability multiplier, and the uptime and job record that "
            f"climbs the host ladder: veteran is paid {veteran}."
        ),
        "pro": (
            "The fastest path to elite and zenith on the host ladder, where you "
            f"are paid {top}, and top search placement."
        ),
    }
    return [{**goal, "unlocks": unlocks[goal["key"]]} for goal in _WEEKLY_GOAL_FACTS]


# The single headline number we put in front of a new provider. "Reliable" is the
# recommended default: meaningful to the network, achievable on a home rig.
RECOMMENDED_WEEKLY_HOURS = 40
MINIMUM_WEEKLY_HOURS = _WEEKLY_GOAL_FACTS[0]["hours_per_week"]

# Ordered worst→best for display.
_TIER_ORDER = [
    ReputationTier.NEW_USER,
    ReputationTier.BRONZE,
    ReputationTier.SILVER,
    ReputationTier.GOLD,
    ReputationTier.PLATINUM,
    ReputationTier.DIAMOND,
]

_TIER_LABELS = {
    ReputationTier.NEW_USER: "New",
    ReputationTier.BRONZE: "Bronze",
    ReputationTier.SILVER: "Silver",
    ReputationTier.GOLD: "Gold",
    ReputationTier.PLATINUM: "Platinum",
    ReputationTier.DIAMOND: "Diamond",
}


def tier_reward_table() -> list[dict]:
    """The concrete 'what you get for climbing' table, derived from the real
    reputation constants.

    A reputation tier changes no cut and no price: every host keeps the same
    share (:func:`ladder_table`), so this table does not repeat it.
    """
    rows = []
    for tier in _TIER_ORDER:
        rows.append(
            {
                "tier": tier.value,
                "label": _TIER_LABELS[tier],
                "min_score": TIER_THRESHOLDS[tier],
                "search_boost": TIER_SEARCH_BOOST[tier],
            }
        )
    return rows


_LADDER_LABELS = {
    "operator": "Operator",
    "veteran": "Veteran",
    "elite": "Elite",
    "zenith": "Zenith",
}
_LADDER_ARTICLES = {"operator": "an", "veteran": "a", "elite": "an", "zenith": "a"}
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _payout_plain(days: tuple[int, ...]) -> str:
    if len(days) == 7:
        return "every day"
    if len(days) == 1:
        return f"every {_WEEKDAYS[days[0]]}"
    return " and ".join(f"{_WEEKDAYS[d]}s" for d in days)


def payout_schedule() -> list[dict]:
    """Each tier's label and payout days in words, from ``ladder.PAYOUT_WEEKDAYS``.

    Reads no cut, so a route can describe the schedule when it is imported,
    before the startup check has looked at the configured cut.
    """
    from ladder import PAYOUT_WEEKDAYS, TIER_KEYS

    return [
        {
            "tier": key,
            "label": _LADDER_LABELS[key],
            "payout_plain": _payout_plain(PAYOUT_WEEKDAYS[key]),
        }
        for key in TIER_KEYS
    ]


def ladder_table() -> list[dict]:
    """The host ladder, read from ``hosts/ladder.py``: how often each tier is
    paid and what reaches it. What a host keeps is :func:`host_keep_pct`: the
    same for every host while the take ladder is off, each row's
    ``host_keep_pct`` while it is on."""
    from ladder import CRITERIA, PAYOUT_WEEKDAYS, TIER_KEYS

    rows = []
    for key in TIER_KEYS:
        c = CRITERIA.get(key)
        rows.append(
            {
                "tier": key,
                "label": _LADDER_LABELS[key],
                "payout_days": list(PAYOUT_WEEKDAYS[key]),
                "payout_plain": _payout_plain(PAYOUT_WEEKDAYS[key]),
                "days_hosted": c.days_hosted if c else 0,
                "counted_jobs": c.counted_jobs if c else 0,
                "success_pct": c.success_pct if c else None,
                "uptime_pct": c.uptime_pct if c else None,
                "no_drops_days": c.no_drops_days if c else 0,
            }
        )
    return rows


def _pct(value: float) -> str:
    return f"{value:g}%"


def ladder_terms(row: dict) -> str:
    """What reaches a tier, in words: '30 days hosted, 25 counted jobs, ...'."""
    if not row["days_hosted"]:
        return "your first host is admitted"
    terms = [
        f"{row['days_hosted']:,} days hosted",
        f"{row['counted_jobs']:,} counted jobs",
        f"{_pct(row['success_pct'])} job success",
    ]
    if row["uptime_pct"] is not None:
        terms.append(f"{_pct(row['uptime_pct'])} uptime over 30 days")
    terms.append(f"no dropped job in {row['no_drops_days']} days")
    return ", ".join(terms)


def ladder_markdown_row(row: dict) -> str:
    """One row of the Earn page's ladder table."""
    return f"| {row['label']} | {ladder_terms(row)} | {row['payout_plain']} |"


def _ladder_sentence(row: dict) -> str:
    """'Veteran (30 days hosted, ...) is paid Mondays and Thursdays.'"""
    return f"{row['label']} ({ladder_terms(row)}) is paid {row['payout_plain']}."


def host_share() -> float | None:
    """What every host keeps of every rental, in percent: 80.

    From the take in the pricing config in force (``release_facts``). None
    while the take ladder is on and its levels keep different shares: no one
    figure is every host's then (:func:`host_share_by_level`).
    """
    import release_facts

    try:
        return release_facts.host_keep_pct()
    except release_facts.NoOneTake:
        return None


def host_share_by_level() -> dict[str, float]:
    """What a host keeps of every rental at each ladder level, in percent."""
    import release_facts

    return release_facts.host_keep_pct_by_level()


def host_keep_pct() -> str:
    """What every host keeps of every rental, in words: '80%'.

    The range ('80% to 88%') while the ladder's levels keep different shares.
    """
    share = host_share()
    if share is not None:
        return _pct(share)
    keeps = host_share_by_level()
    return f"{_pct(min(keeps.values()))} to {_pct(max(keeps.values()))}"


def host_keep_sentence() -> str:
    """'Every host keeps 80% of every rental, from the first one.'

    While the ladder's levels keep different shares, each level's instead.
    """
    if host_share() is not None:
        return f"Every host keeps {host_keep_pct()} of every rental, from the first one."
    keeps = host_share_by_level()
    levels = [
        f"{_pct(keeps[key])} as {_LADDER_ARTICLES[key]} {_LADDER_LABELS[key]}" for key in keeps
    ]
    return (
        "What a host keeps of every rental rises with its ladder level: "
        + ", ".join(levels[:-1])
        + f" and {levels[-1]}."
    )


def _ladder_pays() -> str:
    """What moving up the ladder gets a host: paid more often, and with the ladder's
    takes on and different, more of every rental."""
    if host_share() is not None:
        return "Moving up the ladder gets you paid more often and raises your standing on your profile."
    return (
        "Moving up the ladder gets you paid more often, keeps you more of every rental and "
        "raises your standing on your profile."
    )


def ladder_copy() -> str:
    """The ladder in one paragraph, every number read from ``hosts/ladder.py``."""
    from ladder import COUNTED_JOB_MIN_SECONDS, RENTER_SHARE_CAP_PCT

    rows = ladder_table()
    first = rows[0]
    return (
        f"{host_keep_sentence()} {_ladder_pays()} You start as an {first['label']}, paid "
        f"{first['payout_plain']}. "
        + " ".join(_ladder_sentence(r) for r in rows[1:])
        + f" A counted job ran at least {COUNTED_JOB_MIN_SECONDS // 60} minutes, and no "
        f"single renter can be more than {RENTER_SHARE_CAP_PCT}% of them. Payouts are "
        "never made before the money settles."
    )


def demotion_copy() -> str:
    """What costs a tier, from ``ladder.DEMOTION``: dropped jobs and nothing else."""
    from ladder import DEMOTION

    vet_drops, vet_days = DEMOTION["veteran"]
    top_drops, top_days = DEMOTION["elite"]
    jobs = "dropped job" if top_drops == 1 else "dropped jobs"
    return (
        f"{vet_drops} dropped jobs in {vet_days} days take a Veteran back to Operator; "
        f"{top_drops} {jobs} in {top_days} days takes an Elite or Zenith host back to "
        "Veteran. A pause, planned downtime or a hardware failure never costs you a tier."
    )


def reliability_breakdown() -> list[dict]:
    """The reliability multiplier components, as percentages, from the engine."""
    labels = {
        "uptime_pct": "Measured uptime (are you online when you say you are)",
        "job_success_rate": "Job success rate (jobs finished vs. host-side failures)",
        "network_stability": "Network stability (low jitter and packet loss)",
    }
    return [
        {"key": k, "weight_pct": round(v * 100, 1), "label": labels.get(k, k)}
        for k, v in RELIABILITY_WEIGHTS.items()
    ]


def key_penalties() -> list[dict]:
    """The penalties a provider is most likely to trigger, worst first."""
    order = [
        (PenaltyType.SLA_BREACH, "Going offline mid-job / breaking an uptime commitment"),
        (PenaltyType.JOB_FAILURE_HOST, "A job fails because of your machine"),
        (PenaltyType.SECURITY_INCIDENT, "A security incident on your host"),
    ]
    return [{"type": pt.value, "points": PENALTY_POINTS[pt], "plain": plain} for pt, plain in order]


def provider_expectations_summary() -> dict:
    """Structured, machine-readable expectations — safe to expose to the
    frontend/wizard so every surface renders the same, always-current numbers."""
    return {
        "recommended_weekly_hours": RECOMMENDED_WEEKLY_HOURS,
        "minimum_weekly_hours": MINIMUM_WEEKLY_HOURS,
        "weekly_goals": weekly_uptime_goals(),
        "tier_rewards": tier_reward_table(),
        "host_keep_pct": host_share(),
        "host_keep_pct_by_level": host_share_by_level(),
        "host_ladder": ladder_table(),
        "reliability_components": reliability_breakdown(),
        "key_penalties": key_penalties(),
        "hosting_day_points": POINTS_PER_HOSTING_DAY,
        "completed_job_points": POINTS_PER_COMPLETED_JOB,
        "verification_points_max": MAX_VERIFICATION_POINTS,
        "decay_grace_days": DECAY_GRACE_DAYS,
        "uptime_weight_pct": round(RELIABILITY_WEIGHTS["uptime_pct"] * 100, 1),
    }


# ── Human-facing copy (built from the numbers above) ──────────────────


def provider_welcome_paragraphs() -> tuple[str, ...]:
    """The provider welcome email's paragraphs, after the greeting.

    ``account_emails.provider_welcome`` draws each one as its own paragraph,
    so keep each idea as its own string."""
    uptime_weight = round(RELIABILITY_WEIGHTS["uptime_pct"] * 100)
    sla = abs(PENALTY_POINTS[PenaltyType.SLA_BREACH])
    return (
        "Welcome, and thanks for putting your GPU on Xcelsior. Here's exactly "
        "what we expect and exactly how you get paid, straight out, so there are "
        "no surprises.",
        f"The one goal: aim for {RECOMMENDED_WEEKLY_HOURS} online hours a week. "
        "That's the sweet spot. An evenings-and-weekends rig clears it easily, "
        f"and even {MINIMUM_WEEKLY_HOURS} hours a week keeps you listed and "
        "earning. We are not asking you to run 24/7; predictable part-time beats "
        "erratic full-time every time.",
        "How scoring works, in three lines: (1) You earn points for every "
        "completed job and every day you host. (2) Verifying your account and "
        "hardware adds a big one-time boost. (3) Everything is then multiplied by "
        f"your reliability score, and {uptime_weight}% of that is simply whether "
        "you're online when you said you would be.",
        f"What it's worth: the host ladder. {ladder_copy()}",
        "The one thing that hurts everyone: if you disappear in the middle of a "
        "job, that customer's work fails over to someone else. They wait, the "
        "whole network looks less reliable to buyers, and you take a "
        f"-{sla}-point SLA hit plus a drop in your reliability multiplier that "
        f"scales your entire score down. {demotion_copy()} If you need to take "
        "your machine offline, just stop accepting new jobs first.",
        "The full breakdown, every tier and every number, is on the Earn page. "
        "Reply to this email any time; we read every one.",
    )


def provider_welcome_email_text(display_name: str) -> str:
    """The provider welcome as plain text: the greeting, then each paragraph."""
    from email_brand import greeting

    return "\n\n".join((greeting(display_name), *provider_welcome_paragraphs()))


def provider_welcome_notification() -> tuple[str, str]:
    """(title, body) for the in-app inbox notification. Covers providers who sign
    up via OAuth and never get the email."""
    title = "You're a provider now — here's how to earn"
    body = (
        f"Aim for {RECOMMENDED_WEEKLY_HOURS} online hours a week. You earn points "
        "for every job and every day you host, multiplied by how reliable you are "
        "— so staying online when you said you would is what counts. "
        f"{host_keep_sentence()} Moving up the host ladder gets you paid more often "
        "and raises your standing. "
        "The one rule that matters: don't vanish mid-job. If you need to "
        "go offline, stop accepting new jobs first — planned downtime is free, a "
        "dropped job is not. Open the Earn page for the full breakdown."
    )
    return title, body
