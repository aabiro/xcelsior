"""A name the billing cutover deleted never comes back into the code.

The pricing engine replaces the old billing model by clean cutover: each phase
deletes what it replaces, and nothing old runs beside anything new. Each list
below is the names one deletion removed. A tracked file that names one again
fails the build, so a revert, a stale branch or a copied snippet cannot bring
the old behaviour back quietly.

Migrations keep their history (they created the old tables and dropped them,
and their README records each one), and changelogs record what shipped, so
none of them is searched.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: Not searched: history that has to keep the old names.
EXEMPT = (
    ":!api/migrations/versions/**",
    ":!api/migrations/README.md",
    ":!CHANGELOG.md",
    ":!**/CHANGELOG.md",
    ":!tests/test_names_the_cutover_deleted_stay_deleted.py",
    # Proves 214 drops the compute catalog tables and its downgrade restores them.
    ":!tests/test_stripe_holds_no_compute_rate.py",
    # Proves 220 switches the retired per-job settlement task off.
    ":!tests/test_migration_220_carries_host_money_into_the_ledger.py",
)

#: One list per deletion. Each holds identifiers that cannot appear innocently.
DELETED: dict[str, tuple[str, ...]] = {
    "spot in the apps (Phase 8)": (
        "fetchSpotPricesV2",
        "fetchSpotFloorSuggestion",
        "fetchSpotFeatureStatus",
        "fetchHostSpotPreview",
        "updateHostSpotSettings",
        "SpotRatePreview",
        "SpotPriceRow",
        "SpotPricePoint",
        "HostSpotSettingsPayload",
        "InstancePricingModeBadge",
        "resolveInstancePricingMode",
        "components/instances/pricing-mode-badge",
        "onPreempted",
        "dash.instances.preempted_",
        "dash.instances.spot_rate_locked",
        "dash.instances.stopped_because.preempted",
        "home.feat_spot_",
        "home.cmp_spot",
        "features.spot_",
        "Spot Reclaimed",
    ),
    "the take read from the environment (the take in the pricing config, migration 221)": (
        "platform_cut_bps()",
        "host_share_bps()",
        "import platform_cut_bps",
        "_DEFAULT_CUT",
        "record_payout",
        "price_book.current_settings",
        "def current_settings",
    ),
    "intro window and per-level cuts (Phase 6)": (
        "intro_window",
        "provider_intro_windows",
        "PROVIDER_INTRO_FEE_DAYS",
        "_provider_intro_fee_status",
        "intro_fee",
        "introFeeDays",
        "keepStartPct",
        "keepTopPct",
        "TIER_CUT_BPS",
        "cut_bps_for",
        "base_cut_bps",
        "current_cuts",
        "cut_schedule",
        "settlement_cut_bps",
        "charge_cuts",
        "split_charges",
        "_platform_cut_for_host",
        "keeps_bps",
        "keep_share",
        "you_keep",
        "payout_twice_weekly",
    ),
    "service tiers and old Reserved terms (Phases 7 and 8)": (
        "service_tier_pricing",
        "APPROVED_PRICE_FACTORS",
        "fund_tier_submission",
        "validate_tier_snapshot",
        "refresh_pending_tier_funding",
        "TierPricingUnavailable",
        "TierFundingRequired",
        "priority_multiplier",
        "QUEUE_BIDS_ENABLED",
        "QUEUE_BID_CENTS",
        "queue_bid_unit_prices",
        "gpu_exclusive_addon_prices",
        "gpu_exclusive_price_rows",
        "RESERVED_TIERS",
        "RESERVED_PRICING_TIERS",
        "RESERVED_DISCOUNTS",
        "ReservedCommitmentRequest",
        "record_reservation",
        "expire_reservations",
        "get_reserved_rate",
        "commitment_pricing_mode",
        "early_termination_fee",
        "TIER_PRICING_PREMIUM",
        "pricing_premium_pct",
    ),
    "spot (Phase 8)": (
        "PreemptionWaiting",
        "SCHEDULER_PREEMPTION",
        "SPOT_PRICES_FILE",
        "SPOT_PRIORITY",
        "SPOT_SENSITIVITY",
        "SPOT_THRESHOLD",
        "SpotAdmissionRejected",
        "XCELSIOR_SPOT_ENABLED",
        "_v2_preemption_signal",
        "compute_live_spot_quote",
        "compute_spot_price",
        "host_accepts_spot_job",
        "identify_preemptible_jobs",
        "migrate_job",
        "migrate_to_cheapest",
        "migration_executor",
        "preemption_cycle",
        "remediate_unhealthy_host",
        "spot_admission",
        "spot_feature_status",
        "spot_global_enabled",
        "spot_interrupted",
        "spot_metrics",
        "spot_multiplier",
        "spot_preemption_live",
        "spot_spend_cad",
    ),
    "cutover leftovers": (
        "marketplace_bill",
        "/marketplace/bill",
        "platform_cut_source",
        "_listed_platform_cut",
        "_fee_split_micros",
        "_infer_platform_fees_from_payout",
        "_sync_marketplace_listing",
        "default_platform_cut_pct",
        "total_platform_fees",
        "reserveCommitment",
        "listReservedPlans",
        "_SOLD_PRICING_MODES",
        "sync_stripe_service_tiers",
        "_acquire_exclusive_gpu",
        "_release_exclusive_gpu",
        "_connection_refused_before_request",
        "EXCLUSIVE_GPU_LOCK_TIMEOUT_S",
        "GPU_LOCK_PATH",
        "TOWER_SERVERLESS_URL",
        "op_gpu_tenants",
        "gpu_tenants",
    ),
    "host ask and reserved pricing mode": (
        "JOB_PRICING_MODES",
        "allowed=LAUNCH_PRICING_MODES",
        "rig.price_per_hour",
        '"price_per_hour": price_per_hour',
        "listing['price_per_hour']",
        "l['price_per_hour']",
        'l.get("price_per_hour")',
        'o.get("price_per_hour", 0)',
        "listing.price_per_hour ??",
        '"--price",',
    ),
    "automatic resume leftovers": (
        "resume_from",
        "job_is_resumable",
        "job_has_checkpoint",
        "enrich_job_resumable",
        "docker_checkpoint_local",
        "host_supports_checkpoint",
        "host_checkpoint_class",
        "XCELSIOR_CHECKPOINT_TTL_SEC",
        "XCELSIOR_CHECKPOINT_DIR",
        "cold_restart",
    ),
    "reserved stubs": (
        "api_reserve_commitment",
        "api_reserved_plans",
        "RESERVED_NOT_ON_SALE",
    ),
    "host cost and offer ask": (
        "get_gpu_rate_per_hour",
        "_get_gpu_cost_per_hour",
        "get_effective_rate",
        "XCELSIOR_COST_PER_HOUR",
        "default_rate_cad_per_hour",
        "min_rate_cad_per_hour",
        "max_rate_cad_per_hour",
        "standard_tier",
        "avg_price_per_hour",
        '"ask_cents_per_hour"',
        "ask_cents_per_hour=",
        "ask_cents_per_hour:",
        "MIN(ask_cents_per_hour)",
        "--rate 0.16",
    ),
    "invented rates": (
        "DEFAULT_PRICE_CENTS",
        "_snapshot_rate(",
        "0.20 * n",
        "rate_source = host.get",
        "_handle_checkout_completed",
    ),
    "connect sample tables and placement premium": (
        '"connect_accounts"',
        '"connect_products"',
        '"marketplace_sales"',
        "UPDATE connect_accounts",
        "connect_contacts_anonymized",
        "premium_pct",
        "premium_exceeded",
        '"baseline_price"',
        "baseline_price=",
        "baseline_price:",
        "baseline_price_micros,",
    ),
    "attested host premium": (
        "ATTESTED_PREMIUM_MULTIPLIER",
        "premium_rate_multiplier",
    ),
    "host failure requeue": ("test_dead_host_jobs_requeued",),
    "Stripe compute catalog (Phases 3 and 4)": (
        "stripe_compute_prices",
        "stripe_compute_price_immutable",
        '"gpu_pricing"',
        "FROM gpu_pricing",
        "INTO gpu_pricing",
        "UPDATE gpu_pricing",
        "JOIN gpu_pricing",
        "stripe_amount_micros",
        "--import-compute-catalog",
        "import_compute_catalog",
        "CATALOG_MIN_REVISION",
        "BOOTSTRAP_SKIP_CATALOG",
        "XCELSIOR_TEST_SKIP_STRIPE_CATALOG",
        "price_lookup_key",
        "variant_sku",
        "resolve_product_id",
        "_seed_gpu_catalog",
        "RateCardMissing",
        "load_rate_card",
        "export_gpu_hardware_catalog",
    ),
    "per-job settlement and payout_splits as the balance (Phase 6)": (
        "prepare_settlement",
        "claim_settlements",
        "mark_settlement_paid",
        "mark_awaiting_paypal_capture",
        "mark_settlement_retry",
        "SettlementConflict",
        "split_source_micros",
        "refuse_unpayable",
        "split_payout(",
        "settle_queued_payouts",
        "_process_stripe_claim",
        "_stripe_create_transfer",
        "provider_settlement_daily",
        "create_marketplace_order",
        "capture_marketplace_order",
        "marketplace_purchase_unit",
        "seller_payee",
    ),
}

# These identifiers remain only as billing-domain classifications and their
# focused test until the staged 213-to-214 deploy has retired the old release.
TRANSITIONAL_CLASSIFICATIONS = {"stripe_compute_prices", '"gpu_pricing"'}


def _tracked_lines_naming(name: str) -> list[str]:
    out = subprocess.run(
        ["git", "grep", "-nIF", "-e", name, "--", ".", *EXEMPT],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.splitlines()


@pytest.mark.parametrize(
    "scope,name",
    [(scope, name) for scope, names in DELETED.items() for name in names],
)
def test_a_deleted_name_is_named_nowhere(scope: str, name: str) -> None:
    lines = _tracked_lines_naming(name)
    if scope == "Stripe compute catalog (Phases 3 and 4)" and name in TRANSITIONAL_CLASSIFICATIONS:
        transitional = [
            line
            for line in lines
            if line.startswith(("control_plane/db_roles.py:", "tests/test_db_service_roles.py:"))
        ]
        assert any(
            line.startswith("control_plane/db_roles.py:") for line in transitional
        ), f"missing staged billing-domain classification for {name!r}"
        assert (
            lines == transitional
        ), f"{scope}: {name!r} appears outside its transitional classification:\n" + "\n".join(
            lines[:20]
        )
        return
    assert not lines, f"{scope}: {name!r} was deleted by the cutover but is back:\n" + "\n".join(
        lines[:20]
    )


def test_every_list_names_something() -> None:
    for scope, names in DELETED.items():
        assert names, f"{scope} lists no names"
        assert len(set(names)) == len(names), f"{scope} lists a name twice"
