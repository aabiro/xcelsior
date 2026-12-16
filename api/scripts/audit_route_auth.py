#!/usr/bin/env python3
"""Scan route modules for handlers missing auth guards.

Heuristic: flag @router.(get|post|put|patch|delete) defs whose body does not
reference a known guard helper within the first 40 lines of the handler.

Usage:
  python scripts/audit_route_auth.py
  python scripts/audit_route_auth.py --strict        # exit 1 if any findings
  python scripts/audit_route_auth.py --critical      # admin-only infra handlers
  python scripts/audit_route_auth.py --critical --strict
  python scripts/audit_route_auth.py --guarded       # handlers that act on a named account
  python scripts/audit_route_auth.py --guarded --strict
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
ROUTES_DIR = PROJECT / "routes"

GUARD_NAMES = frozenset(
    {
        "_require_auth",
        "_require_admin",
        "_require_platform_worker",
        "_require_worker_status_update",
        "_require_customer_access",
        "_require_provider_access",
        "_require_user_grant",
        "_require_agent_auth",
        "_require_scope",
        "_require_write_access",
        "_require_entity_event_access",
        "_require_inference_job_access",
        "_get_current_user",
        "_check_job_access",
        "_check_terminal_access",
        "_authorize_instance_mutation",
        "_is_platform_admin",
    }
)

# Public-by-design (health probes, OAuth metadata, marketing data)
ALLOWLIST = frozenset(
    {
        "api_health",
        "api_healthz",
        "api_ready",
        "api_liveness",
        "oauth_authorization_server_metadata",
        "api_gpu_available",
        "api_image_templates",
        "api_trust_tiers",
        "api_sla_targets",
        "api_get_pubkey",
        "oauth_verify_page",
        "oauth_verify_device",
        "api_auth_register",
        "api_auth_login",
        "api_auth_oauth_initiate",
        "api_auth_oauth_callback",
        "api_auth_password_reset",
        "api_auth_password_reset_confirm",
        "api_auth_verify_email",
        "api_auth_resend_verification",
        "api_accept_team_invite",
    }
)

# Handlers that must never be reachable without admin auth.
CRITICAL_ADMIN_HANDLERS = frozenset(
    {
        ("routes/health.py", "api_generate_token"),
        ("routes/health.py", "api_nfs_config"),
        ("routes/health.py", "api_build_image"),
        ("routes/health.py", "api_list_builds"),
        ("routes/health.py", "api_generate_dockerfile"),
    }
)

ADMIN_GUARD_NAMES = frozenset({"_require_admin"})

#: Handlers that act on an account the caller names: a ``customer_id``,
#: ``provider_id`` or ``host_id`` taken from the request. Each one has to call a
#: guard that checks the caller may act on that account, or anyone could read
#: or change someone else's. ``--guarded --strict`` (run by CI) fails when one
#: of them stops calling a guard, or when an entry names a handler that no
#: longer exists, so a rename cannot quietly drop a route from the check. Add a
#: handler here when it takes an account id from the request.
GUARDED_ROUTE_HANDLERS: frozenset[tuple[str, str]] = frozenset(
    {
        # A customer's wallet, usage and invoices.
        ("routes/billing.py", "api_get_wallet"),
        ("routes/billing.py", "api_deposit"),
        ("routes/billing.py", "api_claim_free_credits"),
        ("routes/billing.py", "api_free_credits_status"),
        ("routes/billing.py", "api_wallet_history"),
        ("routes/billing.py", "api_wallet_depletion"),
        ("routes/billing.py", "api_usage_summary"),
        ("routes/billing.py", "api_generate_invoice"),
        ("routes/billing.py", "api_list_invoices"),
        ("routes/billing.py", "api_download_invoice"),
        ("routes/billing.py", "api_usage_analytics"),
        ("routes/billing.py", "api_billing_pending_verification"),
        ("routes/compliance.py", "api_provider_gst_threshold"),
        # A provider's balance, payout settings and withdrawals.
        ("routes/payouts.py", "api_provider_balance"),
        ("routes/payouts.py", "api_provider_payout_settings"),
        ("routes/payouts.py", "api_provider_withdraw"),
        ("routes/payouts.py", "api_provider_cancel_withdrawal"),
        ("routes/payouts.py", "api_provider_withdrawal_statement"),
        ("routes/providers.py", "api_get_provider"),
        ("routes/providers.py", "api_abandon_onboarding"),
        ("routes/providers.py", "api_resume_onboarding"),
        ("routes/providers.py", "api_upload_incorporation"),
        ("routes/providers.py", "api_provider_earnings"),
        ("routes/providers.py", "api_provider_account_session"),
        ("routes/providers.py", "api_provider_payout"),
        ("routes/providers.py", "api_provider_paypal_status"),
        ("routes/providers.py", "api_provider_paypal_onboard"),
        ("routes/providers.py", "api_provider_paypal_refresh"),
        ("routes/providers.py", "api_provider_paypal_disconnect"),
        ("routes/providers.py", "api_provider_stripe_disconnect"),
        ("routes/wise.py", "api_provider_wise_status"),
        ("routes/wise.py", "api_provider_wise_set_recipient"),
        ("routes/wise.py", "api_provider_wise_disconnect"),
        # A host's record and the writes its owner makes to it.
        ("routes/hosts.py", "api_get_host"),
        ("routes/hosts.py", "api_update_host_location"),
        ("routes/hosts.py", "api_update_host_availability"),
        ("routes/hosts.py", "api_host_maintenance"),
        ("routes/hosts.py", "api_enroll_host"),
        ("routes/hosts.py", "api_drain_host"),
        ("routes/hosts.py", "api_undrain_host"),
        ("routes/hosts.py", "api_remove_host"),
        ("routes/host_admission.py", "api_create_compatibility_session"),
        ("routes/host_admission.py", "api_record_provider_evidence"),
        ("routes/host_admission.py", "api_admission_status"),
        ("routes/marketplace.py", "api_unlist_rig"),
        ("routes/verification.py", "api_verify_host"),
        ("routes/verification.py", "api_verification_status"),
        ("routes/sla.py", "api_sla_status"),
        ("routes/sla.py", "api_sla_violations"),
        # What the worker agent on one host fetches.
        ("routes/agent.py", "api_agent_work"),
        ("routes/agent.py", "api_agent_commands_drain"),
        ("routes/agent.py", "api_get_telemetry"),
        ("routes/agent.py", "api_agent_network_download"),
        ("routes/agent_v2.py", "api_v2_negotiate"),
    }
)


def _handler_body_text(lines: list[str], node: ast.FunctionDef, max_lines: int = 40) -> str:
    start = node.lineno - 1
    end = min(len(lines), start + max_lines)
    return "\n".join(lines[start:end])


def audit_file(
    path: Path,
    *,
    critical_only: bool,
    guarded_only: bool,
    seen: set[tuple[str, str]] | None = None,
) -> list[dict]:
    source = path.read_text()
    tree = ast.parse(source)
    lines = source.splitlines()
    rel = str(path.relative_to(PROJECT))
    findings: list[dict] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name in ALLOWLIST:
            continue
        if critical_only and (rel, node.name) not in CRITICAL_ADMIN_HANDLERS:
            continue
        if guarded_only and (rel, node.name) not in GUARDED_ROUTE_HANDLERS:
            continue
        if not any(
            isinstance(d, ast.Call)
            and isinstance(getattr(d.func, "attr", None), str)
            and d.func.attr in ("get", "post", "put", "patch", "delete")
            for d in node.decorator_list
            if isinstance(d, ast.Call)
        ):
            continue
        if seen is not None:
            seen.add((rel, node.name))
        body_text = _handler_body_text(lines, node)
        if critical_only:
            if any(g in body_text for g in ADMIN_GUARD_NAMES):
                continue
        elif guarded_only:
            if any(g in body_text for g in GUARD_NAMES):
                continue
        elif any(g in body_text for g in GUARD_NAMES):
            continue
        findings.append(
            {
                "file": rel,
                "handler": node.name,
                "line": node.lineno,
            }
        )
    return findings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--critical",
        action="store_true",
        help="Only check high-risk infrastructure handlers that require admin",
    )
    parser.add_argument(
        "--guarded",
        action="store_true",
        help="Only check handlers that act on an account the caller names",
    )
    args = parser.parse_args()

    all_findings: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for path in sorted(ROUTES_DIR.glob("*.py")):
        if path.name.startswith("_"):
            continue
        all_findings.extend(
            audit_file(path, critical_only=args.critical, guarded_only=args.guarded, seen=seen)
        )
    listed = (
        CRITICAL_ADMIN_HANDLERS
        if args.critical
        else GUARDED_ROUTE_HANDLERS if args.guarded else frozenset()
    )
    if (args.critical or args.guarded) and not listed:
        all_findings.append({"error": "the list of handlers to check is empty"})
    for rel, name in sorted(listed - seen):
        all_findings.append({"file": rel, "handler": name, "error": "no such route handler"})

    if not all_findings:
        print('{"ok": true, "findings": []}')
        return 0

    print(json.dumps({"ok": False, "findings": all_findings}, indent=2))
    return 1 if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
