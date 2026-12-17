# Xcelsior Demo Account — IP-gated one-click login for the owner's networks.
#
# WHY THIS EXISTS
# --------------
# Playwright / E2E automation kept dying at the auth gate. This gives a single,
# standing demo admin account whose credentials are revealed only to the owner's
# own addresses (the whitelist below), and which works only from them.
# On the login page, a "Demo account" button appears for those IPs and one click
# fills the email + password so a human — or a browser-automation script — is one
# click from an authenticated session.
#
# SINGLE SOURCE OF TRUTH
# ----------------------
# The credentials and the whitelist live here. The login endpoint
# (GET /api/auth/demo-credentials), the seed script (scripts/seed_demo_account.py),
# and the Playwright helper (frontend/e2e/helpers/demo-auth.ts) all read from here
# (directly or via env) so nothing drifts.
#
# SECURITY POSTURE — read this before widening the whitelist
# ----------------------------------------------------------
# * This is a REAL admin account with a FIXED password, and the default is in
#   public history. The whitelist is what protects it: the account can be used
#   only from a whitelisted address while the kill switch is on (`demo_refused`).
#   - Signing in (password login, social sign-in, MFA completion, email
#     verification, OAuth code and device grants, refresh) from any other
#     address is refused exactly like a wrong password, so the answer does not
#     say the account exists.
#   - A password reset asked for from another address sends nothing and answers
#     like an unknown account; a reset link opened from one reads as invalid.
#   - Every request is checked too: a session, OAuth token or agent key the
#     account already holds stops working from a non-whitelisted address
#     (`_resolve_current_user` in routes/_deps.py), including WebSockets.
#   The account is recognised by its address, so that address cannot be changed.
#   The account exists only where XCELSIOR_DEMO_PASSWORD is set; there is no default.
# * Client IP comes from the ASGI server's trusted-proxy processing, never
#   directly from caller-supplied headers. Restrict FORWARDED_ALLOW_IPS to
#   actual ingress peers (the default loopback matches our nginx deployment).
# * Kill switch: set XCELSIOR_DEMO_ENABLED=0 to make the endpoint 404 and the
#   button disappear everywhere, without removing the account.

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping
from typing import Any

# ── Credentials (overridable by env, but these are the standing defaults) ──────
DEMO_EMAIL = os.environ.get("XCELSIOR_DEMO_EMAIL", "demo@xcelsior.ca").strip().lower()
# The password has no default: the repository is public, so any default is a
# published credential. Without XCELSIOR_DEMO_PASSWORD the demo account is off.
DEMO_PASSWORD = os.environ.get("XCELSIOR_DEMO_PASSWORD", "")
DEMO_NAME = os.environ.get("XCELSIOR_DEMO_NAME", "Demo Account")

# ── Default whitelist — loopback and the tailnet over IPv6 ─────────────────────
# The owner's own machines (their mesh addresses, their LAN) are not defaults:
# the repository is public, so it names no private address. Set them per
# deployment in XCELSIOR_DEMO_IP_WHITELIST_EXTRA, comma-separated (no deploy
# needed to change it). The owner's public IP belongs there too, never here: it
# is dynamic, so it goes stale, and each change locks the owner out *and* leaves
# a reassigned address able to fetch admin credentials for production.
# The Tailscale ULA /48 is the same prefix on every tailnet, so it names nothing.
_DEFAULT_WHITELIST = [
    "fd7a:115c:a1e0::/48",  # tailscale IPv6 (whole tailnet ULA)
    "127.0.0.1/32",  # localhost (local dev + smoke server)
    "::1/128",  # localhost IPv6
]


def _parse_networks(entries: list[str]) -> list:
    nets = []
    for e in entries:
        e = e.strip()
        if not e:
            continue
        try:
            nets.append(ipaddress.ip_network(e, strict=False))
        except ValueError:
            # A bare address (no /prefix) is fine too.
            try:
                nets.append(ipaddress.ip_network(f"{e}/32", strict=False))
            except ValueError:
                continue
    return nets


def whitelist_networks() -> list:
    """Effective whitelist. XCELSIOR_DEMO_IP_WHITELIST (comma-separated CIDRs or
    IPs) REPLACES the defaults when set; XCELSIOR_DEMO_IP_WHITELIST_EXTRA is
    always appended. Both support IPv4/IPv6 with optional /prefix."""
    override = os.environ.get("XCELSIOR_DEMO_IP_WHITELIST", "").strip()
    base = override.split(",") if override else list(_DEFAULT_WHITELIST)
    extra = os.environ.get("XCELSIOR_DEMO_IP_WHITELIST_EXTRA", "").strip()
    if extra:
        base = list(base) + extra.split(",")
    return _parse_networks(base)


def is_ip_whitelisted(ip: str | None) -> bool:
    if not ip:
        return False
    # Strip zone id (fe80::1%eth0) and any surrounding brackets.
    cleaned = ip.strip().strip("[]").split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    # Normalize IPv4-mapped IPv6 (::ffff:192.0.2.5) to plain IPv4.
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    return any(addr in net for net in whitelist_networks())


def is_demo_account(principal: Mapping[str, Any] | None) -> bool:
    """True when ``principal`` (a user row, session or token principal) is the demo account."""
    email = str((principal or {}).get("email") or "").strip().lower()
    return bool(email) and email == DEMO_EMAIL


def demo_refused(principal: Mapping[str, Any] | None, client_ip: str | None) -> bool:
    """True when ``principal`` is the demo account and may not be used from ``client_ip``.

    The account works only while the kill switch is on and only from a
    whitelisted address. ``client_ip`` must come from the ASGI server's
    trusted-proxy processing (``routes._deps._get_real_client_ip``), never a header.
    """
    return is_demo_account(principal) and not (demo_enabled() and is_ip_whitelisted(client_ip))


def demo_enabled() -> bool:
    """Master kill switch: on when a password is set, unless XCELSIOR_DEMO_ENABLED=0."""
    if not DEMO_PASSWORD:
        return False
    return os.environ.get("XCELSIOR_DEMO_ENABLED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
