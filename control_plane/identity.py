"""Worker / agent identity admission (blueprint §19.2, Phase 10).

Production rule: every worker mutation maps to a unique *admitted* host
identity. Shared platform bearer remains a migration path only when the
caller is authenticated and the host_id is a registered, admitted host.

Untrusted inbound identity headers (``X-Worker-*``, ``X-Spiffe-Id``) are
stripped at the edge and never trusted from the public network — only
values set by a private gateway after mTLS/SPIFFE verification are
honored (via ``XCELSIOR_TRUSTED_AGENT_GATEWAY=1``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

# Headers a public client must never be allowed to inject / spoof.
# Includes the gateway marker itself — only a private edge that also
# presents XCELSIOR_AGENT_GATEWAY_SECRET may re-set these.
UNTRUSTED_IDENTITY_HEADERS = (
    "x-worker-host-id",
    "x-worker-spiffe-id",
    "x-worker-provider-id",
    "x-spiffe-id",
    "x-worker-identity",
    "x-forwarded-client-cert",
    "x-xcelsior-agent-gateway",
    "x-xcelsior-gateway-auth",
)

# Shared secret the private agent gateway injects after mTLS. Public clients
# must not know it; without it gateway identity headers are ignored/rejected.
_GATEWAY_AUTH_HEADER = "x-xcelsior-gateway-auth"


@dataclass(frozen=True, slots=True)
class AdmittedWorkerIdentity:
    """Resolved production worker principal."""

    host_id: str
    source: str  # gateway_header | bearer_host | test
    spiffe_id: str | None = None
    provider_id: str | None = None


class IdentityAdmissionError(Exception):
    """Fail-closed identity rejection."""

    def __init__(self, code: str, message: str, *, http_status: int = 403):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


def trusted_gateway_enabled() -> bool:
    return os.environ.get("XCELSIOR_TRUSTED_AGENT_GATEWAY", "").lower() in (
        "1",
        "true",
        "yes",
    )


def agent_gateway_secret() -> str:
    """Shared secret the private agent gateway must present (may be empty)."""
    return (os.environ.get("XCELSIOR_AGENT_GATEWAY_SECRET") or "").strip()


def strip_untrusted_identity_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of headers with public-injectable identity keys removed.

    Call at the API edge before any identity resolution when the request did
    not arrive from a secret-authenticated private agent gateway.
    """
    out: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in UNTRUSTED_IDENTITY_HEADERS:
            continue
        out[key] = value
    return out


def gateway_headers_authenticated(headers: Mapping[str, str]) -> bool:
    """True only when the private gateway shared secret matches.

    A bare ``X-Xcelsior-Agent-Gateway: 1`` is forgeable on public ingress —
    blueprint §19.2 requires identity headers only after private-network
    gateway verification. The secret is that proof.
    """
    secret = agent_gateway_secret()
    if not secret:
        return False
    presented = (headers.get(_GATEWAY_AUTH_HEADER) or "").strip()
    if not presented:
        return False
    # Constant-time compare for the shared secret.
    import hmac

    return hmac.compare_digest(presented, secret)


def spiffe_trust_domain() -> str:
    """The SPIFFE trust domain this control plane accepts identities from."""
    return (os.environ.get("XCELSIOR_SPIFFE_TRUST_DOMAIN") or "xcelsior.ca").strip()


def spiffe_host_component(host_id: str) -> str:
    """Path-safe encoding of a host_id inside a SPIFFE ID.

    Deliberately lossy in the same way on both sides (issuer and
    verifier) so the comparison is exact rather than fuzzy.

    **Per UTF-8 byte, deliberately** — this walks `host_id.encode("utf-8")`,
    not its characters.

    The issuer is `infra/spire/register-host.sh`, which runs
    `LC_ALL=C sed 's/[^A-Za-z0-9_-]/-/g'`, and `sed` in the C locale
    substitutes *bytes*. So `é` (two bytes) becomes `--` there while a
    character-wise pass makes it `-`. `str.isalnum()` is also Unicode-aware,
    which kept characters `sed` replaces outright. Both gaps produce the same
    class of failure: a host registered under one SPIFFE ID and verified
    against another, refused an identity it genuinely holds — surfacing at
    cutover as an authentication fault with every individual piece looking
    correct.

    Byte-wise is the definition that both sides can honour exactly, and a
    SPIFFE ID is a URI where non-ASCII does not belong anyway. Held to it by
    `tests/test_spiffe_host_component_agrees_with_the_issuer.py`, which runs
    both implementations rather than reasoning about them.
    """
    # `b < 128` is required, not decoration: `chr(0xC3)` is `Ã`, which
    # `str.isalnum()` accepts, so a byte-wise pass without it still keeps the
    # lead bytes of multi-byte characters.
    return "".join(
        chr(b) if (b < 128 and chr(b).isalnum()) or chr(b) in "-_" else "-"
        for b in host_id.encode("utf-8")
    )


def spiffe_id_for_host(host_id: str, *, trust_domain: str | None = None) -> str:
    """Canonical SPIFFE ID for an admitted host.

    ``spiffe://<trust-domain>/worker/host/<host-id>`` — this exact shape
    is what ``infra/spire/register-host.sh`` registers and what the
    agent gateway must present. Anything else is not a worker identity.
    """
    domain = (trust_domain or spiffe_trust_domain()).strip()
    return f"spiffe://{domain}/worker/host/{spiffe_host_component(host_id)}"


def spiffe_strict_binding() -> bool:
    """Require a presented SPIFFE ID to match the host exactly.

    Default **on**: a SPIFFE ID that does not resolve to the host it
    claims is worthless as an identity, and accepting one would let any
    workload in the mesh act as any GPU host. Set
    ``XCELSIOR_SPIFFE_STRICT=0`` only while migrating a gateway that
    cannot yet emit SVID-derived headers (for example plain Nginx mTLS,
    which has a certificate DN but no SPIFFE ID).
    """
    raw = (os.environ.get("XCELSIOR_SPIFFE_STRICT") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def parse_worker_spiffe_id(spiffe_id: str) -> str | None:
    """Return the host component of a well-formed worker SPIFFE ID.

    ``None`` when the value is not a worker identity in *this* trust
    domain — including the case that made the previous check useless:
    an ID from an attacker-chosen trust domain that merely contained
    ``/worker/`` somewhere in its path.
    """
    value = (spiffe_id or "").strip()
    prefix = f"spiffe://{spiffe_trust_domain()}/worker/host/"
    if not value.startswith(prefix):
        return None
    host_component = value[len(prefix) :]
    if not host_component or "/" in host_component:
        return None
    return host_component


def spiffe_id_matches_host(spiffe_id: str, host_id: str) -> bool:
    """True only when ``spiffe_id`` is this trust domain's ID for ``host_id``."""
    component = parse_worker_spiffe_id(spiffe_id)
    return component is not None and component == spiffe_host_component(host_id)


def resolve_gateway_identity(
    headers: Mapping[str, str],
    *,
    required_host_id: str | None = None,
) -> AdmittedWorkerIdentity | None:
    """If trusted gateway mode is on, map gateway-set headers to an identity.

    Returns None when gateway mode is off (caller falls through to bearer).
    Raises IdentityAdmissionError when gateway mode is on but:
      - gateway secret is not configured (misconfig fail-closed),
      - request lacks matching gateway auth secret (public spoof rejected),
      - host/SPIFFE headers are missing/mismatched.
    """
    if not trusted_gateway_enabled():
        return None

    # Fail closed if operators enabled gateway mode without a secret —
    # otherwise any client could set X-Xcelsior-Agent-Gateway: 1.
    if not agent_gateway_secret():
        raise IdentityAdmissionError(
            "gateway_secret_unconfigured",
            "XCELSIOR_TRUSTED_AGENT_GATEWAY requires XCELSIOR_AGENT_GATEWAY_SECRET",
            http_status=503,
        )

    if not gateway_headers_authenticated(headers):
        raise IdentityAdmissionError(
            "gateway_auth_required",
            "Agent gateway authentication failed",
            http_status=401,
        )

    if headers.get("x-xcelsior-agent-gateway", "").lower() not in ("1", "true", "yes"):
        raise IdentityAdmissionError(
            "gateway_required",
            "Agent gateway identity required",
            http_status=401,
        )

    host_id = (headers.get("x-worker-host-id") or "").strip()
    spiffe = (headers.get("x-worker-spiffe-id") or headers.get("x-spiffe-id") or "").strip() or None
    if not host_id:
        raise IdentityAdmissionError(
            "missing_host_identity",
            "Gateway did not set worker host identity",
            http_status=401,
        )
    if required_host_id and host_id != required_host_id:
        raise IdentityAdmissionError(
            "host_mismatch",
            "Gateway host identity does not match request host_id",
            http_status=403,
        )
    # A SPIFFE ID is only an identity if it *binds to this host*. The
    # gateway derives it from a verified SVID, so a mismatch means the
    # mesh and the request disagree about who is calling — fail closed.
    if spiffe:
        if not spiffe_id_matches_host(spiffe, host_id):
            raise IdentityAdmissionError(
                "invalid_spiffe",
                "Gateway SPIFFE ID is not this host's worker identity",
                http_status=403,
            )
    elif spiffe_strict_binding():
        # Strict mode is the live-mesh posture: the gateway must prove
        # which workload it verified, not merely that it verified one.
        raise IdentityAdmissionError(
            "missing_spiffe",
            "Gateway did not present a worker SPIFFE ID "
            "(set XCELSIOR_SPIFFE_STRICT=0 only during gateway migration)",
            http_status=401,
        )
    return AdmittedWorkerIdentity(
        host_id=host_id,
        source="gateway_header",
        spiffe_id=spiffe,
        provider_id=(headers.get("x-worker-provider-id") or "").strip() or None,
    )


def shared_bearer_migration_enabled() -> bool:
    """Time-bounded migration flag for the platform shared fleet bearer.

    When false (default), production rejects ``api-token`` / ``api-admin``
    principals acting on a host they do not own — blueprint §19.2 rotate-away.
    """
    return os.environ.get("XCELSIOR_AGENT_SHARED_BEARER_MIGRATION", "").lower() in (
        "1",
        "true",
        "yes",
    )


def shared_bearer_host_allowlisted(host_id: str) -> bool:
    """Optional CSV allowlist of host_ids the shared bearer may still touch."""
    raw = (os.environ.get("XCELSIOR_AGENT_SHARED_BEARER_HOSTS") or "").strip()
    if not raw:
        # Empty allowlist while migration is on = all admitted hosts (broad migration).
        return True
    allowed = {h.strip() for h in raw.split(",") if h.strip()}
    return host_id in allowed


def is_shared_fleet_bearer(principal: Mapping[str, Any] | None) -> bool:
    """True for the platform shared agent bearer principals (migration path)."""
    if not principal:
        return False
    uid = str(principal.get("user_id") or "")
    return uid in ("api-token", "api-admin")


def allow_shared_bearer_for_host(
    principal: Mapping[str, Any] | None,
    *,
    host_id: str,
    host_owner: str | None,
    principal_account: str | None = None,
) -> tuple[bool, str]:
    """Decide whether a principal may mutate ``host_id`` under production rules.

    Returns ``(allowed, reason_code)``. ``host_owner`` is the host's
    ``owner_user_id``. The owner is the principal with that ``user_id``, or
    one acting for that account: ``principal_account`` is the account behind
    the principal (``routes.hosts.account_user_id``), which for a worker
    credential is the account that created it, since its own ``user_id`` is
    ``client:<id>`` and never names an account.

    Order is intentional (Phase 10 skeptic fix):
      1. Owner match always allows.
      2. Shared fleet bearer (``api-admin`` / ``api-token`` master token shape
         from ``_get_current_user`` — often ``is_admin=True``) is **never**
         treated as a generic human admin. It requires the migration flag
         (+ optional host allowlist). Checking ``is_admin`` first made the
         gate dead for the real master token principal.
      3. Human platform admins (``is_admin`` and *not* shared fleet bearer)
         may act.
      4. Otherwise deny.
    """
    if not principal:
        return False, "no_principal"
    uid = str(principal.get("user_id") or "")
    owner = (host_owner or "").strip()
    account = (principal_account or "").strip()
    if owner and (owner == uid or owner == account):
        return True, "owner"
    # Shared fleet bearer BEFORE is_admin — master token sets is_admin=True.
    if is_shared_fleet_bearer(principal):
        if not shared_bearer_migration_enabled():
            return False, "shared_bearer_migration_disabled"
        if not shared_bearer_host_allowlisted(host_id):
            return False, "shared_bearer_host_not_allowlisted"
        return True, "shared_bearer_migration"
    if principal.get("is_admin") or str(principal.get("role") or "") == "admin":
        return True, "admin"
    return False, "not_owner"


def _is_explicitly_admitted(value: Any) -> bool:
    """True only for an explicit affirmative admission flag (fail closed)."""
    if value is True or value == 1:
        return True
    if isinstance(value, str) and value.strip().lower() in ("true", "1", "yes"):
        return True
    return False


def require_admitted_host(
    host_row: Mapping[str, Any] | None,
    *,
    host_id: str,
) -> AdmittedWorkerIdentity:
    """Fail closed unless the host is registered and *explicitly* admitted.

    Missing/None/empty ``admitted`` is treated as not admitted — production
    never fail-opens on an absent flag (Phase 10 / skeptic gate).
    """
    if host_row is None:
        raise IdentityAdmissionError(
            "unknown_host",
            f"Host {host_id!r} is not registered",
            http_status=403,
        )
    if not _is_explicitly_admitted(host_row.get("admitted")):
        raise IdentityAdmissionError(
            "host_not_admitted",
            f"Host {host_id!r} is not admitted",
            http_status=403,
        )
    return AdmittedWorkerIdentity(
        host_id=str(host_row.get("host_id") or host_id),
        source="bearer_host",
        spiffe_id=spiffe_id_for_host(str(host_row.get("host_id") or host_id)),
        provider_id=(host_row.get("provider_id") or None),
    )
