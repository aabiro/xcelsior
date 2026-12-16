"""Routes: the Stripe Connect thin (v2) event webhook.

Stripe's "xcelsior-connect-thin" event destination posts V2 account events
(requirements and capability changes on connected accounts) to
`/api/connect/webhooks`. This module verifies and records them in the log.

It used to be a "Sample Integration": a storefront of platform products, a
destination-charge checkout, account create/list/onboarding routes and three
HTML pages. Nothing called any of it (not the dashboard, the MCP server, the
SDK or the public docs); provider payouts onboard through
`billing/stripe_connect.py`. The sample was deleted; the webhook stays because
the live Stripe destination points at it.
"""

import logging
import os

from fastapi import APIRouter, HTTPException, Request

from stripe_key_policy import usable_stripe_secret_key

log = logging.getLogger("xcelsior.stripe_connect_v2")

router = APIRouter(tags=["Stripe Connect V2"])

# ── Environment / Configuration ───────────────────────────────────────
# Stripe secret key — must start with "sk_test_" or "sk_live_".
# Set via .env or environment. Missing key → the webhook answers 503.
# A live key is refused in the test environment and in sandbox mode.
STRIPE_SECRET_KEY = usable_stripe_secret_key(
    os.environ.get("XCELSIOR_STRIPE_SECRET_KEY", ""), source="XCELSIOR_STRIPE_SECRET_KEY"
)
if not STRIPE_SECRET_KEY:
    log.warning(
        "XCELSIOR_STRIPE_SECRET_KEY is not set. "
        "The Stripe Connect thin webhook will answer 503 until a valid key is provided."
    )

# Stripe webhook secrets for thin (v2) events. Obtain from
# Stripe Dashboard → Developers → Webhooks. A single endpoint can be the target
# of multiple destinations (each with its own secret), so we accept several.
# STRIPE_WEBHOOK_SECRET stays a module global for back-compat and so tests can
# monkeypatch it; _thin_webhook_secrets() includes it among the candidates.
STRIPE_WEBHOOK_SECRET = os.environ.get("XCELSIOR_STRIPE_WEBHOOK_SECRET", "")


def _thin_webhook_secrets() -> list:
    """Signing secrets accepted on the thin endpoint /api/connect/webhooks.

    Primary is the "xcelsior-connect-thin" destination secret; the general and
    sandbox secrets are accepted as fallbacks so a misrouted destination still
    verifies. Tried in order until one succeeds.
    """
    raw = [
        os.environ.get("XCELSIOR_STRIPE_THIN_WEBHOOK_SECRET", ""),
        STRIPE_WEBHOOK_SECRET,
        os.environ.get("XCELSIOR_STRIPE_SANDBOX_WEBHOOK_SECRET", ""),
    ]
    seen = set()
    out = []
    for secret in raw:
        if secret and secret not in seen:
            seen.add(secret)
            out.append(secret)
    return out


if not _thin_webhook_secrets():
    log.warning(
        "No Stripe thin webhook secret set "
        "(XCELSIOR_STRIPE_THIN_WEBHOOK_SECRET / XCELSIOR_STRIPE_WEBHOOK_SECRET). "
        "Thin webhook signature verification will fail."
    )


# ── Stripe Client (singleton) ────────────────────────────────────────
# We use the StripeClient class (not the legacy module-level stripe.api_key).
# The SDK automatically uses the latest preview API version (2026-03-25.dahlia).

_stripe_client = None


def _get_stripe_client():
    """Return a lazily-initialised StripeClient.

    Raises HTTPException 503 if the secret key is missing.
    """
    global _stripe_client
    if _stripe_client is not None:
        return _stripe_client

    if not STRIPE_SECRET_KEY:
        raise HTTPException(
            503,
            "Stripe is not configured. Set XCELSIOR_STRIPE_SECRET_KEY in your environment.",
        )

    from stripe import StripeClient

    # Create the client with our secret key.
    # The SDK will automatically use the latest API version.
    _stripe_client = StripeClient(STRIPE_SECRET_KEY)
    return _stripe_client


# ── Webhook: thin events for V2 account changes ──────────────────────


@router.post("/api/connect/webhooks")
async def handle_thin_webhook(request: Request):
    """Handle Stripe thin webhook events for V2 account changes.

    Thin events are lightweight notifications that contain only the event ID
    and type — you must call v2.core.events.retrieve() to get the full payload.

    This endpoint handles:
      - v2.core.account[requirements].updated
        → The account's requirements have changed (e.g. new KYC needed).
      - v2.core.account[.recipient].capability_status_updated
        → A capability on the recipient configuration changed status.

    Setup (Stripe Dashboard):
      1. Go to Developers → Webhooks → + Add destination.
      2. Select "Connected accounts" in Events from.
      3. Select "Show advanced options" → Payload style: Thin.
      4. Search for "v2" and add the event types listed above.
      5. Set the endpoint URL to: {BASE_URL}/api/connect/webhooks

    Local testing with Stripe CLI:
      stripe listen \\
        --thin-events 'v2.core.account[requirements].updated,v2.core.account[.recipient].capability_status_updated' \\
        --forward-thin-to http://localhost:8000/api/connect/webhooks
    """
    client = _get_stripe_client()

    # Read the raw body and the Stripe-Signature header.
    payload = await request.body()
    sig_header = request.headers.get("stripe-signature", "")

    if not sig_header:
        raise HTTPException(400, "Missing Stripe-Signature header")

    verification_candidates = _thin_webhook_secrets()
    if not verification_candidates:
        raise HTTPException(
            503,
            "Webhook secret not configured. Set XCELSIOR_STRIPE_THIN_WEBHOOK_SECRET.",
        )

    # Step 1: Parse the thin event.
    # parse_event_notification verifies the signature and returns a lightweight
    # event object containing { id, type, ... }. Try each configured secret so
    # sibling destinations targeting this endpoint all verify.
    thin_event = None
    last_err = None
    for candidate in verification_candidates:
        try:
            thin_event = client.parse_event_notification(payload, sig_header, candidate)
            break
        except Exception as e:
            last_err = e
    if thin_event is None:
        log.warning(
            "Webhook signature verification failed against %d secret(s): %s",
            len(verification_candidates),
            last_err,
        )
        raise HTTPException(400, "Invalid webhook signature") from last_err

    event_type = thin_event.type
    log.info("Received thin event: %s (id=%s)", event_type, thin_event.id)

    # Step 2: Retrieve the full event data from the V2 Events API.
    try:
        event = client.v2.core.events.retrieve(thin_event.id)
    except Exception as e:
        log.error("Failed to retrieve event %s: %s", thin_event.id, e)
        raise HTTPException(502, "Failed to retrieve event details") from e

    # Step 3: Handle each event type.
    if event_type == "v2.core.account[requirements].updated":
        # The account's requirements changed — possibly new documents or
        # information needed due to regulatory changes.
        _handle_requirements_updated(event)

    elif "capability_status_updated" in event_type:
        # A capability (e.g. stripe_transfers) changed status.
        # Could be: active, inactive, pending, restricted, etc.
        _handle_capability_status_updated(event)

    else:
        log.info("Unhandled event type: %s", event_type)

    return {"ok": True, "event_type": event_type}


def _handle_requirements_updated(event):
    """Process a requirements.updated event.

    When requirements change, you may need to:
      - Notify the connected account owner to complete onboarding.
      - Restrict the account's ability to receive payouts.
      - Log the change for compliance tracking.
    """
    try:
        account_id = event.related_object.id if event.related_object else "unknown"
        log.info(
            "Requirements updated for account %s. "
            "The account owner may need to provide additional information.",
            account_id,
        )
        # In production, you would:
        # 1. Fetch the account to check what's currently_due
        # 2. Send an email/notification to the account owner
        # 3. Update your internal records
    except Exception as e:
        log.error("Error handling requirements update: %s", e)


def _handle_capability_status_updated(event):
    """Process a capability_status_updated event.

    When a capability status changes, the connected account may gain or lose
    the ability to receive transfers, process payments, etc.
    """
    try:
        account_id = event.related_object.id if event.related_object else "unknown"
        log.info(
            "Capability status changed for account %s. "
            "Check the account's configuration for updated capability statuses.",
            account_id,
        )
        # In production, you would:
        # 1. Check which capability changed and its new status
        # 2. Enable/disable features in your app accordingly
        # 3. Notify the account owner if action is needed
    except Exception as e:
        log.error("Error handling capability status update: %s", e)
