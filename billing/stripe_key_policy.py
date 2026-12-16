"""Which Stripe secret key a process may use.

A live key (``sk_live_`` or ``rk_live_``) charges real cards and moves real
money. Two settings say the process must not do that:

* the test environment (``XCELSIOR_ENV=test``). A script or test run that
  imports the app outside the suite's conftest still reads the developer's
  ``.env``, which holds the live keys, so the environment alone has to refuse
  them;
* sandbox mode (``XCELSIOR_STRIPE_MODE=sandbox``), where a missing sandbox key
  used to fall back to the live one.

Either way the key is dropped and Stripe stays disabled, with a log line that
names the variable and the setting, never the key. Every place that reads a
Stripe secret key passes it through :func:`usable_stripe_secret_key`.
"""

from __future__ import annotations

import logging
import os

from env_config import resolve_env

log = logging.getLogger("xcelsior.stripe")

LIVE_KEY_PREFIXES = ("sk_live_", "rk_live_")


def is_live_stripe_key(key: str) -> bool:
    return key.strip().startswith(LIVE_KEY_PREFIXES)


def stripe_mode(mode: str | None = None) -> str:
    """The Stripe mode asked for: the argument, else ``XCELSIOR_STRIPE_MODE``, else live."""
    raw = mode if mode is not None else os.environ.get("XCELSIOR_STRIPE_MODE", "live")
    return (raw or "live").strip().lower()


def usable_stripe_secret_key(key: str, *, source: str, mode: str | None = None) -> str:
    """``key``, or ``""`` when this process must not use it.

    ``source`` names the variable the key came from, for the log line. ``mode``
    is the Stripe mode the caller resolved; unset, it is read from
    ``XCELSIOR_STRIPE_MODE``.
    """
    key = (key or "").strip()
    if not is_live_stripe_key(key):
        return key
    if resolve_env() == "test":
        log.error(
            "Refusing the LIVE Stripe key in %s because XCELSIOR_ENV=test: Stripe is "
            "disabled. The test environment uses test-mode keys only "
            "(XCELSIOR_STRIPE_SANDBOX_SECRET_KEY with XCELSIOR_STRIPE_MODE=sandbox).",
            source,
        )
        return ""
    if stripe_mode(mode) == "sandbox":
        log.error(
            "Refusing the LIVE Stripe key in %s because XCELSIOR_STRIPE_MODE=sandbox: "
            "Stripe is disabled. Set XCELSIOR_STRIPE_SANDBOX_SECRET_KEY, or set "
            "XCELSIOR_STRIPE_MODE=live if live is genuinely intended.",
            source,
        )
        return ""
    return key
