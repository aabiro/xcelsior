"""How many people have the site open right now, for the admin overview.

A page that is open and visible reports itself about twice a minute
(``POST /api/presence/beat``). Each report puts one entry in one Redis sorted
set, scored by time, and a person is online until ``ONLINE_SECONDS`` pass with
no report. Redis holds the set because the API runs several workers, and a
count kept in one of them would be a fraction of the truth.

Nothing here says who is online. The entry is an HMAC of the account id, or of
the address and browser for a signed-out visitor, under a random salt that is
replaced every day. It is not stored on the visitor's device, it is not joined
to an account, and it is gone two minutes after the last report. Two signed-out
people behind one address with the same browser count once.

A count that cannot be read is unavailable. It is never zero.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import threading
import time
from typing import Any

from cache_keys import cache_key

log = logging.getLogger("xcelsior.site_presence")

#: Two missed reports and a little slack. The page reports every 30 seconds
#: (``BEAT_MS`` in api/frontend/src/components/SitePresence.tsx).
ONLINE_SECONDS = 75
_SET_TTL_SECONDS = 120
_SALT_TTL_SECONDS = 86400
_RETRY_SECONDS = 5.0
_TIMEOUT_SECONDS = 1.0

# Browsers that run the page's script and are not a person: crawlers, uptime
# checks, link previews and our own synthetic monitor.
_AUTOMATED = re.compile(
    r"bot\b|crawl|spider|slurp|headless|lighthouse|monitor|preview|facebookexternalhit",
    re.IGNORECASE,
)

_client: Any = None
_retry_at = 0.0
_lock = threading.Lock()


def _redis() -> Any:
    """The shared client, or None while Redis is unset or was just unreachable."""
    global _client, _retry_at
    if _client is not None:
        return _client
    url = os.environ.get("XCELSIOR_AUTH_REDIS_URL", "").strip()
    if not url or time.monotonic() < _retry_at:
        return None
    with _lock:
        if _client is None and time.monotonic() >= _retry_at:
            try:
                import redis

                client = redis.from_url(
                    url,
                    decode_responses=True,
                    socket_timeout=_TIMEOUT_SECONDS,
                    socket_connect_timeout=_TIMEOUT_SECONDS,
                    health_check_interval=30,
                )
                client.ping()
                _client = client
            except Exception as exc:
                log.warning("site presence is unavailable: %s", type(exc).__name__)
                _retry_at = time.monotonic() + _RETRY_SECONDS
        return _client


def _dropped(exc: Exception) -> None:
    """Stop asking a Redis that failed for a few seconds, so no page waits on it."""
    global _client, _retry_at
    log.warning("site presence is unavailable: %s", type(exc).__name__)
    _client = None
    _retry_at = time.monotonic() + _RETRY_SECONDS


def is_automated(user_agent: str) -> bool:
    """Whether a browser names itself as a machine, or does not name itself."""
    return not user_agent.strip() or bool(_AUTOMATED.search(user_agent))


def _salt(client: Any) -> str:
    key = cache_key("presence", "site-salt")
    client.set(key, secrets.token_hex(32), nx=True, ex=_SALT_TTL_SECONDS)
    return str(client.get(key) or "")


def record(*, user_id: str | None, address: str, user_agent: str) -> bool:
    """Mark one person as online. False when nothing was recorded."""
    client = _redis()
    if client is None:
        return False
    who = f"account\n{user_id}" if user_id else f"visitor\n{address}\n{user_agent}"
    try:
        salt = _salt(client)
        if not salt:
            return False
        member = hmac.new(salt.encode(), who.encode(), hashlib.sha256).hexdigest()
        key = cache_key("presence", "site")
        pipe = client.pipeline(transaction=True)
        pipe.zadd(key, {member: time.time()})
        pipe.expire(key, _SET_TTL_SECONDS)
        pipe.execute()
    except Exception as exc:
        _dropped(exc)
        return False
    return True


def online() -> int | None:
    """People seen within ``ONLINE_SECONDS``, or None when that cannot be read."""
    client = _redis()
    if client is None:
        return None
    key = cache_key("presence", "site")
    try:
        pipe = client.pipeline(transaction=True)
        pipe.zremrangebyscore(key, "-inf", time.time() - ONLINE_SECONDS)
        pipe.zcard(key)
        return int(pipe.execute()[1])
    except Exception as exc:
        _dropped(exc)
        return None
