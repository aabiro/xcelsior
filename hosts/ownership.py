"""Which account owns a host, in one place.

A host row names its owner in one of three fields (``owner_id``, the
payload's ``owner`` or ``provider_id``), and the value is whichever identifier
the registering principal carried: a user id, a customer id, a provider id or,
for the oldest rows, an email. ``routes.hosts.visible_hosts`` matches the same
fields against the same identifiers; this module answers the reverse question
a public profile asks ("whose hosts are these, and which are this person's")
without a request in hand.
"""

from __future__ import annotations

from typing import Any

#: Account columns whose value may appear in a host's owner fields.
OWNER_ID_COLUMNS = ("user_id", "customer_id", "provider_id", "email")

_HOSTS_OF = """
    SELECT host_id
      FROM hosts
     WHERE owner_id = ANY(%(ids)s)
        OR payload->>'owner' = ANY(%(ids)s)
        OR payload->>'provider_id' = ANY(%(ids)s)
     ORDER BY host_id
"""

_USER_OF = """
    SELECT user_id
      FROM users
     WHERE user_id = ANY(%(ids)s)
        OR customer_id = ANY(%(ids)s)
        OR provider_id = ANY(%(ids)s)
        OR email = ANY(%(ids)s)
     ORDER BY (user_id = ANY(%(ids)s)) DESC, created_at ASC
     LIMIT 1
"""


def owner_ids_of(user: dict[str, Any]) -> list[str]:
    """Every identifier of *user* that a host's owner field may hold."""
    seen: list[str] = []
    for column in OWNER_ID_COLUMNS:
        value = str(user.get(column) or "").strip()
        if value and value not in seen:
            seen.append(value)
    return seen


def host_ids_owned_by(cur: Any, user: dict[str, Any]) -> list[str]:
    """The ids of every host *user* owns, on the caller's cursor."""
    ids = owner_ids_of(user)
    if not ids:
        return []
    cur.execute(_HOSTS_OF, {"ids": ids})
    return [_first(row) for row in cur.fetchall()]


def owner_user_id_of_host(cur: Any, host: dict[str, Any]) -> str | None:
    """The ``users.user_id`` that owns *host*, or None when no account matches."""
    ids = []
    for key in ("owner_id", "owner", "provider_id"):
        value = str(host.get(key) or "").strip()
        if value and value not in ids:
            ids.append(value)
    payload = host.get("payload")
    if isinstance(payload, dict):
        for key in ("owner", "provider_id"):
            value = str(payload.get(key) or "").strip()
            if value and value not in ids:
                ids.append(value)
    if not ids:
        return None
    cur.execute(_USER_OF, {"ids": ids})
    row = cur.fetchone()
    return _first(row) if row else None


def _first(row: Any) -> str:
    if isinstance(row, dict):
        return str(next(iter(row.values())))
    return str(row[0])
