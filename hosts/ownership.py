"""Which account owns a host, in one place.

A host names its owner in one column, ``hosts.owner_user_id``, a
``users.user_id`` (migration 185). It is set when an account registers the
host; re-registering never changes it, and a row without one gets its owner
from an operator (``api/scripts/hosts_without_an_owner.py``). Every "whose host is this"
question reads that column and nothing else: not the legacy ``owner_id``, not
the payload, not ``provider_id`` (which binds a host to a payout account).
``tests/test_host_ownership_is_one_column.py`` holds this.
"""

from __future__ import annotations

from typing import Any

#: Account columns other records (a job's renter, a provider account) name an
#: account by. A host's owner is only ever the ``user_id``.
OWNER_ID_COLUMNS = ("user_id", "customer_id", "provider_id", "email")


class HostOwnerRequired(ValueError):
    """A new host was registered by a principal that is not an account."""

    def __init__(self, host_id: str):
        super().__init__(
            f"Host {host_id} has no owner: a host is registered by the account that owns it"
        )
        self.host_id = host_id


def owner_ids_of(user: dict[str, Any]) -> list[str]:
    """Every identifier of *user* that a record naming the account may hold."""
    seen: list[str] = []
    for column in OWNER_ID_COLUMNS:
        value = str(user.get(column) or "").strip()
        if value and value not in seen:
            seen.append(value)
    return seen


def host_ids_owned_by(cur: Any, user: dict[str, Any]) -> list[str]:
    """The ids of every host *user* owns, on the caller's cursor."""
    user_id = str(user.get("user_id") or "").strip()
    if not user_id:
        return []
    cur.execute("SELECT host_id FROM hosts WHERE owner_user_id = %s ORDER BY host_id", (user_id,))
    return [_first(row) for row in cur.fetchall()]


def owner_user_id_of_host(cur: Any, host: dict[str, Any]) -> str | None:
    """The ``users.user_id`` that owns *host*, or None when it has no owner."""
    if "owner_user_id" in host:
        return str(host["owner_user_id"] or "").strip() or None
    host_id = str(host.get("host_id") or "").strip()
    if not host_id:
        return None
    cur.execute("SELECT owner_user_id FROM hosts WHERE host_id = %s", (host_id,))
    row = cur.fetchone()
    return (_first(row) or None) if row else None


def _first(row: Any) -> str:
    value = next(iter(row.values())) if isinstance(row, dict) else row[0]
    return "" if value is None else str(value)
