"""Migration 185's backfill names a host's owner only when every legacy field agrees.

Each host is resolved through ``hosts.owner_id``, the payload's ``owner`` and
``provider_id``, and ``hosts.provider_id``; a field names an account when it
is that account's ``user_id``, ``customer_id``, ``provider_id`` or ``email``.
A host gets an owner only when every non-empty field names the same account;
a conflict, a field that names no account (the master token's ``api-admin``),
or no field at all leaves it without one. Nothing guesses.

Runs the migration's own backfill units in a transaction that is rolled back,
so the shared test database keeps its rows.
"""

import importlib.util
import os
import time
import uuid
from pathlib import Path

import pytest
from sqlalchemy import NullPool, create_engine, text

from tests._db_helpers import HOST_OWNER

MIGRATION = (
    Path(__file__).resolve().parent.parent
    / "api"
    / "migrations"
    / "versions"
    / "185_host_owner_user.py"
)


def _migration():
    spec = importlib.util.spec_from_file_location("migration_185", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def conn():
    dsn = os.environ.get("XCELSIOR_POSTGRES_DSN", "")
    if not dsn:
        pytest.skip("no PostgreSQL DSN in the environment")
    url = dsn.replace("postgresql+psycopg://", "postgresql://", 1)
    engine = create_engine(
        url.replace("postgresql://", "postgresql+psycopg://", 1), poolclass=NullPool
    )
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            yield connection
        finally:
            transaction.rollback()
    engine.dispose()


def _account(conn, tag: str) -> dict:
    account = {
        "user_id": f"u-185-{tag}",
        "customer_id": f"cus-185-{tag}",
        "provider_id": f"prov-185-{tag}",
        "email": f"owner-185-{tag}@tests.invalid",
    }
    conn.execute(
        text(
            "INSERT INTO users (user_id, customer_id, provider_id, email, created_at)"
            " VALUES (:user_id, :customer_id, :provider_id, :email, :now)"
        ),
        {**account, "now": time.time()},
    )
    return account


def _ownerless_host(conn, host_id: str, *, owner_id=None, payload=None, provider_id=None):
    """A row as it stood before 185: written with an owner, which is then removed."""
    import json

    conn.execute(
        text(
            "INSERT INTO hosts (host_id, status, registered_at, payload, owner_id,"
            " provider_id, owner_user_id)"
            " VALUES (:h, 'active', :now, CAST(:payload AS jsonb), :owner_id, :provider_id,"
            " :placeholder)"
        ),
        {
            "h": host_id,
            "now": time.time(),
            "payload": json.dumps(payload or {}),
            "owner_id": owner_id,
            "provider_id": provider_id,
            "placeholder": HOST_OWNER,
        },
    )
    conn.execute(text("UPDATE hosts SET owner_user_id = NULL WHERE host_id = :h"), {"h": host_id})


def _backfill(conn) -> None:
    migration = _migration()
    migration._backfill_in_batches(conn)
    conn.execute(text(migration.BACKFILL_REST))


def _owners(conn, host_ids) -> dict:
    rows = conn.execute(
        text("SELECT host_id, owner_user_id FROM hosts WHERE host_id = ANY(:ids)"),
        {"ids": list(host_ids)},
    ).fetchall()
    return dict(rows)


def test_each_legacy_field_alone_names_its_account(conn):
    tag = uuid.uuid4().hex[:8]
    a = _account(conn, tag)
    hosts = {
        f"h185-owner-id-{tag}": {"owner_id": a["user_id"]},
        f"h185-payload-owner-{tag}": {"payload": {"owner": a["email"]}},
        f"h185-payload-provider-{tag}": {"payload": {"provider_id": a["provider_id"]}},
        f"h185-provider-id-{tag}": {"provider_id": a["customer_id"]},
    }
    for host_id, fields in hosts.items():
        _ownerless_host(conn, host_id, **fields)

    _backfill(conn)

    assert _owners(conn, hosts) == {host_id: a["user_id"] for host_id in hosts}


def test_fields_that_name_one_account_by_different_identifiers_agree(conn):
    tag = uuid.uuid4().hex[:8]
    a = _account(conn, tag)
    host_id = f"h185-agree-{tag}"
    _ownerless_host(
        conn,
        host_id,
        owner_id=a["customer_id"],
        payload={"owner": a["email"], "provider_id": a["provider_id"]},
        provider_id=a["user_id"],
    )

    _backfill(conn)

    assert _owners(conn, [host_id]) == {host_id: a["user_id"]}


def test_a_conflict_a_stranger_or_no_field_leaves_the_host_without_an_owner(conn):
    tag = uuid.uuid4().hex[:8]
    a, b = _account(conn, f"{tag}a"), _account(conn, f"{tag}b")
    conflict = f"h185-conflict-{tag}"
    master = f"h185-master-{tag}"
    partial = f"h185-partial-{tag}"
    nothing = f"h185-nothing-{tag}"
    _ownerless_host(conn, conflict, owner_id=a["user_id"], payload={"owner": b["email"]})
    _ownerless_host(conn, master, owner_id="api-admin")
    _ownerless_host(conn, partial, owner_id=a["user_id"], payload={"owner": "client:worker-1"})
    _ownerless_host(conn, nothing)

    _backfill(conn)

    assert _owners(conn, [conflict, master, partial, nothing]) == {
        conflict: None,
        master: None,
        partial: None,
        nothing: None,
    }


def test_running_the_backfill_again_changes_nothing(conn):
    tag = uuid.uuid4().hex[:8]
    a = _account(conn, tag)
    host_id = f"h185-again-{tag}"
    _ownerless_host(conn, host_id, owner_id=a["user_id"])

    _backfill(conn)
    _backfill(conn)

    assert _owners(conn, [host_id]) == {host_id: a["user_id"]}
