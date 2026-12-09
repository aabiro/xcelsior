"""Every host names the account that owns it: ``hosts.owner_user_id``.

**Why.** A host row named its owner by whichever identifier the registering
principal carried: ``hosts.owner_id`` held a user id, a customer id, a provider
id or, for the oldest rows, an email; the payload's ``owner`` and
``provider_id`` held others, and ``hosts.provider_id`` a fifth. Every "whose
host is this" question was a four-way ``OR``, partly through JSONB, and payouts
had a path of its own. ``owner_user_id`` is a ``users.user_id`` with a foreign
key, so the question has one answer.

**Backfill.** Each host is resolved through its four legacy sources:
``hosts.owner_id``, ``payload->>'owner'``, ``payload->>'provider_id'`` and
``hosts.provider_id``. A source names an account when it equals that account's
``user_id``, ``customer_id``, ``provider_id`` or ``email``. A host gets an owner
only when every non-empty source names an account and they all name the same
one. A row whose sources disagree, or name something that is not an account
(the master token's ``api-admin``, an OAuth client's ``client:<id>``), or that
has no source at all, is left NULL: nothing here guesses. The rows left NULL
are listed by::

    docker exec xcelsior-bg-worker-1 python api/scripts/hosts_without_an_owner.py

which shows each source and the accounts it names. An operator assigns the
owner with ``UPDATE hosts SET owner_user_id = '<user_id>' WHERE host_id =
'<host_id>'``.

**On delete: RESTRICT.** Account deletion (``privacy/privacy_sinks.py``,
``delete_authoritative_subject``) never deletes a ``users`` row: it anonymises
it, drains the account's hosts and keeps them, so a host's record and payouts
outlive the account. No product path deletes a user, so a ``DELETE`` of an
account that still owns a host is a mistake, and it is refused rather than
deleting the host (CASCADE) or silently orphaning it (SET NULL).

**A new host must carry an owner.** Enforced by the ``BEFORE INSERT`` trigger
``hosts_require_owner``, which refuses (SQLSTATE 23514, named
``ck_hosts_owner_user_id``) a row with no ``owner_user_id`` whose ``host_id``
does not exist yet. It is a trigger, not ``CHECK (owner_user_id IS NOT NULL)
NOT VALID``, because PostgreSQL checks a ``NOT VALID`` constraint on every
later ``UPDATE`` of an existing row and on the proposed row of every ``INSERT
... ON CONFLICT DO UPDATE`` (checked on 16.15). With the ``CHECK``:

* the release still serving during the blue-green swap, which does not write
  this column, would fail every host heartbeat (``DatabaseOps.upsert_host`` is
  an upsert), for every host;
* a host the backfill leaves NULL could not be written at all, not even marked
  dead, until someone assigned its owner. The hosts registered with the master
  token are such rows.

The trigger refuses exactly the new rows, and an existing row, owned or not,
stays writable.

**Contract step, once production has no ownerless host and no release older
than this one serves** (the listing above prints nothing)::

    ALTER TABLE hosts ADD CONSTRAINT ck_hosts_owner_user_id
        CHECK (owner_user_id IS NOT NULL) NOT VALID;
    ALTER TABLE hosts VALIDATE CONSTRAINT ck_hosts_owner_user_id;
    DROP TRIGGER hosts_require_owner ON hosts;
    DROP FUNCTION xcl_hosts_require_owner();

(``ALTER COLUMN owner_user_id SET NOT NULL`` after the ``VALIDATE`` uses the
validated constraint and does not scan.) The legacy owner fields are dropped in
that same step, after the code that still writes them for the release serving
beside this one is gone.

The ladder's batched current-cut read (``hosts/ladder.py``) is served by
``idx_provider_tier_history_user`` from 184; it needs no new index.

Each unit is idempotent and runs in its own short-lock transaction
(migrations/lock_safe.py). The runtime floor moves to 185: the code shipped
with it writes ``owner_user_id``.
"""

import logging

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "185"
down_revision = "184"
branch_labels = None
depends_on = None

log = logging.getLogger("alembic.185")

BATCH_SIZE = 500

#: Hosts whose every non-empty legacy source names one and the same account.
RESOLVED = """
    WITH sources AS (
        SELECT h.host_id, btrim(s.v) AS v
          FROM hosts h,
               LATERAL (VALUES (h.owner_id), (h.payload->>'owner'),
                               (h.payload->>'provider_id'), (h.provider_id)) AS s(v)
         WHERE h.owner_user_id IS NULL
           AND COALESCE(btrim(s.v), '') <> ''
    ),
    named AS (
        SELECT s.host_id, u.user_id
          FROM sources s
          LEFT JOIN users u
            ON u.user_id = s.v OR u.customer_id = s.v OR u.provider_id = s.v OR u.email = s.v
    )
    SELECT host_id, MIN(user_id) AS user_id
      FROM named
     GROUP BY host_id
    HAVING COUNT(DISTINCT user_id) = 1 AND bool_and(user_id IS NOT NULL)
"""

BACKFILL_BATCH = f"""
    WITH resolved AS ({RESOLVED}),
    batch AS (
        SELECT h.host_id, r.user_id
          FROM hosts h
          JOIN resolved r ON r.host_id = h.host_id
         WHERE h.owner_user_id IS NULL
         LIMIT :batch_size
           FOR UPDATE OF h SKIP LOCKED
    )
    UPDATE hosts h
       SET owner_user_id = batch.user_id
      FROM batch
     WHERE h.host_id = batch.host_id
"""

#: The last pass waits for the rows the batches skipped (under lock_timeout).
BACKFILL_REST = f"""
    WITH resolved AS ({RESOLVED})
    UPDATE hosts h
       SET owner_user_id = r.user_id
      FROM resolved r
     WHERE h.host_id = r.host_id AND h.owner_user_id IS NULL
"""

REQUIRE_OWNER_FUNCTION = """
    CREATE OR REPLACE FUNCTION xcl_hosts_require_owner() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        IF NEW.owner_user_id IS NULL
           AND NOT EXISTS (SELECT 1 FROM hosts WHERE host_id = NEW.host_id) THEN
            RAISE EXCEPTION 'host % has no owner: a host is registered by an account',
                NEW.host_id
                USING ERRCODE = 'check_violation',
                      CONSTRAINT = 'ck_hosts_owner_user_id';
        END IF;
        RETURN NEW;
    END
    $$
"""


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def _backfill_in_batches(conn) -> None:
    while conn.execute(text(BACKFILL_BATCH), {"batch_size": BATCH_SIZE}).rowcount:
        pass


def _report_hosts_without_an_owner(conn) -> None:
    left = conn.execute(text("SELECT count(*) FROM hosts WHERE owner_user_id IS NULL")).scalar()
    if left:
        log.warning(
            "185: %d hosts name no single account and keep owner_user_id NULL; "
            "list them with api/scripts/hosts_without_an_owner.py",
            left,
        )


def upgrade():
    apply_in_own_transactions(
        [
            (
                "hosts owner_user_id",
                _exec(
                    "ALTER TABLE hosts ADD COLUMN IF NOT EXISTS owner_user_id TEXT "
                    "REFERENCES users (user_id) ON DELETE RESTRICT"
                ),
            ),
            (
                "hosts by owner",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_hosts_owner_user_id ON hosts (owner_user_id)"
                ),
            ),
            ("backfill owner_user_id in batches", _backfill_in_batches),
            ("backfill owner_user_id, skipped rows", _exec(BACKFILL_REST)),
            ("report hosts without an owner", _report_hosts_without_an_owner),
            ("require an owner function", _exec(REQUIRE_OWNER_FUNCTION)),
            (
                "require an owner trigger",
                _exec(
                    "CREATE OR REPLACE TRIGGER hosts_require_owner BEFORE INSERT ON hosts "
                    "FOR EACH ROW EXECUTE FUNCTION xcl_hosts_require_owner()"
                ),
            ),
        ],
        tables=("hosts", "users"),
    )


def downgrade():
    apply_in_own_transactions(
        [
            ("drop owner trigger", _exec("DROP TRIGGER IF EXISTS hosts_require_owner ON hosts")),
            ("drop owner function", _exec("DROP FUNCTION IF EXISTS xcl_hosts_require_owner()")),
            ("drop hosts by owner", _exec("DROP INDEX IF EXISTS idx_hosts_owner_user_id")),
            (
                "drop hosts owner_user_id",
                _exec("ALTER TABLE hosts DROP COLUMN IF EXISTS owner_user_id"),
            ),
        ],
        tables=("hosts", "users"),
    )
