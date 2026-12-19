"""A host sees what its machine is doing, and what its installer is doing.

The host panel shows a live log for each machine: what the worker checked and
found, what the platform decided, and what the installer is doing while it runs.
Until now none of it left the machine (the worker's journal) or the server's
own log, so a host whose machine lost its verification saw a red badge and no
reason.

- ``host_events``: one row per thing a host should see. ``source`` says who
  said it (the worker, the server, the installer, the owner's own action),
  ``issue_code`` names the entry in ``hosts/host_issues.py`` when the event is
  a problem, so the panel shows the fix beside the line. A row belongs to a
  host, to an install session, or to both once the installer knows its host.
- ``host_setup_sessions``: an install the owner started from the panel. The
  copied command carries a one-use token (only its SHA-256 is stored) that lets
  that installer post its own steps, nothing else, until it expires.

The runtime floor moves to 222: the agent's verify report, the host panel and
the bg worker's retention task read and write ``host_events``.

Revision ID: 222
Revises: 221
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "222"
down_revision = "221"
branch_labels = None
depends_on = None

CREATE_EVENTS = """
    CREATE TABLE IF NOT EXISTS host_events (
        event_id   BIGSERIAL PRIMARY KEY,
        host_id    TEXT,
        session_id TEXT,
        at         TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        source     TEXT NOT NULL,
        kind       TEXT NOT NULL,
        level      TEXT NOT NULL DEFAULT 'info',
        message    TEXT NOT NULL DEFAULT '',
        issue_code TEXT,
        data       JSONB NOT NULL DEFAULT '{}'::jsonb,
        CONSTRAINT ck_host_events_subject CHECK (host_id IS NOT NULL OR session_id IS NOT NULL),
        CONSTRAINT ck_host_events_source
            CHECK (source IN ('agent', 'server', 'install', 'owner')),
        CONSTRAINT ck_host_events_level CHECK (level IN ('info', 'warn', 'error')),
        CONSTRAINT ck_host_events_kind CHECK (kind <> '' AND length(kind) <= 64),
        CONSTRAINT ck_host_events_message CHECK (length(message) <= 2000)
    )
"""
EVENTS_BY_HOST = """
    CREATE INDEX IF NOT EXISTS idx_host_events_host
        ON host_events (host_id, event_id DESC) WHERE host_id IS NOT NULL
"""
EVENTS_BY_SESSION = """
    CREATE INDEX IF NOT EXISTS idx_host_events_session
        ON host_events (session_id, event_id) WHERE session_id IS NOT NULL
"""
EVENTS_BY_TIME = "CREATE INDEX IF NOT EXISTS idx_host_events_at ON host_events (at)"

CREATE_SESSIONS = """
    CREATE TABLE IF NOT EXISTS host_setup_sessions (
        session_id    TEXT PRIMARY KEY,
        token_sha256  TEXT NOT NULL UNIQUE,
        user_id       TEXT NOT NULL,
        host_id       TEXT,
        created_at    TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        expires_at    TIMESTAMPTZ NOT NULL,
        last_event_at TIMESTAMPTZ,
        state         TEXT NOT NULL DEFAULT 'waiting',
        CONSTRAINT ck_host_setup_sessions_state
            CHECK (state IN ('waiting', 'running', 'failed', 'finished')),
        CONSTRAINT ck_host_setup_sessions_token CHECK (length(token_sha256) = 64),
        CONSTRAINT ck_host_setup_sessions_expiry CHECK (expires_at > created_at)
    )
"""
SESSIONS_BY_USER = """
    CREATE INDEX IF NOT EXISTS idx_host_setup_sessions_user
        ON host_setup_sessions (user_id, created_at DESC)
"""


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


def upgrade() -> None:
    apply_in_own_transactions(
        [
            (
                "what a host's machine is doing",
                _run(CREATE_EVENTS, EVENTS_BY_HOST, EVENTS_BY_SESSION, EVENTS_BY_TIME),
            ),
            ("an install started from the panel", _run(CREATE_SESSIONS, SESSIONS_BY_USER)),
        ],
        tables=("host_events", "host_setup_sessions"),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            ("an install started from the panel", _run("DROP TABLE IF EXISTS host_setup_sessions")),
            ("what a host's machine is doing", _run("DROP TABLE IF EXISTS host_events")),
        ],
        tables=("host_setup_sessions", "host_events"),
    )
