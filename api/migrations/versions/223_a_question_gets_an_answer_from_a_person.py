"""A question gets an answer from a person: support tickets.

The help page (``/faq``) answers the common questions and the host panel
explains each problem a machine has. When neither is enough, a person opens a
ticket there, and someone at Xcelsior answers in the same thread. "Report a
problem" on the host panel opens one with the machine's state attached.

- ``support_tickets``: one question, whose it is, what it is about, and where
  it stands (``open``: waiting on Xcelsior, ``answered``: waiting on the
  person, ``closed``). ``number`` is the short id a person quotes.
  ``context`` is what the platform knew when it was opened (a machine's
  readiness, its issues and last log lines), cleaned like the log itself.
- ``support_ticket_messages``: the thread, oldest first. ``author`` is the
  person (``user``), Xcelsior's staff (``staff``) or the platform (``system``).

Identity domain, like ``notifications`` and ``dm_messages``: they are a
person's own messages, read on their account's path.

Revision ID: 223
Revises: 222
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "223"
down_revision = "222"
branch_labels = None
depends_on = None

CREATE_TICKETS = """
    CREATE TABLE IF NOT EXISTS support_tickets (
        ticket_id   TEXT PRIMARY KEY,
        number      BIGSERIAL UNIQUE,
        user_id     TEXT NOT NULL,
        email       TEXT NOT NULL,
        category    TEXT NOT NULL,
        subject     TEXT NOT NULL,
        status      TEXT NOT NULL DEFAULT 'open',
        host_id     TEXT,
        issue_code  TEXT,
        context     JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        updated_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        closed_at   TIMESTAMPTZ,
        CONSTRAINT ck_support_tickets_category
            CHECK (category IN ('hosting', 'renting', 'billing', 'account', 'other')),
        CONSTRAINT ck_support_tickets_status CHECK (status IN ('open', 'answered', 'closed')),
        CONSTRAINT ck_support_tickets_subject
            CHECK (length(btrim(subject)) BETWEEN 1 AND 200),
        CONSTRAINT ck_support_tickets_closed
            CHECK ((status = 'closed') = (closed_at IS NOT NULL))
    )
"""
TICKETS_BY_USER = """
    CREATE INDEX IF NOT EXISTS idx_support_tickets_user
        ON support_tickets (user_id, updated_at DESC)
"""
TICKETS_BY_STATUS = """
    CREATE INDEX IF NOT EXISTS idx_support_tickets_status
        ON support_tickets (status, updated_at DESC)
"""

CREATE_MESSAGES = """
    CREATE TABLE IF NOT EXISTS support_ticket_messages (
        message_id     BIGSERIAL PRIMARY KEY,
        ticket_id      TEXT NOT NULL REFERENCES support_tickets (ticket_id) ON DELETE CASCADE,
        author         TEXT NOT NULL,
        author_user_id TEXT,
        body           TEXT NOT NULL,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        CONSTRAINT ck_support_ticket_messages_author
            CHECK (author IN ('user', 'staff', 'system')),
        CONSTRAINT ck_support_ticket_messages_body
            CHECK (length(btrim(body)) BETWEEN 1 AND 8000)
    )
"""
MESSAGES_BY_TICKET = """
    CREATE INDEX IF NOT EXISTS idx_support_ticket_messages_ticket
        ON support_ticket_messages (ticket_id, message_id)
"""


def _run(*statements: str):
    def run(conn) -> None:
        for statement in statements:
            conn.execute(text(statement))

    return run


def upgrade() -> None:
    apply_in_own_transactions(
        [
            ("a question", _run(CREATE_TICKETS, TICKETS_BY_USER, TICKETS_BY_STATUS)),
            ("its thread", _run(CREATE_MESSAGES, MESSAGES_BY_TICKET)),
        ],
        tables=("support_tickets", "support_ticket_messages"),
    )


def downgrade() -> None:
    apply_in_own_transactions(
        [
            ("its thread", _run("DROP TABLE IF EXISTS support_ticket_messages")),
            ("a question", _run("DROP TABLE IF EXISTS support_tickets")),
        ],
        tables=("support_ticket_messages", "support_tickets"),
    )
