"""Operations alert ledger: every alert episode, kept, with what was decided about it.

Telegram and the daily digest say an alert fired; nothing remembered it, so an
alert nobody acted on was forgotten the moment it stopped, and the next person
(or agent) to look had no queue to start from. `ops_alerts` keeps one row per
episode — one alert from when it started firing until it stopped — copied from
Alertmanager by the bg worker's `ops_alert_ledger` task and from the
scheduler's own HOST DOWN / JOB FAILED messages (`control_plane.ops_alerts`).

A row is `untriaged` until someone records what it was: `fixed`, `expected`,
`noise` (the rule needs changing) or `explained` (another alert accounts for
it; the ledger sets this itself for an alert Alertmanager inhibits, and
`explained_by` points at the alert that does). Untriaged rows are the queue.

The ledger is the platform's, not a customer's: `tenant_id` is the fixed
platform tenant, as for `stripe_compute_prices` (147), so the companion's
tenant rules (§4.4.10) hold without an exemption.

A new table only, touched by nothing older: control domain. The runtime floor
moves to 177 because the bg worker's task and the metrics collector read it.
`downgrade` drops the table.
"""

from alembic import op

revision = "177"
down_revision = "176"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE IF NOT EXISTS ops_alerts (
            alert_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id TEXT NOT NULL DEFAULT 'xcelsior-platform'
                CHECK (tenant_id = 'xcelsior-platform'),
            source TEXT NOT NULL CHECK (source IN ('alertmanager', 'scheduler')),
            fingerprint TEXT NOT NULL,
            alertname TEXT NOT NULL,
            severity TEXT NOT NULL,
            labels JSONB NOT NULL DEFAULT '{}'::jsonb,
            summary TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            started_at TIMESTAMPTZ NOT NULL,
            last_seen_at TIMESTAMPTZ NOT NULL,
            ended_at TIMESTAMPTZ,
            triage_state TEXT NOT NULL DEFAULT 'untriaged' CHECK (
                triage_state IN ('untriaged', 'fixed', 'expected', 'noise', 'explained')
            ),
            triage_note TEXT,
            triaged_by TEXT,
            triaged_at TIMESTAMPTZ,
            explained_by UUID REFERENCES ops_alerts (alert_id) ON DELETE SET NULL,
            CONSTRAINT ops_alerts_one_row_per_episode UNIQUE (source, fingerprint, started_at),
            CONSTRAINT ops_alerts_triage_is_recorded CHECK (
                (triage_state = 'untriaged') = (triaged_at IS NULL)
                AND (triage_state = 'untriaged') = (triaged_by IS NULL)
            ),
            CONSTRAINT ops_alerts_ends_after_it_starts CHECK (
                ended_at IS NULL OR ended_at >= started_at
            )
        )
        """)
    op.execute(
        "CREATE INDEX IF NOT EXISTS ops_alerts_queue"
        " ON ops_alerts (started_at DESC) WHERE triage_state = 'untriaged'"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ops_alerts_open"
        " ON ops_alerts (source, fingerprint) WHERE ended_at IS NULL"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ops_alerts_started ON ops_alerts (tenant_id, started_at DESC)"
    )


def downgrade():
    op.execute("DROP TABLE IF EXISTS ops_alerts")
