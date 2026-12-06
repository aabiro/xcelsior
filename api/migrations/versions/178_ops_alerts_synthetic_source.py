"""The alert ledger also keeps the synthetic monitor's outages.

The synthetic monitor (api/synthetic) tells Telegram when a customer journey
fails, and nothing more: like Alertmanager's alerts before migration 177, its
outages were forgotten the moment they ended, and its warning-severity checks
(a page that renders broken, a slow call) were never recorded anywhere a
person had to look. From this revision the monitor publishes every check's
state to the ledger after each run (POST /api/ops/synthetic/episodes), as
source `synthetic`, so each outage is a row someone must triage.

Only the source constraint changes. Control domain; nothing older reads or
writes the new value. The runtime floor moves to 178 because the API inserts
it. `downgrade` deletes the synthetic rows and restores the old constraint.
"""

from alembic import op

revision = "178"
down_revision = "177"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("ALTER TABLE ops_alerts DROP CONSTRAINT IF EXISTS ops_alerts_source_check")
    op.execute(
        "ALTER TABLE ops_alerts ADD CONSTRAINT ops_alerts_source_check"
        " CHECK (source IN ('alertmanager', 'scheduler', 'synthetic'))"
    )


def downgrade():
    op.execute("DELETE FROM ops_alerts WHERE source = 'synthetic'")
    op.execute("ALTER TABLE ops_alerts DROP CONSTRAINT IF EXISTS ops_alerts_source_check")
    op.execute(
        "ALTER TABLE ops_alerts ADD CONSTRAINT ops_alerts_source_check"
        " CHECK (source IN ('alertmanager', 'scheduler'))"
    )
