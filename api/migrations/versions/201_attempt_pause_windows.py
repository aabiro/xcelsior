"""Keep each attempt's Automatic Resume pause windows on the attempt, timed by the control plane.

An attempt paused by Automatic Resume is not billed while it is paused. The
windows were kept inside the job's latest ``automatic_resume`` report in
``jobs.payload``, as the host sent them. That loses an earlier attempt's
windows as soon as a later attempt of the same job reports, and it lets a host
remove or move a window it reported before. Either one changes what a wallet
slice already charged, and provider settlement refuses a job whose charges and
meter differ.

``job_attempts.pause_windows`` is the attempt's own list of ``[start, end]``
epoch seconds (``end`` null while paused), written only by the control plane
from its own clock when a report first shows the job paused or running again
(``control_plane.automatic_resume.record_pause_windows``). The meter, the
wallet slices and the instance estimate read it. NULL is never paused.

Adding a nullable column with no default changes only the catalog.

Revision ID: 201
Revises: 200
"""

from alembic import op

revision = "201"
down_revision = "200"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout='5s'")
    op.execute("ALTER TABLE job_attempts ADD COLUMN IF NOT EXISTS pause_windows JSONB NULL")


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout='5s'")
    op.execute("ALTER TABLE job_attempts DROP COLUMN IF EXISTS pause_windows")
