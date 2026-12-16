"""Xcelsior rents GPUs on demand only, and nothing running is preempted.

Once a run starts, no host and no other customer can take its GPU away. The
schema keeps nothing that served spot pricing or preemption:

**Refused, not converted.** The upgrade stops before changing anything if a job
still waits as ``preempted``, or a spot job has not ended (any status other than
completed, failed, cancelled or terminated). Those need a person to end or
relaunch them; the migration does not decide what a customer's run becomes.

**Jobs.** A finished spot job is recorded as on demand, which is what every job
is now: ``jobs.pricing_mode`` accepts ``on_demand`` and ``reserved`` only, and
``jobs.spot_rate_micros`` is dropped. Meters and billing cycles keep the mode
they were charged under, so history still says what was billed.

**Attempts.** An attempt that ended ``preempted`` ended without finishing its
work, so it is recorded as ``failed``, and ``job_attempts.status`` no longer
accepts ``preempted``.

**Dropped.** ``spot_prices``, ``spot_price_history``, ``preemption_plans``,
``preemption_plan_victims`` and ``preemption_plan_devices``; the offer columns
``gpu_offers.spot_enabled``, ``spot_min_cents`` and ``spot_multiplier``;
``gpu_pricing.spot_discount`` and every ``gpu_pricing`` row priced ``spot``;
``usage_meters.spot_discount``; and the team policy's
``preemption_enabled``, ``grace_seconds`` and ``force_after_deadline``. A host's
stored registration loses ``spot_enabled``, ``spot_gpu_slots``,
``spot_gpu_slots_set`` and ``spot_min_cents``.

Run it with the scheduler and background worker stopped, as 202: the release
before this one writes ``jobs.spot_rate_micros`` on every job write and reads
the preemption tables on every scheduler tick.

The downgrade puts the columns, constraints and empty tables back so the
release before this one can start. It does not bring back spot prices, plans or
the jobs it relabelled.

Revision ID: 204
Revises: 203
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "204"
down_revision = "203"
branch_labels = None
depends_on = None

_LIVE_SPOT_OR_PREEMPTED = """SELECT job_id, status, pricing_mode FROM jobs
    WHERE status = 'preempted'
       OR (pricing_mode = 'spot'
           AND status NOT IN ('completed','failed','cancelled','terminated'))
    ORDER BY job_id LIMIT 20"""

_HOST_KEYS = "ARRAY['spot_enabled','spot_gpu_slots','spot_gpu_slots_set','spot_min_cents']::text[]"


def _exec(sql: str):
    return lambda conn: conn.execute(text(sql))


def _refuse_live_spot_or_preempted_jobs(conn) -> None:
    rows = conn.execute(text(_LIVE_SPOT_OR_PREEMPTED)).fetchall()
    if rows:
        listed = ", ".join(f"{r[0]} ({r[1]}, {r[2]})" for r in rows)
        raise RuntimeError(
            "Migration 204 refuses to run: these jobs are spot jobs that have not "
            f"ended, or are waiting as preempted: {listed}. End or relaunch them "
            "on demand, then run the migration again."
        )


def _jobs(conn) -> None:
    _refuse_live_spot_or_preempted_jobs(conn)
    conn.execute(text("UPDATE jobs SET pricing_mode = 'on_demand' WHERE pricing_mode = 'spot'"))
    conn.execute(text("ALTER TABLE jobs DROP CONSTRAINT IF EXISTS jobs_pricing_mode_check"))
    conn.execute(
        text(
            "ALTER TABLE jobs ADD CONSTRAINT jobs_pricing_mode_check "
            "CHECK (pricing_mode IN ('on_demand','reserved')) NOT VALID"
        )
    )
    conn.execute(text("ALTER TABLE jobs VALIDATE CONSTRAINT jobs_pricing_mode_check"))
    conn.execute(text("ALTER TABLE jobs DROP COLUMN IF EXISTS spot_rate_micros"))


_ATTEMPT_STATUS_CHECK = (
    "ALTER TABLE job_attempts ADD CONSTRAINT job_attempts_status_check CHECK (status IN ("
    "'reserved','command_pending','lease_offered','lease_claimed','starting',"
    "'running','succeeded','failed','cancelled','lost','fenced'"
)


def _attempts(conn) -> None:
    conn.execute(text("UPDATE job_attempts SET status = 'failed' WHERE status = 'preempted'"))
    conn.execute(
        text("ALTER TABLE job_attempts DROP CONSTRAINT IF EXISTS job_attempts_status_check")
    )
    conn.execute(text(_ATTEMPT_STATUS_CHECK + ")) NOT VALID"))
    conn.execute(text("ALTER TABLE job_attempts VALIDATE CONSTRAINT job_attempts_status_check"))


def _host_payloads(conn) -> None:
    conn.execute(
        text(
            "UPDATE hosts SET payload = payload - " + _HOST_KEYS + " WHERE payload ?| " + _HOST_KEYS
        )
    )


def upgrade():
    # Before anything commits, so a refusal leaves the schema as it was.
    apply_in_own_transactions(
        [("refuse live spot or preempted jobs", _refuse_live_spot_or_preempted_jobs)],
        tables=("jobs",),
    )
    apply_in_own_transactions(
        [
            ("drop preemption plan devices", _exec("DROP TABLE IF EXISTS preemption_plan_devices")),
            ("drop preemption plan victims", _exec("DROP TABLE IF EXISTS preemption_plan_victims")),
            ("drop preemption plans", _exec("DROP TABLE IF EXISTS preemption_plans")),
            ("drop spot prices", _exec("DROP TABLE IF EXISTS spot_prices")),
            ("drop spot price history", _exec("DROP TABLE IF EXISTS spot_price_history")),
        ],
        tables=(
            "preemption_plan_devices",
            "preemption_plan_victims",
            "preemption_plans",
            "spot_prices",
            "spot_price_history",
        ),
    )
    apply_in_own_transactions(
        [("jobs are on demand", _jobs)],
        tables=("jobs",),
    )
    apply_in_own_transactions(
        [("attempts never end preempted", _attempts)],
        tables=("job_attempts",),
    )
    apply_in_own_transactions(
        [
            (
                "offers have no spot terms",
                _exec(
                    "ALTER TABLE gpu_offers DROP COLUMN IF EXISTS spot_enabled, "
                    "DROP COLUMN IF EXISTS spot_min_cents, "
                    "DROP COLUMN IF EXISTS spot_multiplier"
                ),
            ),
        ],
        tables=("gpu_offers",),
    )
    apply_in_own_transactions(
        [
            ("no spot rates", _exec("DELETE FROM gpu_pricing WHERE pricing_mode = 'spot'")),
            (
                "no spot discount on a rate",
                _exec("ALTER TABLE gpu_pricing DROP COLUMN IF EXISTS spot_discount"),
            ),
        ],
        tables=("gpu_pricing",),
    )
    apply_in_own_transactions(
        [
            (
                "no spot discount on a meter",
                _exec("ALTER TABLE usage_meters DROP COLUMN IF EXISTS spot_discount"),
            ),
        ],
        tables=("usage_meters",),
    )
    apply_in_own_transactions(
        [
            (
                "team policies cannot preempt",
                _exec(
                    "ALTER TABLE scheduling_team_policies "
                    "DROP COLUMN IF EXISTS preemption_enabled, "
                    "DROP COLUMN IF EXISTS grace_seconds, "
                    "DROP COLUMN IF EXISTS force_after_deadline"
                ),
            ),
        ],
        tables=("scheduling_team_policies",),
    )
    apply_in_own_transactions(
        [("hosts register no spot terms", _host_payloads)],
        tables=("hosts",),
    )


_PLANS = """CREATE TABLE IF NOT EXISTS preemption_plans (
    plan_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    nominated_job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    nominated_generation BIGINT NOT NULL,
    nominated_spec_hash TEXT NOT NULL,
    host_id TEXT NOT NULL REFERENCES hosts(host_id) ON DELETE CASCADE,
    policy_version TEXT NOT NULL CHECK (policy_version='preemption/v1'),
    team_policy_version INTEGER NOT NULL,
    state TEXT NOT NULL DEFAULT 'stopping' CHECK (state IN
        ('stopping','ready','placed','cancelled')),
    grace_deadline TIMESTAMPTZ NOT NULL,
    nomination_expires_at TIMESTAMPTZ NOT NULL,
    force_after_deadline BOOLEAN NOT NULL,
    checkpoint_policy TEXT NOT NULL DEFAULT 'none' CHECK (checkpoint_policy='none'),
    reason_code TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
)"""
_PLAN_VICTIMS = """CREATE TABLE IF NOT EXISTS preemption_plan_victims (
    plan_id UUID NOT NULL REFERENCES preemption_plans(plan_id) ON DELETE CASCADE,
    attempt_id UUID NOT NULL REFERENCES job_attempts(attempt_id) ON DELETE CASCADE,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    lease_id UUID NOT NULL REFERENCES placement_leases(lease_id) ON DELETE CASCADE,
    fencing_token BIGINT NOT NULL,
    stop_command_id UUID NOT NULL,
    force_command_id UUID,
    released BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY(plan_id,attempt_id)
)"""
_PLAN_DEVICES = """CREATE TABLE IF NOT EXISTS preemption_plan_devices (
    plan_id UUID NOT NULL REFERENCES preemption_plans(plan_id) ON DELETE CASCADE,
    gpu_device_id UUID NOT NULL REFERENCES host_gpu_devices(gpu_device_id) ON DELETE CASCADE,
    held BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY(plan_id,gpu_device_id)
)"""
_SPOT_PRICES = """CREATE TABLE IF NOT EXISTS spot_prices (
    id SERIAL PRIMARY KEY,
    gpu_model TEXT NOT NULL,
    price DOUBLE PRECISION NOT NULL,
    supply INTEGER NOT NULL,
    demand INTEGER NOT NULL,
    computed_at DOUBLE PRECISION NOT NULL
)"""
_SPOT_PRICE_HISTORY = """CREATE TABLE IF NOT EXISTS spot_price_history (
    id BIGSERIAL PRIMARY KEY,
    gpu_model TEXT NOT NULL,
    region TEXT DEFAULT '',
    clearing_price_cents BIGINT NOT NULL,
    supply_count INTEGER DEFAULT 0,
    demand_count INTEGER DEFAULT 0,
    recorded_at DOUBLE PRECISION NOT NULL
)"""


def _downgrade_jobs(conn) -> None:
    conn.execute(text("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS spot_rate_micros BIGINT"))
    conn.execute(text("ALTER TABLE jobs DROP CONSTRAINT IF EXISTS jobs_pricing_mode_check"))
    conn.execute(
        text(
            "ALTER TABLE jobs ADD CONSTRAINT jobs_pricing_mode_check "
            "CHECK (pricing_mode IN ('on_demand','spot','reserved'))"
        )
    )


def _downgrade_attempts(conn) -> None:
    conn.execute(
        text("ALTER TABLE job_attempts DROP CONSTRAINT IF EXISTS job_attempts_status_check")
    )
    conn.execute(text(_ATTEMPT_STATUS_CHECK + ",'preempted'))"))


def downgrade():
    apply_in_own_transactions(
        [
            (
                "team policy preemption columns",
                _exec(
                    "ALTER TABLE scheduling_team_policies "
                    "ADD COLUMN IF NOT EXISTS preemption_enabled BOOLEAN NOT NULL DEFAULT FALSE, "
                    "ADD COLUMN IF NOT EXISTS grace_seconds INTEGER NOT NULL DEFAULT 30 "
                    "CHECK (grace_seconds BETWEEN 1 AND 300), "
                    "ADD COLUMN IF NOT EXISTS force_after_deadline BOOLEAN NOT NULL DEFAULT FALSE"
                ),
            ),
        ],
        tables=("scheduling_team_policies",),
    )
    apply_in_own_transactions(
        [
            (
                "meter spot discount",
                _exec(
                    "ALTER TABLE usage_meters "
                    "ADD COLUMN IF NOT EXISTS spot_discount DOUBLE PRECISION DEFAULT 0"
                ),
            ),
        ],
        tables=("usage_meters",),
    )
    apply_in_own_transactions(
        [
            (
                "rate spot discount",
                _exec(
                    "ALTER TABLE gpu_pricing "
                    "ADD COLUMN IF NOT EXISTS spot_discount DOUBLE PRECISION DEFAULT 0.0"
                ),
            ),
        ],
        tables=("gpu_pricing",),
    )
    apply_in_own_transactions(
        [
            (
                "offer spot terms",
                _exec(
                    "ALTER TABLE gpu_offers "
                    "ADD COLUMN IF NOT EXISTS spot_enabled BOOLEAN NOT NULL DEFAULT TRUE, "
                    "ADD COLUMN IF NOT EXISTS spot_min_cents INTEGER NOT NULL DEFAULT 0, "
                    "ADD COLUMN IF NOT EXISTS spot_multiplier DOUBLE PRECISION DEFAULT 0.6"
                ),
            ),
        ],
        tables=("gpu_offers",),
    )
    apply_in_own_transactions(
        [("attempt status preempted", _downgrade_attempts)],
        tables=("job_attempts",),
    )
    apply_in_own_transactions(
        [("job spot pricing mode", _downgrade_jobs)],
        tables=("jobs",),
    )
    apply_in_own_transactions(
        [
            ("spot prices", _exec(_SPOT_PRICES)),
            (
                "spot prices index",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_spot_prices_model_time "
                    "ON spot_prices (gpu_model, computed_at DESC)"
                ),
            ),
            ("spot price history", _exec(_SPOT_PRICE_HISTORY)),
            (
                "spot price history index",
                _exec(
                    "CREATE INDEX IF NOT EXISTS idx_spot_price_history_model_recorded "
                    "ON spot_price_history (gpu_model, recorded_at DESC)"
                ),
            ),
            ("preemption plans", _exec(_PLANS)),
            (
                "preemption nominated active",
                _exec(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_preemption_nominated_active "
                    "ON preemption_plans(nominated_job_id) WHERE state IN ('stopping','ready')"
                ),
            ),
            ("preemption plan victims", _exec(_PLAN_VICTIMS)),
            (
                "preemption victim active",
                _exec(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_preemption_victim_active "
                    "ON preemption_plan_victims(attempt_id) WHERE NOT released"
                ),
            ),
            ("preemption plan devices", _exec(_PLAN_DEVICES)),
            (
                "preemption device held",
                _exec(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_preemption_device_held "
                    "ON preemption_plan_devices(gpu_device_id) WHERE held"
                ),
            ),
        ],
        tables=(
            "spot_prices",
            "spot_price_history",
            "preemption_plans",
            "preemption_plan_victims",
            "preemption_plan_devices",
            "jobs",
            "hosts",
            "job_attempts",
            "placement_leases",
            "host_gpu_devices",
        ),
    )
