"""Usage meters record what their customers were charged.

Provider settlement pays a job only when its usage meter equals its wallet
charges. Two kinds of job could never pass, and every reader of
`usage_meters` (revenue dashboards, usage pages, receipts) undercounted them:

* **Serverless workers.** The meter was priced like a VM's, from the attempt's
  running report at the host's list rate; the serverless biller charges from
  the worker's allocation (model download and load included) at the endpoint's
  price, blended with tokens and capped by its budget. Production 2026-12-08:
  five workers, e.g. b27ea01e $0.0728 charged against $0.0012 metered. From
  this release `control_plane.attempt_billing.sync_serverless_meter` keeps the
  meter equal to the charged slices; this sets the existing meters the same
  way: window from the worker's allocation, total from the job's
  `serverless_gpu` slices that stand `charged` (a slice refunded because the
  run failed on the platform's side is left out, as on the invoice).

* **Jobs billed before per-attempt meters** (June to 17 October 2026 on
  production). They have charged `gpu` billing cycles and no meter. Each gets
  one meter, `legacy-cycles:<job_id>`, built from those cycles, only where
  the cycles sum exactly to the job's wallet charges, on one host, for one
  customer. A job whose charges have no cycles (a19bcfea) is left alone: there
  is no usage evidence to meter.

Data only, billing domain, two idempotent units through `lock_safe`. The
runtime floor stays at 178: no code needs these rows. `downgrade` deletes the
`legacy-cycles:` meters; the serverless meters keep their corrected values,
since the old ones were wrong.
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "179"
down_revision = "178"
branch_labels = None
depends_on = None


def _serverless_meters(conn):
    conn.execute(text("""
        UPDATE usage_meters m
           SET started_at = w.allocated_at,
               duration_sec = CASE WHEN m.completed_at > 0
                   THEN round(GREATEST(m.completed_at - w.allocated_at, 0)::numeric, 2)
                   ELSE m.duration_sec END,
               gpu_seconds = CASE WHEN m.completed_at > 0
                   THEN round((GREATEST(m.completed_at - w.allocated_at, 0)
                               * GREATEST(COALESCE(w.gpu_count, 1), 1))::numeric, 2)
                   ELSE m.gpu_seconds END,
               base_rate_per_hour =
                   (j.spec->'serverless_billing_quote'->>'rate_per_gpu_micros')::numeric
                   * GREATEST(COALESCE(w.gpu_count, 1), 1) / 1000000,
               spot_discount = 0,
               total_cost_micros = COALESCE((
                   SELECT SUM(b.amount_micros) FROM billing_cycles b
                    WHERE b.job_id = m.job_id AND b.resource_type = 'serverless_gpu'
                      AND b.status = 'charged'), 0)
          FROM jobs j, serverless_workers w
         WHERE j.job_id = m.job_id AND j.spec->>'job_type' = 'serverless_worker'
           AND w.scheduler_job_id = m.job_id AND w.attempt_id::text = m.attempt_id
           AND w.host_id = m.host_id AND w.allocated_at > 0
        """))


def _legacy_meters(conn):
    conn.execute(text("""
        INSERT INTO usage_meters (
            meter_id, job_id, host_id, owner, started_at, completed_at,
            duration_sec, gpu_seconds, gpu_model, vram_gb, gpu_utilization_pct,
            xcu_score, country, province, trust_tier, base_rate_per_hour,
            spot_discount, pricing_mode, total_cost_micros, created_at,
            attempt_id, pricing_snapshot)
        SELECT 'legacy-cycles:' || c.job_id, c.job_id, c.host_id, c.customer_id,
               c.started, c.ended, round(c.seconds::numeric, 2),
               round((c.seconds * CASE WHEN COALESCE(j.spec->>'num_gpus',
                                                     j.payload->>'num_gpus') ~ '^[1-9][0-9]{0,3}$'
                                       THEN COALESCE(j.spec->>'num_gpus',
                                                     j.payload->>'num_gpus')::int
                                       ELSE 1 END)::numeric, 2),
               COALESCE(NULLIF(c.gpu_model, ''), h.payload->>'gpu_model', ''), 0, 0, 0,
               COALESCE(h.country, ''), COALESCE(h.province, ''), 'community', c.rate, 0,
               c.pricing_mode, c.micros, c.ended, NULL, '{}'::jsonb
          FROM (SELECT b.job_id, MIN(b.host_id) AS host_id,
                       MIN(b.customer_id) AS customer_id,
                       MIN(b.period_start) AS started, MAX(b.period_end) AS ended,
                       SUM(b.duration_seconds) AS seconds, SUM(b.amount_micros) AS micros,
                       MAX(b.gpu_model) AS gpu_model, MAX(b.rate_per_hour) AS rate,
                       MIN(COALESCE(b.pricing_mode, 'on_demand')) AS pricing_mode,
                       COUNT(DISTINCT b.host_id) AS hosts,
                       COUNT(DISTINCT b.customer_id) AS customers
                  FROM billing_cycles b
                 WHERE b.resource_type = 'gpu' AND b.status = 'charged'
                 GROUP BY b.job_id) c
          JOIN jobs j ON j.job_id = c.job_id
          LEFT JOIN hosts h ON h.host_id = c.host_id
         WHERE c.hosts = 1 AND c.customers = 1 AND c.micros > 0
           AND NOT EXISTS (SELECT 1 FROM usage_meters m WHERE m.job_id = c.job_id)
           AND NOT EXISTS (SELECT 1 FROM job_attempts a WHERE a.job_id = c.job_id)
           AND c.micros = (SELECT -SUM(t.amount_micros) FROM wallet_transactions t
                            WHERE t.job_id = c.job_id AND t.tx_type = 'charge')
           AND NOT EXISTS (SELECT 1 FROM wallet_transactions t
                            WHERE t.job_id = c.job_id AND t.tx_type = 'charge'
                              AND (t.customer_id <> c.customer_id OR t.amount_micros >= 0))
        ON CONFLICT (meter_id) DO NOTHING
        """))


def _drop_legacy_meters(conn):
    conn.execute(text("DELETE FROM usage_meters WHERE meter_id LIKE 'legacy-cycles:%'"))


def upgrade():
    apply_in_own_transactions(
        [
            ("usage_meters serverless charges", _serverless_meters),
            ("usage_meters legacy cycles", _legacy_meters),
        ],
        tables=("usage_meters",),
    )


def downgrade():
    apply_in_own_transactions(
        [("usage_meters legacy cycles", _drop_legacy_meters)],
        tables=("usage_meters",),
    )
