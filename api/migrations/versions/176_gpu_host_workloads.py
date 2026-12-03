"""GPU host workloads: a GPU shared with its host's own work, by one broker.

* `host_gpu_devices.host_reserved_mb` — VRAM the host reserves for resident
  services on a shared GPU (api/docs/shared-gpu-scheduler.md). What placement
  may give work is the card less this (`allocatable_vram_mb`).
* `host_workload_leases` / `host_workload_mb` — the host's own leased or
  declared work on the device, as last observed. Shared, not outside use.
* `host_unyielding_mb` — the part of that work the broker cannot ask to yield
  (declared work, leases that cannot yield). Exclusive work is not placed
  beside it: it would only wait.
* `owner_busy` — the host's work ignored a request to yield, outran its
  declared hold, or a resident service holds more than it reserved: the device
  takes no new work until it clears.
* `gpu_draining` — the host asked for the card back from long work: running
  work finishes, nothing new is placed.

Written on every observation by
`control_plane.physical_inventory.sync_physical_inventory` from agent 2.4.7;
zero and false when the GPU is not shared, or the agent does not report it.

Expand only: NOT NULL DEFAULT columns, which PostgreSQL adds without a table
rewrite, and which the previous release ignores. Placement domain. One
idempotent unit through `lock_safe`; `downgrade` drops the columns.
"""

from sqlalchemy import text

from migrations.lock_safe import apply_in_own_transactions

revision = "176"
down_revision = "175"
branch_labels = None
depends_on = None


def _add(conn):
    conn.execute(
        text(
            "ALTER TABLE host_gpu_devices"
            " ADD COLUMN IF NOT EXISTS host_reserved_mb INTEGER NOT NULL DEFAULT 0"
            " CHECK (host_reserved_mb >= 0),"
            " ADD COLUMN IF NOT EXISTS host_workload_leases INTEGER NOT NULL DEFAULT 0"
            " CHECK (host_workload_leases >= 0),"
            " ADD COLUMN IF NOT EXISTS host_workload_mb INTEGER NOT NULL DEFAULT 0"
            " CHECK (host_workload_mb >= 0),"
            " ADD COLUMN IF NOT EXISTS host_unyielding_mb INTEGER NOT NULL DEFAULT 0"
            " CHECK (host_unyielding_mb >= 0),"
            " ADD COLUMN IF NOT EXISTS owner_busy BOOLEAN NOT NULL DEFAULT false,"
            " ADD COLUMN IF NOT EXISTS gpu_draining BOOLEAN NOT NULL DEFAULT false"
        )
    )


def _drop(conn):
    conn.execute(
        text(
            "ALTER TABLE host_gpu_devices"
            " DROP COLUMN IF EXISTS host_reserved_mb,"
            " DROP COLUMN IF EXISTS host_workload_leases,"
            " DROP COLUMN IF EXISTS host_workload_mb,"
            " DROP COLUMN IF EXISTS host_unyielding_mb,"
            " DROP COLUMN IF EXISTS owner_busy,"
            " DROP COLUMN IF EXISTS gpu_draining"
        )
    )


def upgrade():
    apply_in_own_transactions(
        [("host_gpu_devices host workloads", _add)],
        tables=("host_gpu_devices",),
    )


def downgrade():
    apply_in_own_transactions(
        [("host_gpu_devices host workloads", _drop)],
        tables=("host_gpu_devices",),
    )
