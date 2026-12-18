#!/usr/bin/env bash
# Deterministic from-empty PostgreSQL bootstrap (Alembic head).
#
# Single ordered path to Alembic head without restoring a schema dump:
# alembic upgrade head is the schema authority (creates agent_commands etc.).
# Launches are priced from the live price book, which an admin publishes
# (/api/admin/price-book); this writes no rates.
#
# Usage:
#   XCELSIOR_POSTGRES_DSN=postgresql://user:pass@host:5432/empty_db \
#     bash scripts/bootstrap_pg_from_empty.sh
#
# Env (same resolution as migrations/env.py / db.resolve_postgres_dsn):
#   XCELSIOR_POSTGRES_DSN | XCELSIOR_PG_DSN | DATABASE_URL
#   PGPASSWORD when using libpq tools for optional checks
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[[ "$(basename "$ROOT")" == "api" ]] && ROOT="$(dirname "$ROOT")"
export PYTHONPATH="$ROOT/archive:$ROOT/billing:$ROOT/workers:$ROOT/auth:$ROOT/hosts:$ROOT/privacy:$ROOT/api:$ROOT/core:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

echo "from-empty bootstrap: alembic upgrade head"
if command -v uv >/dev/null 2>&1 && [[ -f "$ROOT/uv.lock" ]]; then
  uv run alembic upgrade head
elif [[ -x "$ROOT/.venv/bin/alembic" ]]; then
  "$ROOT/.venv/bin/alembic" upgrade head
else
  alembic upgrade head
fi

echo "from-empty bootstrap: done"
