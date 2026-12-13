#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Xcelsior — Test Runner
# ─────────────────────────────────────────────────────────────────────────────
# Usage:
#   ./run-tests.sh              Run full suite (excludes e2e live)
#   ./run-tests.sh quick        Run fast unit tests only (~15s)
#   ./run-tests.sh ai           Run AI assistant tests
#   ./run-tests.sh billing      Run billing + payment tests
#   ./run-tests.sh security     Run security + privacy
#   ./run-tests.sh slurm        Run Slurm/HPC tests
#   ./run-tests.sh api          Run API + integration tests
#   ./run-tests.sh infra        Run scheduler, db, events, worker
#   ./run-tests.sh e2e          Run e2e tests (NOT live)
#   ./run-tests.sh live         Run live e2e (requires running server)
#   ./run-tests.sh <file>       Run a specific test file
#   ./run-tests.sh -k "pattern" Pass-through to pytest -k
#
# Options (prepend before target):
#   -v / --verbose              Show full output
#   -x / --failfast             Stop on first failure
#   -s                          Show print output (no capture)
#   --coverage                  Run with coverage report
#   -n N / --numprocesses N     Run on N parallel workers; -n 0 runs serially
#
# Parallel runs (pytest-xdist): the suite and the targets of several files run
# on worker processes, each on a Postgres database of its own copied from a
# migrated template (tests/_parallel_db.py). The default is half the CPUs, at
# most 8, and fewer when memory is short; XCELSIOR_TEST_WORKERS or -n sets it.
# A single file (ai, e2e, live, or a path) runs serially unless -n says
# otherwise: a file runs on one worker either way.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate the uv-managed .venv, even over a virtualenv the calling shell has
# active: another project's venv runs the suite on the wrong packages. Without
# a .venv, an active virtualenv is used, else legacy venv/.
if [[ -d ".venv" ]]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
elif [[ -z "${VIRTUAL_ENV:-}" ]]; then
    if [[ -d "venv" ]]; then
        # shellcheck disable=SC1091
        source venv/bin/activate
    elif command -v uv >/dev/null 2>&1; then
        uv sync --frozen 2>/dev/null || uv sync
        # shellcheck disable=SC1091
        source .venv/bin/activate
    fi
fi

# ── Defaults ──────────────────────────────────────────────────────────────
PYTEST_ARGS=()
EXTRA_ARGS=()
TARGET=""
WORKERS="${XCELSIOR_TEST_WORKERS:-}"

# ── Parse arguments ──────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        -v|--verbose)   EXTRA_ARGS+=("-v" "--tb=long"); shift ;;
        -x|--failfast)  EXTRA_ARGS+=("-x"); shift ;;
        -s)             EXTRA_ARGS+=("-s"); shift ;;
        --coverage)     EXTRA_ARGS+=("--cov=." "--cov-report=term-missing" "--cov-report=html"); shift ;;
        -k)             EXTRA_ARGS+=("-k" "$2"); shift 2 ;;
        -k=*)           EXTRA_ARGS+=("-k" "${1#-k=}"); shift ;;
        -n|--numprocesses) WORKERS="$2"; shift 2 ;;
        -n=*|--numprocesses=*) WORKERS="${1#*=}"; shift ;;
        -*)             EXTRA_ARGS+=("$1"); shift ;;
        *)              TARGET="$1"; shift ;;
    esac
done

# ── Target mapping ───────────────────────────────────────────────────────
case "${TARGET}" in
    ""|full)
        PYTEST_ARGS=(tests/ --ignore=tests/test_e2e_live.py)
        echo "▸ Running full test suite (excluding live e2e)…"
        ;;
    quick)
        PYTEST_ARGS=(
            tests/test_api.py
            tests/test_db.py
            tests/test_scheduler.py
            tests/test_billing.py
            tests/test_security.py
        )
        echo "▸ Running quick unit tests…"
        ;;
    ai)
        PYTEST_ARGS=(tests/test_ai_assistant.py)
        WORKERS="${WORKERS:-0}"  # one file
        echo "▸ Running AI assistant tests…"
        ;;
    billing)
        PYTEST_ARGS=(
            tests/test_billing.py
            tests/test_payment_flows.py
            tests/test_invoices_sla.py
            tests/test_bitcoin.py
        )
        echo "▸ Running billing & payment tests…"
        ;;
    security)
        PYTEST_ARGS=(
            tests/test_security.py
            tests/test_privacy.py
            tests/test_verification.py
            tests/test_billing_security_sweep.py
            tests/test_instance_auth_sweep.py
            tests/test_resource_access_control.py
            tests/test_app_security_sweep.py
        )
        echo "▸ Running security & compliance tests…"
        ;;
    slurm|hpc)
        PYTEST_ARGS=(
            tests/test_slurm_adapter.py
            tests/test_slurm_ui.py
        )
        echo "▸ Running Slurm/HPC tests…"
        ;;
    api)
        PYTEST_ARGS=(
            tests/test_api.py
            tests/test_integration.py
            tests/test_v2_integration.py
            tests/test_persistent_auth.py
            tests/test_password_marketplace.py
        )
        echo "▸ Running API & integration tests…"
        ;;
    infra)
        PYTEST_ARGS=(
            tests/test_scheduler.py
            tests/test_db.py
            tests/test_db_migrations.py
            tests/test_events.py
            tests/test_worker_agent.py
            tests/test_nvml_telemetry.py
        )
        echo "▸ Running infrastructure tests…"
        ;;
    marketplace)
        PYTEST_ARGS=(
            tests/test_marketplace_v2.py
            tests/test_inference_store.py
            tests/test_inference_volumes.py
            tests/test_artifacts.py
            tests/test_reputation.py
        )
        echo "▸ Running marketplace tests…"
        ;;
    serverless)
        PYTEST_ARGS=(
            tests/test_serverless_repo.py
            tests/test_serverless_service.py
            tests/test_serverless_routes.py
            tests/test_serverless_tenancy.py
            tests/test_serverless_autoscaler.py
            tests/test_serverless_billing.py
            tests/test_serverless_limits_webhooks.py
            tests/test_serverless_streams.py
            tests/test_serverless_observability.py
            tests/test_serverless_worker_sdk.py
            tests/test_serverless_agent_integration.py
            tests/test_serverless_openai_compat.py
            tests/test_serverless_idempotency.py
            tests/test_serverless_queue_recovery.py
            tests/test_serverless_security.py
            tests/test_serverless_feature.py
        )
        echo "▸ Running serverless tests…"
        ;;
    volumes)
        PYTEST_ARGS=(
            tests/test_team_tenancy_sweep.py
            tests/test_volumes.py
            tests/test_volumes_endpoints_coverage.py
            tests/test_volume_api.py
            tests/test_volume_db.py
            tests/test_volume_encryption.py
            tests/test_volume_integration.py
            tests/test_volume_nfs.py
        )
        echo "▸ Running volume + team tenancy tests…"
        ;;
    e2e)
        PYTEST_ARGS=(tests/test_e2e.py)
        WORKERS="${WORKERS:-0}"  # one file
        echo "▸ Running e2e tests (offline)…"
        ;;
    live)
        PYTEST_ARGS=(tests/test_e2e_live.py)
        WORKERS="${WORKERS:-0}"  # one file
        echo "▸ Running LIVE e2e tests (requires running server)…"
        ;;
    phases)
        PYTEST_ARGS=(
            tests/test_marketplace_and_sla_features.py
            tests/test_failover_and_checkpoint_features.py
            tests/test_telemetry_and_encrypted_volumes.py
            tests/test_host_verification_features.py
        )
        echo "▸ Running phase feature tests…"
        ;;
    *)
        # If it's a file path, use it directly
        # One file runs on one worker either way, so it runs serially
        # unless -n or XCELSIOR_TEST_WORKERS asks for workers.
        WORKERS="${WORKERS:-0}"
        if [[ -f "$TARGET" ]]; then
            PYTEST_ARGS=("$TARGET")
            echo "▸ Running $TARGET…"
        elif [[ -f "tests/$TARGET" ]]; then
            PYTEST_ARGS=("tests/$TARGET")
            echo "▸ Running tests/$TARGET…"
        elif [[ -f "tests/test_${TARGET}.py" ]]; then
            PYTEST_ARGS=("tests/test_${TARGET}.py")
            echo "▸ Running tests/test_${TARGET}.py…"
        else
            echo "✗ Unknown target: $TARGET"
            echo "  Run ./run-tests.sh --help or see script header for usage."
            exit 1
        fi
        ;;
esac

# ── Workers ──────────────────────────────────────────────────────────────
#
# Half the CPUs, at most 8, and no more than the available memory carries at
# 1.5 GB a worker. A worker imports the whole suite to collect it and peaked
# near 0.6 GB in an 8-worker run, before its Postgres connections; the rest is
# room for whatever else the machine runs. Each worker also holds its own
# connections, which is the other reason for the cap.
if [[ -z "$WORKERS" ]]; then
    cpus="$(nproc 2>/dev/null || echo 2)"
    mem_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
    WORKERS=$(( cpus / 2 ))
    (( WORKERS > 8 )) && WORKERS=8
    if (( mem_kb > 0 )); then
        by_memory=$(( mem_kb / 1572864 ))
        (( by_memory < WORKERS )) && WORKERS=$by_memory
    fi
    (( WORKERS < 1 )) && WORKERS=1
fi
if ! [[ "$WORKERS" =~ ^[0-9]+$ ]]; then
    echo "✗ -n takes a number of workers (0 runs serially), not '$WORKERS'."
    exit 1
fi

# ── Bring the test database to head ──────────────────────────────────────
#
# `scripts/setup_pytest_db.sh` builds `xcelsior_pytest` from a schema-only dump
# and then *stamps* `alembic_version`. It does not run migrations, and nothing
# called it again afterwards — so the database was provisioned once and drifted
# from that moment. Because it is stamped rather than migrated, `alembic upgrade
# head` reported success while doing nothing.
#
# The result was that **no migration was ever exercised by this suite**: every
# test ran against the schema as it stood when someone last ran the setup
# script. On 2026-08-07 the database was at `099` while the repository head was
# `100`, and the only reason anyone noticed was a new test that happened to
# assert on the schema.
#
# So the suite migrates its own database before running. `tests/
# test_the_test_database_is_at_head.py` stays as the backstop for anyone
# invoking pytest directly.
TEST_DSN="$(python - <<'PYEOF'
import os
from dotenv import load_dotenv
for candidate in (".env.test", ".env"):
    if os.path.exists(candidate):
        load_dotenv(candidate, override=False)
print(os.environ.get("XCELSIOR_POSTGRES_DSN") or os.environ.get("DATABASE_URL") or "")
PYEOF
)"
if [[ -n "$TEST_DSN" && "$WORKERS" -gt 0 ]]; then
    # A parallel run never uses the run's database: each worker copies the
    # template, so the template is what must be at head. It is created when
    # missing, even under XCELSIOR_SKIP_TEST_DB_MIGRATE, which only skips
    # migrating one that exists.
    echo "▸ Bringing the parallel run's template database to head…"
    if ! TEMPLATE_DSN="$(PYTHONPATH="$SCRIPT_DIR" python -m tests._parallel_db template "$TEST_DSN")"; then
        echo "✗ Could not prepare the template database the workers copy."
        echo "  Run serially with -n 0 to use the run's own database instead."
        exit 1
    fi
    export XCELSIOR_TEST_TEMPLATE_DSN="$TEMPLATE_DSN"
elif [[ -z "${XCELSIOR_SKIP_TEST_DB_MIGRATE:-}" ]]; then
    if [[ -n "$TEST_DSN" ]]; then
        echo "▸ Migrating the test database to head…"
        # `alembic upgrade head` is a no-op once there, so this costs a
        # connection on every run and nothing else.
        if ! XCELSIOR_POSTGRES_DSN="$TEST_DSN" PYTHONPATH="$SCRIPT_DIR" \
             alembic upgrade head >/dev/null 2>&1; then
            echo "✗ Could not migrate the test database to head."
            echo "  The suite would run against a stale schema, so it is not starting."
            echo "  Retry with output:"
            echo "      XCELSIOR_POSTGRES_DSN='<test dsn>' PYTHONPATH=\$PWD alembic upgrade head"
            exit 1
        fi
    else
        echo "⚠ No test database DSN resolved; skipping the migration step."
    fi
fi

# ── Run ──────────────────────────────────────────────────────────────────
if [[ "$WORKERS" -gt 0 ]]; then
    echo "▸ $WORKERS parallel workers (-n 0 runs serially)"
fi
python -m pytest "${PYTEST_ARGS[@]}" "${EXTRA_ARGS[@]}" -n "$WORKERS" -q --tb=short -p no:sugar -p no:rich
