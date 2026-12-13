#!/usr/bin/env bash
# Restore the newest production backup into a disposable PostgreSQL database,
# migrate it with the current application image, assert control-plane
# invariants, and write machine-readable evidence.

set -euo pipefail
umask 077
# Unattended by design (a timer runs it): with no terminal, a missing
# database password made createdb prompt on stdin and hang for good. Any
# prompt now fails at once, and the drill reports why.
exec </dev/null

BACKUP_DIR="${XCELSIOR_BACKUP_DIR:-/var/backups/xcelsior}"
EVIDENCE_DIR="${XCELSIOR_RESTORE_EVIDENCE_DIR:-${BACKUP_DIR}/restore-evidence}"
DEFAULT_DB_ROLE=xcelsior
if [[ -n "${XCELSIOR_POSTGRES_DSN_MIGRATOR:-}" ]]; then
    DEFAULT_DB_ROLE=xcelsior_migrator
fi
APP_DB_ROLE="${XCELSIOR_RESTORE_APP_ROLE:-$DEFAULT_DB_ROLE}"
KEEP_RESTORE_DB="${XCELSIOR_RESTORE_KEEP_DATABASE:-0}"
REQUIRE_CHECKSUM="${XCELSIOR_RESTORE_REQUIRE_CHECKSUM:-1}"
RUN_MIGRATIONS="${XCELSIOR_RESTORE_RUN_MIGRATIONS:-1}"
PROJECT_DIR="${XCELSIOR_PROJECT_DIR:-/opt/xcelsior}"
METRICS_DIR="${XCELSIOR_NODE_EXPORTER_TEXTFILE_DIR:-/var/lib/node_exporter/textfile_collector}"
LOG_PREFIX="[xcelsior-restore-drill]"
started_epoch="$(date +%s)"
remote_input_dir=""
backup_source="local"
target_db=""
temporary_restore_input=""

log() { echo "${LOG_PREFIX} $(date -u '+%Y-%m-%dT%H:%M:%SZ') $*"; }
die() { log "ERROR $*" >&2; exit 1; }

if [[ "${XCELSIOR_DB_ROLES_REQUIRED:-0}" == "1" && -z "${XCELSIOR_POSTGRES_DSN_MIGRATOR:-}" ]]; then
    die "strict-role restore requires XCELSIOR_POSTGRES_DSN_MIGRATOR"
fi
if [[ -n "${XCELSIOR_POSTGRES_DSN_MIGRATOR:-}" && "$APP_DB_ROLE" != "xcelsior_migrator" ]]; then
    die "dedicated migration credential requires xcelsior_migrator restore ownership"
fi

# Administrative libpq tools otherwise silently select the default cluster.
# Read only the configured port as data, preserving an explicit PGPORT override.
if [[ -z "${PGPORT:-}" ]]; then
    PGPORT="${XCELSIOR_POSTGRES_PORT:-}"
    if [[ -z "$PGPORT" && -f "$PROJECT_DIR/.env" ]]; then
        PGPORT="$(python3 - "$PROJECT_DIR/.env" <<'PY'
from pathlib import Path
import sys

value = ''
for raw in Path(sys.argv[1]).read_text().splitlines():
    line = raw.strip()
    if line.startswith('export '):
        line = line[7:].lstrip()
    key, separator, candidate = line.partition('=')
    if separator and key.strip() == 'XCELSIOR_POSTGRES_PORT':
        value = candidate.strip().strip('\"\'')
print(value, end='')
PY
        )"
    fi
    [[ -n "$PGPORT" ]] || die "an explicit PostgreSQL port is required; default cluster refused"
fi
[[ "$PGPORT" =~ ^[0-9]{1,5}$ ]] && (( 10#$PGPORT > 0 && 10#$PGPORT <= 65535 )) ||
    die "invalid PostgreSQL port"
export PGPORT

write_textfile_metric() {
    local filename="$1"
    shift
    if ! mkdir -p "$METRICS_DIR" 2>/dev/null; then
        return 0
    fi
    local temporary
    temporary="$(mktemp "${METRICS_DIR}/.${filename}.XXXXXX")" || return 0
    printf '%s\n' "$@" >"$temporary"
    chmod 0644 "$temporary"
    mv -f "$temporary" "${METRICS_DIR}/${filename}"
}

as_postgres() {
    if [[ "$(id -u)" -eq 0 ]]; then
        runuser -u postgres -- "$@"
    elif [[ "$(id -un)" == "postgres" ]]; then
        "$@"
    else
        die "run as root or postgres so the drill cannot depend on the application role"
    fi
}

cleanup() {
    local status=$?
    trap - EXIT
    if [[ -n "$temporary_restore_input" ]]; then
        rm -f -- "$temporary_restore_input"
    fi
    if [[ -n "$remote_input_dir" ]]; then
        rm -rf -- "$remote_input_dir"
    fi
    if [[ -n "$target_db" ]]; then
        if [[ "$KEEP_RESTORE_DB" == "1" ]]; then
            log "keeping isolated database $target_db for inspection"
        else
            as_postgres dropdb --if-exists "$target_db" >/dev/null 2>&1 || true
        fi
    fi
    if [[ "$status" -ne 0 ]]; then
        write_textfile_metric "xcelsior_restore_failure.prom" \
            "# TYPE xcelsior_restore_last_failure_timestamp_seconds gauge" \
            "xcelsior_restore_last_failure_timestamp_seconds $(date +%s)"
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM

backup_file="${1:-}"
if [[ -z "$backup_file" && -n "${XCELSIOR_OBJECT_STORE_BUCKET:-}" ]]; then
    mkdir -p "$BACKUP_DIR"
    remote_input_dir="$(mktemp -d "${BACKUP_DIR}/.object-restore-XXXXXX")"
    backup_file="$(
        cd "$PROJECT_DIR"
        py="$("$(dirname "${BASH_SOURCE[0]}")/with-runtime-secrets.sh" --print-maintenance-python)"
        "$py" -m api.scripts.object_storage_ops latest-postgres "$remote_input_dir"
    )" || die "off-host download failed"
    backup_source="object_storage"
elif [[ -z "$backup_file" && "${XCELSIOR_OBJECT_STORE_REQUIRED:-0}" == 1 ]]; then
    die "off-host restore is required but no bucket is configured"
fi
if [[ -z "$backup_file" ]]; then
    backup_file="$(
        find "$BACKUP_DIR" -maxdepth 1 -type f -name 'xcelsior_*.dump' \
            -printf '%T@ %p\n' |
            sort -nr |
            awk 'NR == 1 {sub(/^[^ ]+ /, ""); print; exit}'
    )"
fi
[[ -n "$backup_file" ]] || die "no xcelsior backup found in $BACKUP_DIR"

backup_dir_real="$(realpath "${remote_input_dir:-$BACKUP_DIR}")"
backup_real="$(realpath "$backup_file")"
[[ "$(dirname "$backup_real")" == "$backup_dir_real" && "$backup_real" == *.dump ]] ||
    die "backup must be an explicit .dump file directly under $backup_dir_real"
[[ -s "$backup_real" ]] || die "backup is missing or empty: $backup_real"

backup_sha256="$(sha256sum "$backup_real" | awk '{print $1}')"
checksum_file="${backup_real}.sha256"
if [[ -f "$checksum_file" ]]; then
    read -r expected_checksum _ <"$checksum_file"
    [[ "$backup_sha256" == "$expected_checksum" ]] || die "backup checksum verification failed"
elif [[ "$REQUIRE_CHECKSUM" == "1" ]]; then
    die "checksum sidecar is required: $checksum_file"
else
    log "WARNING checksum sidecar is absent"
fi

stamp="$(date -u +%Y%m%d_%H%M%S)"
target_db="xcelsior_restore_${stamp}_$$"
[[ "$target_db" =~ ^xcelsior_restore_[0-9]{8}_[0-9]{6}_[0-9]+$ ]] ||
    die "unsafe generated restore database name"
[[ "$target_db" != "xcelsior" ]] || die "refusing to target the production database"

restore_input="$backup_real"
if [[ "$(id -u)" -eq 0 ]]; then
    temporary_restore_input="$(mktemp /var/lib/postgresql/.xcelsior-restore-XXXXXX.dump)"
    install -m 0400 -o postgres -g postgres "$backup_real" "$temporary_restore_input"
    restore_input="$temporary_restore_input"
fi

log "creating isolated database $target_db"
as_postgres createdb --template=template0 --owner="$APP_DB_ROLE" "$target_db"
log "restoring $(basename "$backup_real")"
as_postgres pg_restore \
    --exit-on-error \
    --no-owner \
    --no-privileges \
    --role="$APP_DB_ROLE" \
    --dbname="$target_db" \
    "$restore_input"

if [[ "$RUN_MIGRATIONS" == "1" ]]; then
    [[ -f "$PROJECT_DIR/docker-compose.yml" ]] ||
        die "docker-compose.yml not found at $PROJECT_DIR"
    [[ -f "$PROJECT_DIR/api/scripts/migrate_restore_database.py" ]] ||
        die "isolated restore migration guard is missing"
    log "migrating restored database with the current API image"
    (
        cd "$PROJECT_DIR"
        migration_environment=()
        if [[ -n "${XCELSIOR_POSTGRES_DSN_MIGRATOR:-}" ]]; then
            # Pass only the variable name in argv; the secret stays in the
            # one-shot environment and is never added to the API service.
            export XCELSIOR_POSTGRES_DSN_MIGRATOR
            migration_environment=(-e XCELSIOR_POSTGRES_DSN_MIGRATOR)
        fi
        docker compose run --rm --no-deps -T \
            "${migration_environment[@]}" \
            api python - "$target_db" < "$PROJECT_DIR/api/scripts/migrate_restore_database.py"
    )
fi

log "checking restored control-plane and ledger invariants"
as_postgres psql --dbname="$target_db" --set=ON_ERROR_STOP=1 <<'SQL'
DO $invariants$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM gpu_device_allocations
        WHERE status = 'active'
        GROUP BY host_id, gpu_device_id
        HAVING count(*) > 1
    ) THEN
        RAISE EXCEPTION 'duplicate active GPU allocation';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM jobs j
        LEFT JOIN job_attempts a ON a.attempt_id = j.active_attempt_id
        WHERE j.active_attempt_id IS NOT NULL
          AND (a.attempt_id IS NULL OR a.job_id <> j.job_id)
    ) THEN
        RAISE EXCEPTION 'job has an invalid active attempt reference';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM job_attempts
        WHERE status IN ('reserved', 'command_pending', 'lease_offered',
                         'lease_claimed', 'starting', 'running')
        GROUP BY job_id
        HAVING count(*) > 1
    ) THEN
        RAISE EXCEPTION 'job has more than one active attempt';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM wallets
        WHERE balance_micros IS NULL
           OR total_deposited_micros IS NULL
           OR total_spent_micros IS NULL
           OR total_refunded_micros IS NULL
    ) THEN
        RAISE EXCEPTION 'wallet has an unprojected exact-money value';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM ledger_transactions t
        JOIN ledger_postings p USING (tx_id)
        GROUP BY t.tx_id, t.amount_micros
        HAVING sum(p.amount_micros) <> 0
            OR coalesce(sum(p.amount_micros) FILTER (
                   WHERE p.account IN ('customer_paid', 'customer_platform',
                                       'customer_unfunded')), 0) <> t.amount_micros
    ) THEN
        RAISE EXCEPTION 'ledger transaction does not balance';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM wallets w
        LEFT JOIN (
            SELECT t.customer_id,
                   coalesce(sum(p.amount_micros) FILTER (WHERE p.account = 'customer_paid'), 0) AS paid,
                   coalesce(sum(p.amount_micros) FILTER (WHERE p.account = 'customer_platform'), 0) AS platform,
                   coalesce(sum(p.amount_micros) FILTER (WHERE p.account = 'customer_unfunded'), 0) AS unfunded
            FROM ledger_transactions t
            JOIN ledger_postings p USING (tx_id)
            GROUP BY t.customer_id
        ) l ON l.customer_id = w.customer_id
        WHERE w.paid_credit_micros <> coalesce(l.paid, 0)
           OR w.platform_credit_micros <> coalesce(l.platform, 0)
           OR w.unfunded_credit_micros <> coalesce(l.unfunded, 0)
    ) THEN
        RAISE EXCEPTION 'wallet credit differs from its ledger postings';
    END IF;
END
$invariants$;
SQL

schema_revision="$(
    as_postgres psql --dbname="$target_db" --tuples-only --no-align \
        --command='SELECT version_num FROM alembic_version'
)"
schema_revision="${schema_revision//[[:space:]]/}"
[[ -n "$schema_revision" ]] || die "restored database has no Alembic revision"

read -r users wallets transactions jobs hosts invoices <<<"$(
    as_postgres psql --dbname="$target_db" --tuples-only --no-align --field-separator=' ' \
        --command='SELECT
            (SELECT count(*) FROM users),
            (SELECT count(*) FROM wallets),
            (SELECT count(*) FROM ledger_transactions),
            (SELECT count(*) FROM jobs),
            (SELECT count(*) FROM hosts),
            (SELECT count(*) FROM invoices)'
)"

completed_epoch="$(date +%s)"
duration_seconds=$((completed_epoch - started_epoch))
mkdir -p "$EVIDENCE_DIR"
evidence_file="${EVIDENCE_DIR}/${stamp}.json"
python3 - "$evidence_file" <<PY
import json
from pathlib import Path

evidence = {
    "completed_at": "$(date -u '+%Y-%m-%dT%H:%M:%SZ')",
    "backup_file": "$(basename "$backup_real")",
    "backup_sha256": "$backup_sha256",
    "backup_source": "$backup_source",
    "schema_revision": "$schema_revision",
    "duration_seconds": $duration_seconds,
    "invariants": {
        "exclusive_gpu_allocations": True,
        "active_attempt_references": True,
        "one_active_attempt_per_job": True,
        "exact_wallet_projection": True,
    },
    "row_counts": {
        "users": int("$users"),
        "wallets": int("$wallets"),
        "ledger_transactions": int("$transactions"),
        "jobs": int("$jobs"),
        "hosts": int("$hosts"),
        "invoices": int("$invoices"),
    },
}
target = Path("$evidence_file")
temporary = target.with_suffix(".tmp")
temporary.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
temporary.chmod(0o600)
temporary.replace(target)
PY

write_textfile_metric "xcelsior_restore_success.prom" \
    "# TYPE xcelsior_restore_last_success_timestamp_seconds gauge" \
    "xcelsior_restore_last_success_timestamp_seconds $(date +%s)" \
    "# TYPE xcelsior_restore_duration_seconds gauge" \
    "xcelsior_restore_duration_seconds ${duration_seconds}" \
    "# TYPE xcelsior_restore_over_recovery_target gauge" \
    "xcelsior_restore_over_recovery_target $((duration_seconds >= 1800))"
log "PASS revision=$schema_revision duration=${duration_seconds}s evidence=$evidence_file"
