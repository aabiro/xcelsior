#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$script_dir/../.." && pwd)"

# Maintenance jobs run this interpreter. An explicit path wins; otherwise the
# project venv. A missing file used to show up only as a timer that never
# started, so this says so and records it.
maintenance_python() {
    local root="${PROJECT_DIR:-$project_dir}"
    local chosen="${XCELSIOR_MAINTENANCE_PYTHON:-$root/.venv/bin/python}"
    if [[ -x "$chosen" ]]; then
        printf '%s\n' "$chosen"
        return 0
    fi
    echo "maintenance interpreter is missing: $chosen" >&2
    local metrics="${XCELSIOR_NODE_EXPORTER_TEXTFILE_DIR:-/var/lib/node_exporter/textfile_collector}"
    if mkdir -p "$metrics" 2>/dev/null; then
        local temporary
        temporary="$(mktemp "${metrics}/.xcelsior_maintenance_interpreter.XXXXXX")" || temporary=""
        if [[ -n "$temporary" ]]; then
            printf '%s\n' \
                "# TYPE xcelsior_maintenance_interpreter_missing gauge" \
                "xcelsior_maintenance_interpreter_missing 1" >"$temporary"
            chmod 0644 "$temporary" || true
            mv -f "$temporary" "${metrics}/xcelsior_maintenance_interpreter.prom" || true
        fi
    fi
    if [[ -n "${XCELSIOR_TG_TOKEN:-}" && -n "${XCELSIOR_TG_CHAT_ID:-}" ]]; then
        curl -s -X POST "https://api.telegram.org/bot${XCELSIOR_TG_TOKEN}/sendMessage" \
            -d chat_id="$XCELSIOR_TG_CHAT_ID" \
            --data-urlencode "text=Xcelsior maintenance interpreter is missing: $chosen" \
            >/dev/null 2>&1 || true
    fi
    return 1
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 0
fi

if [[ "${1:-}" == "--print-maintenance-python" ]]; then
    maintenance_python
    exit
fi

if [[ "${1:-}" == "--maintenance-python" ]]; then
    shift
    py="$(maintenance_python)"
    set -- "$py" "$@"
fi

if [[ -n "${XCELSIOR_RUNTIME_SECRET_ID:-}" || -e /etc/xcelsior/runtime-secret-id ||
    "${XCELSIOR_USE_RUNTIME_BREAK_GLASS:-0}" == 1 ]]; then
    py="$(maintenance_python)"
    exec "$py" "$script_dir/with_runtime_secrets.py" "$@"
fi
exec "$@"
