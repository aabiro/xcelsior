#!/usr/bin/env bash
# Post-merge / post-deploy smoke — billing, authz, lifecycle, OAuth machine, OTEL.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# This file is api/scripts/post_merge_smoke.sh; the repository root is two up.
# (It said one up after the api/ package was extracted, so the smoke ran from
# api/, found no tests and imported nothing.)
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_DIR"

# The same interpreter run-tests.sh uses: the uv-managed .venv, even over a
# virtualenv the calling shell has active. On 2026-12-12 a deploy run from a
# shell with another project's venv active stopped here on "No module named
# 'docker'", after the release was live, and the synthetic gate never ran.
if [[ -d .venv ]]; then
  # shellcheck source=/dev/null
  source .venv/bin/activate
elif [[ -z "${VIRTUAL_ENV:-}" ]]; then
  if [[ -d venv ]]; then
    # shellcheck source=/dev/null
    source venv/bin/activate
  elif command -v uv >/dev/null 2>&1; then
    uv sync --frozen
    # shellcheck source=/dev/null
    source .venv/bin/activate
  else
    echo "✗ The post-merge smoke needs the project's .venv (uv sync --frozen, or link the checkout's .venv here)." >&2
    exit 1
  fi
fi
if [[ ! -f .env.test ]]; then
  echo "✗ The post-merge smoke needs .env.test in ${PROJECT_DIR} (the tests run on the test database)." >&2
  exit 1
fi

export CI="${CI:-true}"
export XCELSIOR_ENV="${XCELSIOR_ENV:-test}"

# Modules import each other by bare name: a script needs the search path
# pytest gets from pyproject.toml.
PROJECT_PYTHONPATH="$(python - <<'PY'
import pathlib, tomllib
root = pathlib.Path.cwd()
paths = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]["pythonpath"]
print(":".join(str((root / p).resolve()) for p in paths))
PY
)"
export PYTHONPATH="${PROJECT_DIR}:${PROJECT_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"

echo "▸ Regenerating public OpenAPI spec…"
python api/scripts/generate_public_openapi.py

PYTEST_TARGETS=(tests/test_*_coverage.py)
PYTEST_TARGETS+=(
  tests/test_resource_access_control.py
  tests/test_lifecycle.py
  "tests/test_instance_flow.py::TestWalletEmptyStopStart::test_stop_and_start"
  tests/test_oauth_migration.py::TestOAuthMigrationSecurity
  tests/test_telemetry_and_encrypted_volumes.py::TestOpenTelemetryIntegration
  tests/test_telemetry_and_encrypted_volumes.py::TestOpenTelemetryGracefulDegradation
  tests/test_worker_agent_allowlist.py
)

echo "▸ Post-merge smoke (pytest)…"
python -m pytest "${PYTEST_TARGETS[@]}" -q --tb=line "$@"

if [[ -x ./run-tests.sh ]]; then
  echo "▸ Serverless regression suite…"
  ./run-tests.sh serverless -q --tb=line
fi

if [[ -f .env.test ]]; then
  set -a
  # shellcheck source=/dev/null
  source .env.test
  set +a
fi

if [[ -n "${OTEL_EXPORTER_OTLP_ENDPOINT:-}" ]]; then
  echo "▸ OTEL endpoint configured: ${OTEL_EXPORTER_OTLP_ENDPOINT}"
  if command -v curl >/dev/null 2>&1; then
    host_port="${OTEL_EXPORTER_OTLP_ENDPOINT#*://}"
    host="${host_port%%:*}"
    if curl -sf "http://${host}:16686" >/dev/null 2>&1; then
      echo "✓ Jaeger UI reachable at http://${host}:16686"
    else
      echo "⚠ Jaeger UI not reachable (collector may still accept OTLP on 4317)"
    fi
  fi
else
  echo "⚠ OTEL_EXPORTER_OTLP_ENDPOINT unset — spans in-process only (see docs/OBSERVABILITY.md)"
fi

echo "✓ Post-merge smoke finished"
