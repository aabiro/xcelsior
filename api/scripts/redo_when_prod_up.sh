#!/usr/bin/env bash
# Re-run all production verification after origin/SSH recovery.
# Last blocked: 2026-06-05 — Cloudflare 522, SSH timeout to 149.28.121.61.
#
# Usage:
#   bash scripts/redo_when_prod_up.sh          # full suite
#   bash scripts/redo_when_prod_up.sh --quick  # post-deploy + hydration only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
REMOTE_USER="${XCELSIOR_DEPLOY_USER:-root}"
REMOTE_HOST="${XCELSIOR_DEPLOY_HOST:-46.225.20.97}"
SSH_KEY="${XCELSIOR_SSH_KEY:-$HOME/.ssh/xcelsior}"
BASE="${AUDIT_BASE:-https://xcelsior.ca}"
QUICK=false
[[ "${1:-}" == "--quick" ]] && QUICK=true

log() { echo "[redo-prod] $*"; }
fail() { echo "[redo-prod] FAIL: $*" >&2; exit 1; }

# The production server's mesh address; unset, there is no fallback past the public site.
TAILSCALE_ORIGIN_IP="${AUDIT_ORIGIN_IP:-}"
USE_TAILSCALE_ORIGIN=false

log "Checking public health ($BASE)..."
PUB_CODE="$(curl -sf -m 25 -o /dev/null -w '%{http_code}' "$BASE/healthz" 2>/dev/null || echo 000)"
if [[ "$PUB_CODE" == "200" ]]; then
  log "Public OK ($PUB_CODE)"
else
  [[ -n "$TAILSCALE_ORIGIN_IP" ]] || fail "Public healthz=$PUB_CODE, and AUDIT_ORIGIN_IP (the production server's mesh address) is not set to try the origin"
  log "Public healthz returned $PUB_CODE — trying Tailscale origin ($TAILSCALE_ORIGIN_IP)..."
  TS_CODE="$(curl -skf -m 15 --resolve "xcelsior.ca:443:${TAILSCALE_ORIGIN_IP}" \
    -o /dev/null -w '%{http_code}' "$BASE/healthz" 2>/dev/null || echo 000)"
  TS_API="$(curl -sf -m 10 -o /dev/null -w '%{http_code}' "http://${TAILSCALE_ORIGIN_IP}:9501/healthz" 2>/dev/null || echo 000)"
  if [[ "$TS_CODE" == "200" || "$TS_API" == "200" ]]; then
    export AUDIT_ORIGIN_IP="$TAILSCALE_ORIGIN_IP"
    USE_TAILSCALE_ORIGIN=true
    log "Origin reachable via Tailscale (nginx=$TS_CODE api=$TS_API) — audits use AUDIT_ORIGIN_IP"
  else
    fail "Public healthz=$PUB_CODE and Tailscale origin unreachable (nginx=$TS_CODE api=$TS_API)"
  fi
fi

if ssh -i "$SSH_KEY" -o ConnectTimeout=15 -o BatchMode=yes "$REMOTE_USER@$REMOTE_HOST" "echo ok" &>/dev/null; then
  ORIGIN_CODE="$(ssh -i "$SSH_KEY" "$REMOTE_USER@$REMOTE_HOST" \
    "curl -sf -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:9501/healthz" 2>/dev/null || echo 000)"
  log "SSH OK — origin API healthz: $ORIGIN_CODE"
elif [[ -n "$TAILSCALE_ORIGIN_IP" ]] && ssh -i "$SSH_KEY" -o ConnectTimeout=15 -o BatchMode=yes "$REMOTE_USER@$TAILSCALE_ORIGIN_IP" "echo ok" &>/dev/null; then
  REMOTE_HOST="$TAILSCALE_ORIGIN_IP"
  ORIGIN_CODE="$(ssh -i "$SSH_KEY" "$REMOTE_USER@$REMOTE_HOST" \
    "curl -sf -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:9501/healthz" 2>/dev/null || echo 000)"
  log "SSH via Tailscale IP OK — origin API healthz: $ORIGIN_CODE"
else
  log "SSH unreachable — continuing with HTTP audits only"
fi

cd "$PROJECT_DIR"

log "1/5 post-deploy (51 checks)..."
node scripts/post_deploy_audit_check.mjs > /tmp/post-deploy-check.json
node -e "const j=require('/tmp/post-deploy-check.json'); if(j.summary.failed) process.exit(1); console.log('  ', j.summary)"

log "2/5 CLI coverage (51 commands)..."
node scripts/audit_cli_coverage.mjs > /tmp/cli-coverage.json
node -e "const j=require('/tmp/cli-coverage.json'); if(j.summary.failed) process.exit(1); console.log('  ', j.summary)"

log "3/5 hydration repro..."
if [[ "$USE_TAILSCALE_ORIGIN" == "true" ]]; then
  BASE_URL="$BASE" AUDIT_ORIGIN_IP="$TAILSCALE_ORIGIN_IP" node frontend/scripts/hydration-repro.mjs
else
  BASE_URL="$BASE" node frontend/scripts/hydration-repro.mjs
fi

if [[ -f "$PROJECT_DIR/.env.audit" ]]; then
  log "4/5 dashboard audit..."
  bash scripts/run_audit_dashboard.sh
else
  log "4/5 dashboard audit — SKIP (no .env.audit; run: bash scripts/provision_audit_user.sh)"
fi

if [[ "$QUICK" == "true" ]]; then
  log "5/5 perf MCP — skipped (--quick)"
else
  if [[ -f /tmp/xcelsior-audit/audit-performance.mjs ]]; then
    log "5/5 F-003 perf MCP..."
    CHROME_DEVTOOLS_MCP_NO_USAGE_STATISTICS=1 CI=true \
      node /tmp/xcelsior-audit/audit-performance.mjs
  else
    log "5/5 perf MCP — SKIP (/tmp/xcelsior-audit/audit-performance.mjs missing)"
  fi
fi

log "Updating re-audit report..."
REVERIFY_JSON=/tmp/post-deploy-check.json node scripts/generate_reaudit_report.mjs 2>/dev/null || \
  log "generate_reaudit_report.mjs skipped (manual doc may be newer)"

log "Done. Artifacts:"
echo "  /tmp/post-deploy-check.json"
echo "  /tmp/cli-coverage.json"
echo "  /tmp/xcelsior-audit/raw/dashboard-all.json (if dashboard ran)"
echo "  /tmp/xcelsior-audit/raw/perf-all.json (if perf ran)"
