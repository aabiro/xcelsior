#!/usr/bin/env bash
# Xcelsior Deployment Script
# Automates deployment to production VPS (xcelsior.ca)
#
# Usage:
#   ./scripts/deploy.sh              # Full deploy (build + restart)
#   ./scripts/deploy.sh --quick      # Quick deploy (pull + restart, no rebuild)
#   ./scripts/deploy.sh --setup      # First-time setup (install deps, SSL, nginx)
#   ./scripts/deploy.sh --rollback   # Rollback to previous version

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
[[ "$(basename "$PROJECT_DIR")" == "api" ]] && PROJECT_DIR="$(dirname "$PROJECT_DIR")"
DEPLOY_DIR="/opt/xcelsior"
REMOTE_USER="${XCELSIOR_DEPLOY_USER:-root}"
REMOTE_HOST="${XCELSIOR_DEPLOY_HOST:-46.225.20.97}"
DOMAIN="xcelsior.ca"
BACKUP_DIR="/opt/xcelsior-backups"

# ── Environment Selection ─────────────────────────────────────────────
# .env       = production config (deployed to VPS)
# .env.test  = test config (used locally for testing)
TARGET_ENV="${XCELSIOR_TARGET_ENV:-prod}"

resolve_env() {
    case "$TARGET_ENV" in
        prod|production)
            TARGET_ENV="prod"
            ENV_FILE="$PROJECT_DIR/.env"
            ;;
        test|testing)
            TARGET_ENV="test"
            ENV_FILE="$PROJECT_DIR/.env.test"
            ;;
        *)
            error "Unknown environment: $TARGET_ENV. Use 'prod' or 'test'."
            ;;
    esac

    if [[ ! -f "$ENV_FILE" ]]; then
        error "Environment file not found: $ENV_FILE"
    fi
    log "Environment: ${BOLD}$TARGET_ENV${NC} ($ENV_FILE)"
}

# ── Colors ────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

log() { echo -e "${CYAN}[$(date '+%H:%M:%S')]${NC} $1"; }
success() { echo -e "${GREEN}✓${NC} $1"; }
warn() { echo -e "${YELLOW}⚠${NC} $1"; }
error() { echo -e "${RED}✗${NC} $1"; exit 1; }

# ── Helper Functions ──────────────────────────────────────────────────
SSH_KEY="${XCELSIOR_SSH_KEY:-$HOME/.ssh/xcelsior}"
WORKER_MODE_FILE="${XCELSIOR_WORKER_MODE_FILE:-$HOME/.xcelsior/worker.mode}"
SSH_CONTROL_PATH="${XCELSIOR_SSH_CONTROL_PATH:-$HOME/.ssh/cm-xcelsior-%r@%h:%p}"
DEPLOY_SYNC_MODE="${XCELSIOR_DEPLOY_SYNC:-rsync}"  # rsync (fast) | tarball (legacy)
DEPLOY_TIMING="${XCELSIOR_DEPLOY_TIMING:-0}"
DEPLOY_COMPRESS_MODE="${XCELSIOR_DEPLOY_COMPRESS:-zstd}"  # zstd | gzip | none
DEPLOY_BUILD_CACHE="${XCELSIOR_DEPLOY_BUILD_CACHE:-1}"
DOCKER_BUILD_CACHE_DIR="${XCELSIOR_DOCKER_BUILD_CACHE_DIR:-/opt/xcelsior-backups/docker-build-cache}"
DEPLOY_ALLOW_MULTI_PRIMARY="${XCELSIOR_DEPLOY_ALLOW_MULTI_PRIMARY:-0}"
declare -a DEPLOY_SYNC_HOSTS=()
declare -a MIRROR_SYNC_PIDS=()
declare -gA REMOTE_DEPLOY_HASHES=()
RSYNC_COMPRESS_OPTS=()
_DEPLOY_STEP_TS=0

_deploy_pkg_binary() {
    case "$1" in
        zstd) printf '%s' "zstd" ;;
        pigz) printf '%s' "pigz" ;;
        rsync) printf '%s' "rsync" ;;
        *) error "Unknown deploy package: $1" ;;
    esac
}

_deploy_pkg_apt_name() {
    case "$1" in
        zstd|pigz|rsync) printf '%s' "$1" ;;
        *) error "Unknown deploy package: $1" ;;
    esac
}

_deploy_packages_for_compress_mode() {
    local -n _out=$1
    _out=()
    case "$DEPLOY_COMPRESS_MODE" in
        none) _out=(rsync) ;;
        gzip) _out=(pigz rsync) ;;
        zstd) _out=(zstd pigz rsync) ;;
        *) error "Unknown XCELSIOR_DEPLOY_COMPRESS=$DEPLOY_COMPRESS_MODE (use zstd, gzip, or none)" ;;
    esac
}

_apt_install_missing() {
    local pkgs=("$@")
    local missing=() pkg bin
    for pkg in "${pkgs[@]}"; do
        bin=$(_deploy_pkg_binary "$pkg")
        command -v "$bin" >/dev/null 2>&1 || missing+=("$(_deploy_pkg_apt_name "$pkg")")
    done
    [[ ${#missing[@]} -eq 0 ]] && return 0
    if command -v apt-get >/dev/null 2>&1; then
        log "Installing deploy packages: ${missing[*]}"
        sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${missing[@]}"
        return 0
    fi
    if command -v brew >/dev/null 2>&1; then
        log "Installing deploy packages via brew: ${missing[*]}"
        brew install "${missing[@]}"
        return 0
    fi
    error "Missing deploy packages: ${missing[*]}. Install with apt or brew."
}

_remote_apt_install_missing() {
    local host="$1"
    shift
    local pkgs=("$@")
    ssh_cmd_host "$host" "PACKAGES='${pkgs[*]}' bash -s" <<'EOF'
set -euo pipefail
missing=()
for pkg in $PACKAGES; do
    case "$pkg" in
        zstd) command -v zstd >/dev/null 2>&1 || missing+=("zstd") ;;
        pigz) command -v pigz >/dev/null 2>&1 || missing+=("pigz") ;;
        rsync) command -v rsync >/dev/null 2>&1 || missing+=("rsync") ;;
    esac
done
if [[ ${#missing[@]} -eq 0 ]]; then
    exit 0
fi
if ! command -v apt-get >/dev/null 2>&1; then
    echo "Missing packages on remote and apt-get unavailable: ${missing[*]}" >&2
    exit 1
fi
sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${missing[@]}"
EOF
}

ensure_local_deploy_tools() {
    local -a pkgs=()
    _deploy_packages_for_compress_mode pkgs
    _apt_install_missing "${pkgs[@]}"
}

ensure_remote_deploy_tools() {
    local host="${1:-$REMOTE_HOST}"
    local -a pkgs=()
    _deploy_packages_for_compress_mode pkgs
    _remote_apt_install_missing "$host" "${pkgs[@]}"
}

ensure_all_remote_deploy_tools() {
    ensure_remote_deploy_tools "$REMOTE_HOST"
    local host
    for host in "${DEPLOY_SYNC_HOSTS[@]}"; do
        [[ "$host" == "$REMOTE_HOST" ]] && continue
        ensure_remote_deploy_tools "$host"
    done
}

init_deploy_compress() {
    case "$DEPLOY_COMPRESS_MODE" in
        auto) DEPLOY_COMPRESS_MODE=zstd ;;
        zstd|gzip|none) ;;
        *) error "Unknown XCELSIOR_DEPLOY_COMPRESS=$DEPLOY_COMPRESS_MODE (use zstd, gzip, or none)" ;;
    esac
}

_parse_csv_hosts() {
    local raw="$1"
    local -n _out=$2
    _out=()
    [[ -z "$raw" ]] && return 0
    local part
    local IFS=','
    for part in $raw; do
        part="${part#"${part%%[![:space:]]*}"}"
        part="${part%"${part##*[![:space:]]}"}"
        [[ -n "$part" ]] && _out+=("$part")
    done
}

init_deploy_targets() {
    _parse_csv_hosts "${XCELSIOR_DEPLOY_SYNC_HOSTS:-}" DEPLOY_SYNC_HOSTS
    if [[ "$DEPLOY_ALLOW_MULTI_PRIMARY" == "1" && -n "${XCELSIOR_DEPLOY_TARGETS:-}" ]]; then
        local -a extra_targets=()
        _parse_csv_hosts "$XCELSIOR_DEPLOY_TARGETS" extra_targets
        local host
        for host in "${extra_targets[@]}"; do
            if [[ "$host" != "$REMOTE_HOST" ]]; then
                DEPLOY_SYNC_HOSTS+=("$host")
            fi
        done
    fi
}

init_rsync_compress() {
    RSYNC_COMPRESS_OPTS=()
    case "$DEPLOY_COMPRESS_MODE" in
        none) ;;
        gzip) RSYNC_COMPRESS_OPTS=(--compress) ;;
        zstd) RSYNC_COMPRESS_OPTS=(--compress --compress-choice=zstd) ;;
    esac
    if [[ ${#RSYNC_COMPRESS_OPTS[@]} -gt 0 ]]; then
        log "Rsync wire compression: ${DEPLOY_COMPRESS_MODE} (${RSYNC_COMPRESS_OPTS[*]})"
    fi
}

_select_tar_compress() {
    local -n _compressor=$1
    local -n _ext=$2
    case "$DEPLOY_COMPRESS_MODE" in
        none)
            _compressor=(cat)
            _ext=tar
            ;;
        gzip)
            _compressor=(pigz -1)
            _ext=gz
            ;;
        zstd)
            _compressor=(zstd -3 -T0)
            _ext=zst
            ;;
    esac
}

remote_docker_build_prefix() {
    if [[ "$DEPLOY_BUILD_CACHE" == "1" ]]; then
        printf 'export DOCKER_BUILDKIT=1 COMPOSE_DOCKER_CLI_BUILD=1 BUILDKIT_PROGRESS=plain; mkdir -p %q; ' "$DOCKER_BUILD_CACHE_DIR"
    else
        printf 'export DOCKER_BUILDKIT=1 COMPOSE_DOCKER_CLI_BUILD=1; '
    fi
}

_deploy_mark() {
    [[ "$DEPLOY_TIMING" == "1" ]] || return 0
    local now
    now=$(date +%s)
    if [[ "$_DEPLOY_STEP_TS" -gt 0 ]]; then
        log "⏱ step ${1:-done} took $((now - _DEPLOY_STEP_TS))s"
    fi
    _DEPLOY_STEP_TS=$now
}

# RequestTTY=no: steps that feed a script on stdin (`ssh_cmd << EOF`, no
# command) made ssh ask for a terminal and print "Pseudo-terminal will not be
# allocated because stdin is not a terminal" for each one. Nothing here is
# interactive, so never ask.
SSH_BASE_OPTS=(
    -i "$SSH_KEY"
    -o RequestTTY=no
    -o StrictHostKeyChecking=accept-new
    -o ControlMaster=auto
    -o ControlPersist=15m
    -o ControlPath="$SSH_CONTROL_PATH"
    -o Compression=no
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=4
)

RSYNC_BASE_OPTS=(
    -az
    --partial
    --human-readable
    --omit-dir-times
    --no-perms
    --no-owner
    --no-group
)

RSYNC_EXCLUDES=(
    --exclude='.git'
    --exclude='__pycache__'
    --exclude='.pytest_cache'
    --exclude='venv'
    --exclude='.venv'
    --exclude='/scripts/agent-signing.key'
    --exclude='/api/scripts/agent-signing.key'
    --exclude='node_modules'
    --exclude='.next'
    --exclude='*.db'
    --exclude='*.db-*'
    --exclude='*.log'
    --exclude='data'
    --exclude='/artifacts'
    --exclude='/archive/artifacts'
    # Every `.env*` file except the templates. Excluding only `.env` shipped the
    # rest on every deploy — `.env.bak.*` backups of production's own env,
    # `.env.staging.secrets`, the worker envs — into /opt/xcelsior and, through
    # an equally narrow .dockerignore, into the production images. Order
    # matters: rsync applies the first rule that matches.
    --include='.env*.example'
    --exclude='.env*'
    # macOS AppleDouble sidecars. `.gitignore` hides them locally, but this is
    # rsync, not git — so they were shipped to the VPS and baked into the image,
    # where `compileall` fails on them with "source code string cannot contain
    # null bytes". Harmless (the step is `|| true` and nothing imports them) but it
    # is junk in a production artifact, and it is why they kept reappearing in the
    # tree after being deleted locally.
    --exclude='._*'
    --exclude='/desktop'
    --exclude='/api/desktop'
    --exclude='checkpoints'
    --exclude='.cursor'
    --exclude='terminals'
    # Local-only material that git ignores or doesn't track, but rsync would
    # ship: research notes and reports written into the checkout, and the
    # Slurm kit's site values (tailnet addresses), built packages, run results
    # and rehearsal work dir, which holds a throwaway SSH private key. The
    # repository is public; none of this belongs on the production host.
    # Keep in step with sync_code_tarball and .dockerignore (tested).
    --exclude='/reports'
    --exclude='/research_notes'
    --exclude='/hpc/slurm-local/site.env'
    --exclude='/hpc/slurm-local/debs'
    --exclude='/hpc/slurm-local/results'
    --exclude='/hpc/slurm-local/rehearsal/.work'
)

# Every .env* file under DIR except the templates, one ./path per line: the
# tar transport's equivalent of RSYNC_EXCLUDES' --include/--exclude pair. tar
# can't re-include, and excluding only `.env` shipped `.env.bak.*` backups of
# production's env whenever a deploy fell back to the tarball.
_tar_env_excludes() {
    (cd "$1" && find . \( -name .git -o -name node_modules -o -name .venv -o -name venv \) -prune \
        -o -name '.env*' ! -name '*.example' -print)
}

_remote_target() {
    local host="${1:-$REMOTE_HOST}"
    printf '%s@%s' "$REMOTE_USER" "$host"
}

_rsync_shell() {
    # shellcheck disable=SC2068
    printf 'ssh'
    for opt in "${SSH_BASE_OPTS[@]}"; do
        printf ' %q' "$opt"
    done
}

_rsync_shell_for_host() {
    printf 'ssh'
    for opt in "${SSH_BASE_OPTS[@]}"; do
        printf ' %q' "$opt"
    done
}

cleanup_ssh_mux() {
    ssh -O exit -o ControlPath="$SSH_CONTROL_PATH" -i "$SSH_KEY" "$(_remote_target)" >/dev/null 2>&1 || true
}

trap cleanup_ssh_mux EXIT

switch_local_worker() {
    local mode="$1"
    if [[ ! -x "$SCRIPT_DIR/switch_worker_env.sh" ]]; then
        warn "switch_worker_env.sh missing — worker not switched to $mode"
        return 0
    fi
    log "Switching local GPU worker -> ${BOLD}$mode${NC}..."
    if bash "$SCRIPT_DIR/switch_worker_env.sh" "$mode"; then
        success "Local worker configured for $mode"
    else
        warn "Worker switch to $mode failed (sudo may be required)"
    fi
}

ensure_prod_worker_if_test() {
    if [[ -f "$WORKER_MODE_FILE" ]] && [[ "$(tr -d '[:space:]' <"$WORKER_MODE_FILE")" == "test" ]]; then
        switch_local_worker prod
    fi
}

open_ssh_mux() {
    open_ssh_mux_host "$REMOTE_HOST"
}

open_ssh_mux_host() {
    local host="${1:-$REMOTE_HOST}"
    ssh "${SSH_BASE_OPTS[@]}" "$(_remote_target "$host")" "true" >/dev/null
}

open_ssh_mux_all() {
    open_ssh_mux_host "$REMOTE_HOST"
    local host
    for host in "${DEPLOY_SYNC_HOSTS[@]}"; do
        [[ "$host" == "$REMOTE_HOST" ]] && continue
        open_ssh_mux_host "$host" &
    done
    wait
}

ssh_cmd() {
    if [[ -n "${DEPLOY_RELEASE_COMPOSE_FILES:-}" ]]; then
        local quoted_files
        printf -v quoted_files '%q' "$DEPLOY_RELEASE_COMPOSE_FILES"
        ssh_cmd_host "$REMOTE_HOST" "export COMPOSE_FILE=$quoted_files; $*"
        return
    fi
    ssh_cmd_host "$REMOTE_HOST" "$@"
}

ssh_cmd_host() {
    local host="$1"
    shift
    if [[ "$REMOTE_USER" == root ]]; then
        ssh "${SSH_BASE_OPTS[@]}" "$(_remote_target "$host")" "$@"
    elif [[ $# -eq 0 ]]; then
        ssh "${SSH_BASE_OPTS[@]}" "$(_remote_target "$host")" "sudo -n bash -s"
    else
        # Keep redirects, pipelines and stdin-fed scripts inside the privileged
        # shell. The SSH login itself remains the configured non-root account.
        local command
        printf -v command '%q' "$*"
        ssh "${SSH_BASE_OPTS[@]}" "$(_remote_target "$host")" "sudo -n bash -c $command"
    fi
}

scp_file() {
    scp_file_host "$REMOTE_HOST" "$1" "$2"
}

scp_file_host() {
    local host="$1" src="$2" dest="$3"
    scp "${SSH_BASE_OPTS[@]}" "$src" "$(_remote_target "$host"):$dest"
}

rsync_to_host() {
    local host="$1" src="$2" dest="$3"
    shift 3
    local remote_rsync=rsync
    [[ "$REMOTE_USER" == root ]] || remote_rsync='sudo -n rsync'
    rsync "${RSYNC_BASE_OPTS[@]}" "${RSYNC_COMPRESS_OPTS[@]}" --rsync-path="$remote_rsync" "$@" \
        -e "$(_rsync_shell_for_host)" "$src" "$(_remote_target "$host"):$dest"
}

rsync_to_remote() {
    rsync_to_host "$REMOTE_HOST" "$@"
}

get_env_value() {
    local key="$1"
    python3 - "$ENV_FILE" "$key" <<'PY'
import sys

path, key = sys.argv[1], sys.argv[2]
value = ""
with open(path, "r", encoding="utf-8") as fh:
    for raw in fh:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() != key:
            continue
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        value = v
        break
print(value, end="")
PY
}

resolve_api_base_url() {
    local base
    base=$(get_env_value "XCELSIOR_BASE_URL")
    if [[ -z "$base" ]]; then
        base=$(get_env_value "NEXT_PUBLIC_API_URL")
    fi
    if [[ -z "$base" ]]; then
        base="https://$DOMAIN"
    fi
    printf '%s' "${base%/}"
}

resolve_api_token() {
    local token
    token=$(get_env_value "XCELSIOR_API_TOKEN")
    [[ -n "$token" ]] || error "XCELSIOR_API_TOKEN missing from $ENV_FILE (required for deployment maintenance API calls)"
    printf '%s' "$token"
}

api_request() {
    local method="$1" path="$2" body="${3:-}"
    local base token
    base=$(resolve_api_base_url)
    token=$(resolve_api_token)

    if [[ -n "$body" ]]; then
        curl -fsS -X "$method" \
            -H "Authorization: Bearer $token" \
            -H "Content-Type: application/json" \
            -d "$body" \
            "$base$path"
    else
        curl -fsS -X "$method" \
            -H "Authorization: Bearer $token" \
            "$base$path"
    fi
}

host_maintenance_summary() {
    local host_id="$1"
    api_request GET "/host/$host_id/maintenance"
}

drain_worker_host() {
    local host_id="$1"
    log "Draining worker host $host_id..."
    api_request POST "/host/$host_id/drain" >/dev/null
    success "Host $host_id marked draining"
}

undrain_worker_host() {
    local host_id="$1"
    log "Undraining worker host $host_id..."
    api_request POST "/host/$host_id/undrain" >/dev/null
    success "Host $host_id restored to schedulable state"
}

guard_worker_host() {
    local host_id="$1"
    local summary
    summary=$(host_maintenance_summary "$host_id") || error "Failed to fetch maintenance status for $host_id"

    python3 - "$host_id" "$summary" <<'PY'
import json
import sys

host_id = sys.argv[1]
summary = json.loads(sys.argv[2])
status = summary.get("status", "unknown")
interactive_count = int(summary.get("active_interactive_instances", 0) or 0)
serverless_count = int(summary.get("active_serverless_workers", 0) or 0)

print(f"Host: {host_id}")
print(f"Status: {status}")
print(f"Active interactive instances: {interactive_count}")
for item in summary.get("interactive_instances", []):
    print(f"- {item.get('job_id')} {item.get('status')} {item.get('name')}")
print(f"Active serverless workers: {serverless_count}")
for item in summary.get("serverless_workers", []):
    print(f"- {item.get('job_id')} {item.get('status')} {item.get('name')}")

if status != "draining":
    print("Unsafe: host is not drained", file=sys.stderr)
    raise SystemExit(2)
if interactive_count > 0:
    print("Unsafe: interactive instances are still active", file=sys.stderr)
    raise SystemExit(3)
if serverless_count > 0:
    print("Unsafe: serverless workers are still active", file=sys.stderr)
    raise SystemExit(4)
PY
    success "Host $host_id is safe for maintenance"
}

repair_nginx_systemd() {
    # Ensure nginx is managed by systemd (not an orphan master from a failed start).
    log "Repairing nginx systemd unit..."
    ssh_cmd << 'EOF'
set -e
if systemctl is-active --quiet nginx; then
  echo "nginx already active under systemd"
  exit 0
fi
if [ -f /var/run/nginx.pid ]; then
  sudo kill -QUIT "$(cat /var/run/nginx.pid)" 2>/dev/null || true
fi
sleep 2
sudo pkill -QUIT nginx 2>/dev/null || true
sleep 1
sudo systemctl reset-failed nginx 2>/dev/null || true
sudo systemctl start nginx
systemctl is-active --quiet nginx
EOF
    success "nginx running under systemd"
}

# Reads nginx.conf on stdin. True only for an *active* top-level include of the
# router — a commented-out line is the state before the cutover, not after it.
nginx_conf_includes_tls_router() {
    grep -Eq '^[[:space:]]*include[[:space:]]+[^;#]*stream-tls-router\.conf[[:space:]]*;'
}

install_nginx_configs() {
    log "Installing nginx site configs..."
    _deploy_mark "nginx-start"

    # The repo's vhosts are written for the SNI-passthrough ingress (8444 with
    # `proxy_protocol`, behind `stream-tls-router.conf`). On 2026-10-05 this
    # function installed them as written onto a host with no router:
    # xcelsior.ca left 443 and answered "400 No required SSL certificate" for
    # twelve minutes. The response was to hold every nginx install until the
    # ingress cutover, and production's vhosts then drifted from the repo with
    # each release (a connection cap refusing ordinary page loads, an error
    # page pointing at a missing file, a stale headscale certificate).
    #
    # So the vhosts are rendered for the topology this host actually has, with
    # the API and MCP upstreams pointed at the colours live right now (the
    # blue-green swaps edit the installed file, so the repo's "9500 primary"
    # would otherwise route to a drained replica). The installer backs up what
    # is serving, and restores it if `nginx -t` fails or xcelsior.ca/healthz
    # does not answer 200 through nginx afterwards.
    local topology=direct
    if ssh_cmd "cat /etc/nginx/nginx.conf" | nginx_conf_includes_tls_router; then
        topology=router
    fi
    local api_live mcp_live rendered nginx_dir
    api_live=$(read_remote_api_colour)
    mcp_live=$(read_remote_mcp_colour)
    rendered=$(mktemp -d)
    nginx_dir="$PROJECT_DIR/api/nginx"
    [[ -d "$nginx_dir" ]] || nginx_dir="$PROJECT_DIR/nginx"
    python3 "$SCRIPT_DIR/render_nginx_vhosts.py" "$nginx_dir" "$rendered" \
        --topology "$topology" --api-live "$api_live" --mcp-live "$mcp_live" \
        || { rm -rf "$rendered"; error "Could not render the nginx vhosts"; }
    log "Vhosts rendered for the $topology ingress (API live: $api_live, MCP live: $mcp_live)"

    ssh_cmd "rm -rf /tmp/xcelsior-nginx && mkdir -p /tmp/xcelsior-nginx"
    rsync_to_remote "$rendered/" "/tmp/xcelsior-nginx/" --include='*.conf' --include='check_ingress_policy.py' --exclude='*'
    rm -rf "$rendered"

    # headscale / headscale-http are installed here too. hs.xcelsior.ca uses a
    # Let's Encrypt certificate issued on this host by DNS-01 (1624d67), so it
    # renews whichever host the record points at.
    ssh_cmd "bash -s" < "$SCRIPT_DIR/install_nginx_vhosts.sh" \
        || error "Nginx install failed; the previous vhosts were restored and are serving"
    _deploy_mark "nginx-done"
    success "Nginx configs installed"
}

# ── Production env is authoritative ──────────────────────────────────
# A production deploy used to copy the deploying machine's `.env` over
# `/opt/xcelsior/.env`. That file is also the developer's local config, so the
# deploy shipped whatever the laptop held. 67a16fa stopped it on 2026-10-05
# (Stripe sandbox over live, SPIFFE_STRICT and the alert routing were the
# drift then); b8c6d21f restored the copy on 2026-10-18. By 2026-11-02 the local
# file lacked 49 production keys (Redis password, audit signing keys, agent
# gateway secret, SPIRE) and pointed the database DSNs at the local database,
# so the next deploy would have taken production down.
#
# So a prod deploy keeps production's `.env`, and changing it is an explicit
# act on the host. Drift is reported by key name only, and the comparison runs
# *on the host*: the local side sends SHA-256 digests of its values, never the
# values, and production's file never leaves the box.
#
# The frontend is built from the local file's `NEXT_PUBLIC_*` values, so a
# public key that differs from production, or that only the local file has, is
# refused rather than reported: every browser would get it. A public key only
# production has is fine when the frontend build takes it, because compose
# fills unpassed build args from production's `.env` on the host.
#
# XCELSIOR_DEPLOY_PUSH_LOCAL_ENV=1 restores the copy, for when replacing
# production's config from the local file really is the intent.
guard_prod_env() {
    [[ "${TARGET_ENV:-}" == "prod" && -n "${ENV_FILE:-}" ]] || return 0
    [[ -z "${PROD_ENV_GUARDED:-}" ]] || return 0
    PROD_ENV_GUARDED=1

    if [[ "${XCELSIOR_DEPLOY_PUSH_LOCAL_ENV:-0}" == "1" ]]; then
        warn "XCELSIOR_DEPLOY_PUSH_LOCAL_ENV=1 — $ENV_FILE will REPLACE the production .env"
        return 0
    fi

    SKIP_PROD_ENV_PUSH=1
    local report prod_only built key
    report=$(env_digests "$ENV_FILE" | ssh_cmd "python3 -c '$(env_drift_remote_py)' /opt/xcelsior/.env") \
        || error "Could not compare the local .env with production's"
    printf '%s\n' "$report" | sed -n 's/^REPORT //p'
    if printf '%s\n' "$report" | grep -q '^PUBLIC_DRIFT '; then
        error "NEXT_PUBLIC_* values differ from production; the frontend would ship them. Reconcile the local .env first."
    fi
    prod_only=$(printf '%s\n' "$report" | sed -n 's/^PUBLIC_PROD_ONLY //p')
    if [[ -n "$prod_only" ]]; then
        built=$(frontend_build_arg_names) || error "Could not read the frontend build args from docker-compose.yml"
        while read -r key; do
            grep -qxF "$key" <<<"$built" \
                || error "$key is only in production's .env and the frontend build does not take it, so the bundle would ship without it."
        done <<<"$prod_only"
    fi
    success "Production .env kept as-is (local .env not pushed)"
}

# Slurm on a production deploy.
#
# Every deploy ships the ledger migration, the adapter, and the profile file,
# and leaves placement off. XCELSIOR_DEPLOY_SLURM_PLACEMENT=1 is the only way
# this script writes XCELSIOR_SLURM_PLACEMENT=1. Compose forwards that line into
# the scheduler, so a leftover value would place jobs. Charging is not a flag
# here: no deploy starts settle_finished_attempt. This function does not write
# a cluster key and does not print the env file.
rewrite_slurm_placement_env() {
    local file="$1"
    local flag="${XCELSIOR_DEPLOY_SLURM_PLACEMENT:-0}"
    case "$flag" in
        0|false|no|off) flag=0 ;;
        1|true|yes|on) flag=1 ;;
        *)
            echo "XCELSIOR_DEPLOY_SLURM_PLACEMENT must be 0 or 1" >&2
            return 2
            ;;
    esac
    python3 - "$file" "$flag" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
flag = sys.argv[2]
if not path.is_file():
    print("slurm_placement missing_env")
    raise SystemExit(0)
original = path.read_text(encoding="utf-8")
kept = []
for line in original.splitlines(keepends=True):
    body = line.strip()
    key = body[7:] if body.startswith("export ") else body
    if key.startswith("XCELSIOR_SLURM_PLACEMENT="):
        continue
    kept.append(line)
text = "".join(kept)
if flag == "1":
    if text and not text.endswith("\n"):
        text += "\n"
    text += "XCELSIOR_SLURM_PLACEMENT=1\n"
if text != original:
    path.write_text(text, encoding="utf-8")
print("slurm_placement", "on" if flag == "1" else "off")
PY
}

apply_slurm_placement_policy() {
    local flag="${XCELSIOR_DEPLOY_SLURM_PLACEMENT:-0}"
    case "$flag" in
        0|false|no|off) flag=0 ;;
        1|true|yes|on) flag=1 ;;
        *) error "XCELSIOR_DEPLOY_SLURM_PLACEMENT must be 0 or 1" ;;
    esac
    if [[ "$flag" == "1" ]]; then
        log "Slurm placement flag is on for this deploy"
    else
        log "Slurm placement stays off for this deploy"
    fi
    ssh_cmd "XCELSIOR_DEPLOY_SLURM_PLACEMENT=$flag bash -s" <<EOF || error "Could not apply the Slurm placement policy"
$(declare -f rewrite_slurm_placement_env)
rewrite_slurm_placement_env ${DEPLOY_DIR}/.env
EOF
}

# Build args of the frontend image; compose fills the ones not passed from the
# host's `.env`.
frontend_build_arg_names() {
    python3 - "$PROJECT_DIR/docker-compose.yml" <<'PY'
import sys

import yaml

args = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["services"]["frontend"]["build"].get("args") or {}
print("\n".join(args if isinstance(args, dict) else (a.split("=", 1)[0] for a in args)))
PY
}

# `key<TAB>sha256(value)` per line. Values never leave this function's pipe.
# The Anthropic credential is rotated by its owner directly; it is not
# processed here, even as a digest.
env_digests() {
    python3 - "$1" <<'PY'
import hashlib
import re
import sys

skip = re.compile(r"ANTHROPIC", re.IGNORECASE)
with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
    for line in handle:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if skip.search(key):
            continue
        value = value.strip().strip('"').strip("'")
        print(f"{key}\t{hashlib.sha256(value.encode()).hexdigest()}")
PY
}

# Runs on the host: local digests on stdin, production's file read in place.
# Single-quote free, because it travels inside `python3 -c '...'`.
env_drift_remote_py() {
    cat <<'PY'
import hashlib, re, sys
skip = re.compile(r"ANTHROPIC", re.IGNORECASE)
local = dict(l.rstrip("\n").split("\t", 1) for l in sys.stdin if "\t" in l)
prod = {}
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    k, v = line.split("=", 1)
    k = k.strip()
    if skip.search(k):
        continue
    prod[k] = hashlib.sha256(v.strip().strip(chr(34)).strip(chr(39)).encode()).hexdigest()
differ = sorted(k for k in local.keys() & prod.keys() if local[k] != prod[k])
only_local = sorted(local.keys() - prod.keys())
only_prod = sorted(prod.keys() - local.keys())
if not (differ or only_local or only_prod):
    print("REPORT   local .env matches production")
else:
    print("REPORT   local .env differs from production (names only; production kept):")
    for label, keys in (("differ", differ), ("only in local", only_local), ("only in production", only_prod)):
        for k in keys:
            print(f"REPORT     {label:<19} {k}")
for k in sorted(k for k in differ + only_local if k.startswith("NEXT_PUBLIC_")):
    print("PUBLIC_DRIFT " + k)
for k in (k for k in only_prod if k.startswith("NEXT_PUBLIC_")):
    print("PUBLIC_PROD_ONLY " + k)
PY
}

check_ssh() {
    log "Testing SSH connection to $REMOTE_HOST (mux=${SSH_CONTROL_PATH})..."
    if open_ssh_mux_all && ssh_cmd "echo 'SSH OK'" &>/dev/null; then
        success "SSH connection successful (control master ready)"
    else
        error "Cannot connect to $REMOTE_HOST. Check SSH keys and connectivity."
    fi
    ensure_all_remote_deploy_tools
    guard_prod_env
    if [[ ${#DEPLOY_SYNC_HOSTS[@]} -gt 0 ]]; then
        local host
        for host in "${DEPLOY_SYNC_HOSTS[@]}"; do
            [[ "$host" == "$REMOTE_HOST" ]] && continue
            if ssh_cmd_host "$host" "echo 'SSH OK'" &>/dev/null; then
                success "Mirror host reachable: $host"
            else
                warn "Mirror host unreachable: $host (will retry during sync)"
            fi
        done
    fi
}

# ── First-Time Setup ──────────────────────────────────────────────────
setup_server() {
    log "Running first-time server setup..."

    ssh_cmd << 'EOF'
set -e

echo "=== Installing dependencies ==="
sudo apt update
sudo apt install -y nginx certbot python3-certbot-nginx docker.io docker-compose-plugin postgresql postgresql-client zstd pigz rsync curl

echo "=== Creating directories ==="
sudo mkdir -p /opt/xcelsior /opt/xcelsior-backups /var/www/certbot
sudo chown -R $USER:$USER /opt/xcelsior /opt/xcelsior-backups

echo "=== Adding user to docker group ==="
sudo usermod -aG docker $USER

echo "=== Enabling services ==="
sudo systemctl enable nginx docker postgresql
sudo systemctl start docker postgresql

echo "=== Setup complete ==="
EOF
    success "Server dependencies installed"
}

setup_ssl() {
    log "Setting up SSL certificates..."

    ssh_cmd << EOF
set -e

# Install nginx config (without SSL first for certbot)
sudo tee /etc/nginx/sites-available/xcelsior > /dev/null << 'NGINX'
server {
    listen 80;
    # `hs.xcelsior.ca` was listed here and is deliberately gone: `headscale-http`
    # already claims it on port 80, so naming it twice is a conflicting server
    # name. It also implied this block answers ACME challenges for it, which was
    # never true — that name resolves elsewhere, so the challenge is answered by
    # a different host, and the certificate here is self-signed anyway.
    server_name xcelsior.ca www.xcelsior.ca;

    location /.well-known/acme-challenge/ {
        root /var/www/certbot;
    }

    location / {
        return 200 'Xcelsior is being configured...';
        add_header Content-Type text/plain;
    }
}
NGINX

sudo ln -sf /etc/nginx/sites-available/xcelsior /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx

# Get SSL certificate
sudo certbot certonly --webroot -w /var/www/certbot \
    -d $DOMAIN -d www.$DOMAIN \
    --non-interactive --agree-tos \
    --email admin@$DOMAIN

sudo certbot certonly --webroot -w /var/www/certbot \
    -d hs.$DOMAIN \
    --non-interactive --agree-tos \
    --email admin@$DOMAIN

# Now install full nginx config
echo "Certificates installed"

# Setup auto-renewal
echo "0 3 * * * root certbot renew --quiet --post-hook 'systemctl reload nginx'" | sudo tee /etc/cron.d/certbot-renew
EOF
    install_nginx_configs
    success "SSL certificates configured"
}

setup_systemd() {
    log "Installing systemd services..."

    scp_file "$PROJECT_DIR/xcelsior-api.service" "/tmp/xcelsior-api.service"
    scp_file "$PROJECT_DIR/xcelsior-health.service" "/tmp/xcelsior-health.service"
    scp_file "$PROJECT_DIR/xcelsior-worker.service" "/tmp/xcelsior-worker.service"

    ssh_cmd << 'EOF'
sudo cp /tmp/xcelsior-*.service /etc/systemd/system/
sudo systemctl daemon-reload
EOF
    success "Systemd services installed"
}

# ── Deployment Functions ──────────────────────────────────────────────
require_release_disk_headroom() {
    local host="${1:-$REMOTE_HOST}"
    ssh_cmd_host "$host" "python3 -" < "$SCRIPT_DIR/check_release_disk.py" \
        || error "Release blocked: insufficient filesystem headroom on $host"
}

backup_current() {
    require_release_disk_headroom
    log "Backing up current deployment..."

    TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
    ssh_cmd << EOF
set -e
if [ -d "$DEPLOY_DIR" ] && { [ -f "$DEPLOY_DIR/api.py" ] || [ -f "$DEPLOY_DIR/api/api.py" ]; }; then
    # Archives include the production .env; restrict existing directories too.
    sudo install -d -m 700 "$BACKUP_DIR"
    umask 077
    sudo tar -czf "$BACKUP_DIR/xcelsior_$TIMESTAMP.tar.gz" -C /opt xcelsior
    # Keep only last 5 backups
    ls -t $BACKUP_DIR/xcelsior_*.tar.gz 2>/dev/null | tail -n +6 | xargs -r sudo rm
    echo "Backup created: xcelsior_$TIMESTAMP.tar.gz"
else
    echo "No existing deployment to backup"
fi
EOF
    success "Backup complete"
}

sync_code_push_env() {
    sync_code_push_env_host "$REMOTE_HOST"
}

sync_code_push_env_host() {
    local host="${1:-$REMOTE_HOST}"
    # 600 either way: the file carries every production secret, and compose —
    # its only reader — runs as this same user. It was 664, readable by anyone
    # with a shell on the box.
    if [[ -n "${SKIP_PROD_ENV_PUSH:-}" ]]; then
        log "Keeping $host's production .env (see guard_prod_env)"
        # Checked here, not first discovered in deploy_docker: by then nginx has
        # already been reloaded. A bare `chmod` on a missing file printed an
        # error and the deploy carried on.
        ssh_cmd_host "$host" "test -f /opt/xcelsior/.env && chmod 600 /opt/xcelsior/.env" \
            || error "production .env is missing on $host after the code sync. Nothing has restarted. Restore it from the newest /opt/xcelsior-backups/*.tar.gz (xcelsior/.env) before re-running."
        ENV_SYNC_ACTION="kept $host's .env"
        return 0
    fi
    log "Sending $TARGET_ENV environment config -> $host..."
    rsync_to_host "$host" "$ENV_FILE" "/tmp/xcelsior_env"
    ssh_cmd_host "$host" "cp /tmp/xcelsior_env /opt/xcelsior/.env && chmod 600 /opt/xcelsior/.env && rm /tmp/xcelsior_env"
    ENV_SYNC_ACTION="replaced $host's .env with $ENV_FILE"
}

sync_code_preserve_remote_files_host() {
    local host="$1"
    ssh_cmd_host "$host" << 'EOF'
set -e
for f in docker-compose.override.yml docker-compose.prod.yml; do
    [ -f "/opt/xcelsior/$f" ] && cp "/opt/xcelsior/$f" "/tmp/xcelsior_preserve_$f" || true
done
# The production .env, too. The sync rebuilds /opt/xcelsior_new from nothing
# and moves it over /opt/xcelsior, so anything not carried across is gone; the
# env push used to put .env back afterwards, which hid that it was never
# preserved. When the push stopped (guard_prod_env), the first deploy deleted
# production's .env — caught by deploy_docker's existence check, before
# anything restarted, and restored from the deploy's own backup.
#
# Not via /tmp: a predictable name in a world-writable directory is the wrong
# place for every production secret. A private directory under /opt instead.
if [ -f /opt/xcelsior/.env ]; then
    sudo install -d -m 700 -o "$USER" -g "$USER" /opt/xcelsior_env_keep
    install -m 600 /opt/xcelsior/.env /opt/xcelsior_env_keep/.env
fi
EOF
}

sync_code_restore_preserved_files_host() {
    local host="$1"
    ssh_cmd_host "$host" << 'EOF'
set -e
for f in docker-compose.override.yml docker-compose.prod.yml; do
    [ -f "/tmp/xcelsior_preserve_$f" ] && cp "/tmp/xcelsior_preserve_$f" "/opt/xcelsior_new/$f" || true
    rm -f "/tmp/xcelsior_preserve_$f"
done
if [ -f /opt/xcelsior_env_keep/.env ]; then
    install -m 600 /opt/xcelsior_env_keep/.env /opt/xcelsior_new/.env
    rm -f /opt/xcelsior_env_keep/.env
fi
# Host-only release state (staged images, rollback overrides, frozen operator
# scripts that systemd units execute) is not in the repo. The 2026-10-25 deploy
# deleted it with the old tree and the backup timers failed with 203/EXEC.
if [ -d /opt/xcelsior/releases ] && [ ! -e /opt/xcelsior_new/releases ]; then
    mv /opt/xcelsior/releases /opt/xcelsior_new/releases
fi
# Backup timers and maintenance scripts run this interpreter. Both copy paths
# exclude it, and the swap deletes the old tree, so a deploy used to remove it.
if [ -d /opt/xcelsior/.venv ] && [ ! -e /opt/xcelsior_new/.venv ]; then
    mv /opt/xcelsior/.venv /opt/xcelsior_new/.venv
fi
EOF
}

# What this deploy shipped, recorded in the new tree before anything is carried
# into it, so the next swap can tell a file the host added from one a later
# commit deleted (sync_code_swap_tree_host).
sync_code_record_shipped_host() {
    local host="$1"
    ssh_cmd_host "$host" "bash -s" << 'EOF'
set -euo pipefail
cd /opt/xcelsior_new
sudo find . \( -type f -o -type l \) ! -path ./.deploy_manifest -print \
    | sed 's|^\./||' | LC_ALL=C sort | sudo tee .deploy_manifest >/dev/null
EOF
}

# Put the new tree in place of the old one. Before the old tree goes, every
# file in it that the new tree does not have and that the last deploy did not
# ship is the host's own (an operator's backup copy, a hand-made file): it is
# moved under /opt/xcelsior-backups/host-only/, not deleted. On 2026-12-19 the
# swap deleted an operator's copy of the production .env. A file the last
# deploy shipped that this one does not was deleted from the repository and
# goes with the old tree. Without a manifest (a tree from before it) every such
# file is kept. Regenerated caches are not kept, and neither is .deploy_hash,
# which the deploy writes once it has succeeded. Prints one `KEPT <path>` line
# per file and `KEPT_IN <dir>` once when it kept any.
sync_code_swap_tree_host() {
    local host="$1"
    ssh_cmd_host "$host" "bash -s" << 'EOF'
set -euo pipefail
umask 077
old=/opt/xcelsior
new=/opt/xcelsior_new
keep="/opt/xcelsior-backups/host-only/$(date -u +%Y%m%dT%H%M%SZ)"
kept=0
if [ -d "$old" ]; then
    listing=$(mktemp)
    (cd "$old" && sudo find . \( -name __pycache__ -o -name node_modules -o -name .next -o -name .pytest_cache \) -prune \
        -o \( -type f -o -type l \) -print0) | LC_ALL=C sort -z >"$listing"
    while IFS= read -r -d '' path; do
        rel="${path#./}"
        case "$rel" in
            .deploy_hash | .deploy_manifest) continue ;;
        esac
        if [ -e "$new/$rel" ] || [ -L "$new/$rel" ]; then
            continue
        fi
        if [ -f "$old/.deploy_manifest" ] && grep -qxF -- "$rel" "$old/.deploy_manifest"; then
            continue
        fi
        sudo install -d -m 700 "$keep/$(dirname "$rel")"
        sudo mv -- "$old/$rel" "$keep/$rel"
        printf 'KEPT %s\n' "$rel"
        kept=$((kept + 1))
    done <"$listing"
    rm -f "$listing"
fi
if [ "$kept" -gt 0 ]; then
    printf 'KEPT_IN %s\n' "$keep"
fi
sudo rm -rf "$old"
sudo mv "$new" "$old"
sudo chown -R "$USER:$USER" "$old"
EOF
}

# Report what sync_code_swap_tree_host kept, from its output on stdin.
report_kept_host_files() {
    local host="$1" line dir="" files=()
    while IFS= read -r line; do
        case "$line" in
            "KEPT_IN "*) dir="${line#KEPT_IN }" ;;
            "KEPT "*) files+=("${line#KEPT }") ;;
            *) [[ -z "$line" ]] || printf '%s\n' "$line" ;;
        esac
    done
    [[ ${#files[@]} -gt 0 ]] || return 0
    warn "$host: ${#files[@]} file(s) in /opt/xcelsior were the host's own, not a deploy's; moved to $dir:"
    local file
    for file in "${files[@]}"; do
        warn "  $file"
    done
}

sync_code_rsync_host() {
    local host="$1"
    local push_env="${2:-1}"
    log "Syncing code -> $host (rsync delta)..."
    _deploy_mark "sync-$host-start"

    ssh_cmd_host "$host" << 'EOF'
set -e
sudo mkdir -p /opt/xcelsior /opt/xcelsior_new
sudo chown -R $USER:$USER /opt/xcelsior /opt/xcelsior_new 2>/dev/null || true
rm -rf /opt/xcelsior_new/*
EOF

    sync_code_preserve_remote_files_host "$host"

    # A failing rsync must not fall through. sync_code turns errexit off around
    # this call, and a mirror host invokes it with `||`, which turns errexit
    # off inside the function. Either way an unchecked failure used to delete
    # the live tree and move a half-copied one into its place.
    local rsync_rc=0
    rsync_to_host "$host" "$PROJECT_DIR/" "/opt/xcelsior_new/" \
        "${RSYNC_EXCLUDES[@]}" \
        --delete || rsync_rc=$?
    if [[ "$rsync_rc" -ne 0 ]]; then
        warn "rsync copy to $host failed (exit $rsync_rc); the live tree was not replaced"
        return "$rsync_rc"
    fi

    sync_code_record_shipped_host "$host" || return
    sync_code_restore_preserved_files_host "$host"

    local swapped swap_rc=0
    swapped=$(sync_code_swap_tree_host "$host") || swap_rc=$?
    report_kept_host_files "$host" <<<"$swapped"
    if [[ "$swap_rc" -ne 0 ]]; then
        warn "Swapping the new tree into place on $host failed (exit $swap_rc)"
        return "$swap_rc"
    fi
    # A mirror host keeps its own .env (the restore above carried it across);
    # only the primary is sent one, and guard_prod_env may keep production's.
    ENV_SYNC_ACTION="kept $host's .env"
    if [[ "$push_env" == "1" ]]; then
        sync_code_push_env_host "$host"
    fi
    _deploy_mark "sync-$host-done"
    success "Code synced via rsync -> $host ($ENV_SYNC_ACTION)"
}

sync_code_rsync() {
    log "Syncing code to primary $REMOTE_HOST (rsync delta, mux SSH)..."
    _deploy_mark "sync-start"
    sync_code_rsync_host "$REMOTE_HOST" 1
    _deploy_mark "sync-done"
}

sync_code_mirror_host() {
    local host="$1"
    open_ssh_mux_host "$host" 2>/dev/null || true
    require_release_disk_headroom "$host"
    sync_code_rsync_host "$host" 0 || {
        warn "Mirror sync failed: $host"
        return 1
    }
}

start_mirror_syncs() {
    MIRROR_SYNC_PIDS=()
    [[ ${#DEPLOY_SYNC_HOSTS[@]} -eq 0 ]] && return 0
    local host
    for host in "${DEPLOY_SYNC_HOSTS[@]}"; do
        [[ "$host" == "$REMOTE_HOST" ]] && continue
        log "Starting background mirror sync -> $host"
        sync_code_mirror_host "$host" &
        MIRROR_SYNC_PIDS+=($!)
    done
}

wait_mirror_syncs() {
    [[ ${#MIRROR_SYNC_PIDS[@]} -eq 0 ]] && return 0
    local pid rc=0
    for pid in "${MIRROR_SYNC_PIDS[@]}"; do
        wait "$pid" || rc=1
    done
    if [[ $rc -eq 0 ]]; then
        success "All mirror syncs complete (${#MIRROR_SYNC_PIDS[@]} host(s))"
    else
        warn "One or more mirror syncs failed (primary deploy unaffected)"
    fi
    return 0
}

sync_code_tarball() {
    log "Syncing code to server (legacy tarball)..."
    _deploy_mark "sync-start"
    local remote_tarball tar_compress tar_ext
    _select_tar_compress tar_compress tar_ext

    ssh_cmd '
set -e
for d in /tmp /var/tmp /opt/xcelsior-backups /opt/xcelsior-backups/staging; do
    if [ -d "$d" ]; then
        find "$d" -maxdepth 1 -type f \( -name "xcelsior_deploy*.tar.gz" -o -name "xcelsior_deploy*.tar.zst" -o -name "xcelsior_deploy*.tar" \) -mtime +2 -delete 2>/dev/null || true
    fi
done
' || true

    local tarball="/tmp/xcelsior_deploy.tar.${tar_ext}"
    log "Tarball compression: ${tar_compress[*]} (.${tar_ext})"

    local env_excludes
    env_excludes="$(mktemp)"
    _tar_env_excludes "$PROJECT_DIR" >"$env_excludes"
    tar -cf - \
        --exclude-from="$env_excludes" \
        --exclude='.git' \
        --exclude='._*' \
        --exclude='__pycache__' \
        --exclude='.pytest_cache' \
        --exclude='venv' \
        --exclude='.venv' \
        --exclude='./scripts/agent-signing.key' \
        --exclude='./api/scripts/agent-signing.key' \
        --exclude='node_modules' \
        --exclude='.next' \
        --exclude='*.db' \
        --exclude='*.db-*' \
        --exclude='*.log' \
        --exclude='data' \
        --exclude='/artifacts' \
        --exclude='./archive/artifacts' \
        --exclude='.env' \
        --exclude='./desktop' \
        --exclude='./api/desktop' \
        --exclude='checkpoints' \
        --exclude='./reports' \
        --exclude='./research_notes' \
        --exclude='./hpc/slurm-local/site.env' \
        --exclude='./hpc/slurm-local/debs' \
        --exclude='./hpc/slurm-local/results' \
        --exclude='./hpc/slurm-local/rehearsal/.work' \
        -C "$PROJECT_DIR" . | "${tar_compress[@]}" >"$tarball"
    rm -f "$env_excludes"

    remote_tarball=""
    local candidate probe_target
    for candidate in /tmp /var/tmp /opt/xcelsior-backups/staging /opt/xcelsior-backups; do
        ssh_cmd "mkdir -p '$candidate' 2>/dev/null || sudo mkdir -p '$candidate' || true; sudo chown \$USER:\$USER '$candidate' 2>/dev/null || true" || true
        probe_target="${candidate%/}/xcelsior_deploy_$(date +%s).tar.${tar_ext}"
        if scp_file "$tarball" "$probe_target" 2>/dev/null; then
            remote_tarball="$probe_target"
            break
        fi
    done
    [[ -n "$remote_tarball" ]] || error "Failed to upload deploy artifact to all staging paths (/tmp, /var/tmp, /opt/xcelsior-backups)"
    log "Using remote staging path: $remote_tarball"
    rm -f "$tarball"

    # Same keep list as the rsync path. The inline copy only saved the two
    # compose files, so the tarball fallback — and a deploy that asks for the
    # tarball — deleted production's .env and releases/.
    sync_code_preserve_remote_files_host "$REMOTE_HOST"

    ssh_cmd "DEPLOY_ARCHIVE='$remote_tarball' DEPLOY_ARCHIVE_EXT='$tar_ext' bash -s" << 'EOF'
set -e
sudo mkdir -p /opt/xcelsior /opt/xcelsior_new
sudo rm -rf /opt/xcelsior_new/*
case "$DEPLOY_ARCHIVE_EXT" in
    zst) zstd -d -c "$DEPLOY_ARCHIVE" | sudo tar -xf - -C /opt/xcelsior_new ;;
    gz) sudo tar -xzf "$DEPLOY_ARCHIVE" -C /opt/xcelsior_new ;;
    tar) sudo tar -xf "$DEPLOY_ARCHIVE" -C /opt/xcelsior_new ;;
    *) sudo tar -xf "$DEPLOY_ARCHIVE" -C /opt/xcelsior_new ;;
esac
rm -f "$DEPLOY_ARCHIVE"
EOF

    sync_code_record_shipped_host "$REMOTE_HOST" || error "Recording what the deploy ships failed on $REMOTE_HOST"
    sync_code_restore_preserved_files_host "$REMOTE_HOST"

    local swapped swap_rc=0
    swapped=$(sync_code_swap_tree_host "$REMOTE_HOST") || swap_rc=$?
    report_kept_host_files "$REMOTE_HOST" <<<"$swapped"
    [[ "$swap_rc" -eq 0 ]] || error "Swapping the new tree into place on $REMOTE_HOST failed (exit $swap_rc)"

    ENV_SYNC_ACTION="kept $REMOTE_HOST's .env"
    sync_code_push_env
    start_mirror_syncs
    _deploy_mark "sync-done"
    success "Code synced via tarball ($ENV_SYNC_ACTION)"
}

sync_code() {
    require_release_disk_headroom
    case "$DEPLOY_SYNC_MODE" in
        rsync)
            set +e
            sync_code_rsync
            local rsync_rc=$?
            set -e
            if [[ $rsync_rc -ne 0 ]]; then
                warn "rsync sync failed (exit $rsync_rc) — falling back to tarball"
                sync_code_tarball
            else
                start_mirror_syncs
            fi
            ;;
        tarball|tar)
            sync_code_tarball
            ;;
        *)
            error "Unknown XCELSIOR_DEPLOY_SYNC=$DEPLOY_SYNC_MODE (use rsync or tarball)"
            ;;
    esac
}

validate_build_env() {
    # Refuse a misspelled remediation mode before uploading or building code.
    # Read dotenv as data; do not source it into this shell.
    local repair_policy_name repair_policy
    for repair_policy_name in XCELSIOR_RECONCILE_ACTION_STALE_FENCE_CONTAINER XCELSIOR_RECONCILE_ACTION_TERMINAL_ATTEMPT_CONTAINER XCELSIOR_RECONCILE_ACTION_JOB_STOP_COMMAND_MISSING XCELSIOR_RECONCILE_ACTION_JOB_LEASE_AUTHORITY_MISSING XCELSIOR_RECONCILE_ACTION_BILLING_ACTIVE_METER_MISSING XCELSIOR_RECONCILE_ACTION_BILLING_MISSING_METER XCELSIOR_RECONCILE_ACTION_BILLING_ORPHANED_METER; do
        repair_policy=$(sed -n "s/^${repair_policy_name}=//p" "$ENV_FILE" | tail -n 1)
        repair_policy=${repair_policy:-report_only}
        case "$repair_policy" in
            report_only|enforce) ;;
            *) error "$repair_policy_name must be report_only or enforce" ;;
        esac
    done
    # Frontend build bakes NEXT_PUBLIC_* vars at compile time — if they're
    # blank the build succeeds silently but features (analytics, Google
    # verification, Stripe, WalletConnect) will be missing at runtime.
    # Auto-discovers ALL NEXT_PUBLIC_* vars from .env so new ones are
    # never silently skipped.
    log "Validating frontend build-time env vars..."

    if [[ "${XCELSIOR_DEPLOY_SKIP_MCP:-0}" == "1" ]]; then
        warn "XCELSIOR_DEPLOY_SKIP_MCP=1 — skipping MCP smoke-token requirement (MCP promotion will be skipped this deploy)"
    elif grep -qE '^XCELSIOR_MCP_SMOKE_TOKEN=.+$' "$ENV_FILE"; then
        : # a static smoke token is provided — used as-is
    elif grep -qE '^XCELSIOR_MCP_CLIENT_ID=.+$' "$ENV_FILE" && grep -qE '^XCELSIOR_MCP_CLIENT_SECRET=.+$' "$ENV_FILE"; then
        : # no static token, but client credentials exist — the smoke mints a
          # short-lived MCP-audience token at runtime (see mint_mcp_smoke_token)
    elif [[ -n "${SKIP_PROD_ENV_PUSH:-}" ]]; then
        # The smoke reads /opt/xcelsior/.env on the host. An empty local file
        # must not abort a deploy that is keeping that file.
        log "MCP smoke credentials stay in production's .env"
    else
        error "MCP promotion gate needs either XCELSIOR_MCP_SMOKE_TOKEN or XCELSIOR_MCP_CLIENT_ID + XCELSIOR_MCP_CLIENT_SECRET in $ENV_FILE"
    fi

    local missing=()
    local found=0

    # Discover every NEXT_PUBLIC_* var defined in .env
    while IFS='=' read -r var val; do
        found=$((found + 1))
        if [[ -z "$val" ]]; then
            if [[ "$var" == "NEXT_PUBLIC_API_URL" || "$var" == "NEXT_PUBLIC_APP_URL" ]]; then
                missing+=("$var (REQUIRED)")
            else
                warn "$var is empty — feature will be disabled in this build"
            fi
        else
            success "  $var = ${val:0:20}..."
        fi
    done < <(grep '^NEXT_PUBLIC_' "$ENV_FILE" 2>/dev/null)

    if [[ $found -eq 0 ]]; then
        if [[ -n "${SKIP_PROD_ENV_PUSH:-}" ]]; then
            # Compose fills the frontend build args from production's .env.
            log "No local NEXT_PUBLIC_* vars; the frontend build takes production's .env"
        else
            error "No NEXT_PUBLIC_* vars found in $ENV_FILE"
        fi
    fi

    if [[ ${#missing[@]} -gt 0 ]]; then
        for m in "${missing[@]}"; do
            error "Missing env var: $m"
        done
    fi
    log "Found $found NEXT_PUBLIC_* vars in .env"
    success "Build-time env vars validated"
}

verify_frontend_desktop_runtime_on_remote() {
    local missing
    missing=$(ssh_cmd "for f in \
frontend/src/lib/desktop/runtime.tsx \
frontend/src/lib/desktop/contract.ts \
frontend/src/lib/desktop/tauri.ts; do
  test -f \"/opt/xcelsior/\$f\" || test -f \"/opt/xcelsior/api/\$f\" || echo \"\$f\"
done" || true)
    if [[ -n "$missing" ]]; then
        error "Frontend desktop runtime missing on server (rsync exclude too broad?):
$missing
Ensure scripts/deploy.sh uses --exclude='/desktop' (root-only), then rerun deploy."
    fi
    success "Frontend desktop runtime present on server"
}

# Collect --build-arg flags for every NEXT_PUBLIC_* var in .env
# so they are explicitly passed to `docker compose build` and
# guaranteed to be baked into the Next.js static output.
collect_frontend_build_args() {
    local args=()
    while IFS='=' read -r var val; do
        args+=("--build-arg" "${var}=${val}")
    done < <(grep '^NEXT_PUBLIC_' "$ENV_FILE" 2>/dev/null)
    echo "${args[@]}"
}

hash_repo_subset() {
    python3 - "$PROJECT_DIR" "$@" <<'PY'
import glob
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
patterns = sys.argv[2:] or ["."]
files: set[Path] = set()
ignored_dirs = {".git", ".next", "node_modules", "__pycache__", ".pytest_cache", ".venv", "venv"}

def include(path: Path) -> bool:
    relative = path.relative_to(root)
    return not (ignored_dirs.intersection(relative.parts) or path.suffix in {".pyc", ".pyo"})

for pattern in patterns:
    matches = glob.glob(str(root / pattern), recursive=True)
    candidate = root / pattern
    if not matches and candidate.exists():
        matches = [str(candidate)]
    for raw in matches:
        path = Path(raw)
        if not path.exists():
            continue
        if path.is_dir():
            for item in path.rglob("*"):
                if item.is_file() and include(item):
                    files.add(item.resolve())
        elif path.is_file() and include(path):
            files.add(path.resolve())

digest = hashlib.sha256()
for path in sorted(files):
    rel = path.relative_to(root).as_posix()
    digest.update(rel.encode())
    digest.update(b"\0")
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    digest.update(b"\0")

print(digest.hexdigest(), end="")
PY
}

frontend_build_hash() {
    local source_hash env_hash
    source_hash=$(hash_repo_subset frontend api/frontend)
    # grep exits 1 when the local file has no NEXT_PUBLIC_* lines. pipefail
    # would abort the fingerprint even though production supplies those args.
    env_hash=$({ grep '^NEXT_PUBLIC_' "$ENV_FILE" 2>/dev/null || true; } | sort | sha256sum | cut -d' ' -f1)
    printf '%s%s' "$source_hash" "$env_hash" | sha256sum | cut -d' ' -f1
}

prepare_release_images() {
    case "${XCELSIOR_DEPLOY_GHCR_AUTH:-host}" in
        host) ;;
        github-cli)
            [[ -n "${XCELSIOR_DEPLOY_IMAGE_MANIFEST:-}" ]] \
                || error "XCELSIOR_DEPLOY_GHCR_AUTH=github-cli requires an image manifest."
            gh auth status --hostname github.com >/dev/null 2>&1 \
                || error "Authenticate GitHub CLI on the workstation before deploying."
            ;;
        *) error "XCELSIOR_DEPLOY_GHCR_AUTH must be host or github-cli." ;;
    esac
    [[ -n "${XCELSIOR_DEPLOY_IMAGE_MANIFEST:-}" ]] || return 0
    [[ -z "$(git -C "$PROJECT_DIR" status --porcelain)" ]] \
        || error "A pull-only release requires a clean checkout of its source commit."
    DEPLOY_RELEASE_CONFIG=$(python3 "$SCRIPT_DIR/release_images.py" compose "$XCELSIOR_DEPLOY_IMAGE_MANIFEST") \
        || error "Could not validate the image manifest."
}

remote_deploy_meta_dir() {
    printf '%s' "/opt/xcelsior-backups/.deploy-meta"
}

remote_deploy_state_dir() {
    printf '%s' "/opt/xcelsior-backups/.deploy-state"
}

remote_api_colour_file() {
    printf '%s/api-colour' "$(remote_deploy_state_dir)"
}

remote_ssh_colour_file() {
    printf '%s/ssh-colour' "$(remote_deploy_state_dir)"
}

ensure_remote_deploy_state_dir() {
    # State must live outside /opt/xcelsior — sync_code replaces that tree every deploy.
    ssh_cmd "mkdir -p '$(remote_deploy_state_dir)'
if [ -f /opt/xcelsior/.deploy_colour ]; then
  mv /opt/xcelsior/.deploy_colour '$(remote_api_colour_file)'
fi
if [ -f /opt/xcelsior/.deploy_ssh_colour ]; then
  mv /opt/xcelsior/.deploy_ssh_colour '$(remote_ssh_colour_file)'
fi"
}

infer_api_colour_from_nginx() {
    ssh_cmd "python3 - <<'PY'
from pathlib import Path
text = Path('/etc/nginx/sites-available/xcelsior').read_text(encoding='utf-8')
block = text.split('upstream xcelsior_api', 1)[-1].split('}', 1)[0]
primary = None
for line in block.splitlines():
    if '127.0.0.1:9501' in line and 'backup' not in line:
        primary = 'blue'
    elif '127.0.0.1:9500' in line and 'backup' not in line:
        primary = 'green'
print(primary or 'green')
PY"
}

read_remote_api_colour() {
    local colour
    colour=$(ssh_cmd "cat '$(remote_api_colour_file)' 2>/dev/null | tr -d '[:space:]'") || colour=""
    if [[ -z "$colour" ]]; then
        colour=$(infer_api_colour_from_nginx)
        log "No persisted API colour — inferred from nginx: $colour"
    fi
    [[ "$colour" == "blue" || "$colour" == "green" ]] || colour="green"
    printf '%s' "$colour"
}

read_remote_ssh_colour() {
    local colour
    colour=$(ssh_cmd "cat '$(remote_ssh_colour_file)' 2>/dev/null | tr -d '[:space:]'") || colour=""
    if [[ -z "$colour" ]]; then
        if ssh_cmd "docker ps --format '{{.Names}}' | grep -q 'xcelsior-ssh-gateway-blue'"; then
            if ssh_cmd "docker ps --format '{{.Names}}' | grep -q '^xcelsior-ssh-gateway-1$'"; then
                colour=green
            else
                colour=blue
            fi
        else
            colour=green
        fi
        log "No persisted SSH gateway colour — inferred: $colour"
    fi
    [[ "$colour" == "blue" || "$colour" == "green" ]] || colour="green"
    printf '%s' "$colour"
}

store_remote_api_colour() {
    ssh_cmd "mkdir -p '$(remote_deploy_state_dir)' && printf '%s' '$1' > '$(remote_api_colour_file)'"
}

read_remote_mcp_colour() {
    local colour
    colour=$(ssh_cmd "cat '$(remote_deploy_state_dir)/mcp-colour' 2>/dev/null | tr -d '[:space:]'") || colour=""
    [[ "$colour" == "blue" || "$colour" == "green" ]] || colour="green"
    printf '%s' "$colour"
}

store_remote_mcp_colour() {
    ssh_cmd "mkdir -p '$(remote_deploy_state_dir)' && printf '%s' '$1' > '$(remote_deploy_state_dir)/mcp-colour'"
}

store_remote_ssh_colour() {
    ssh_cmd "mkdir -p '$(remote_deploy_state_dir)' && printf '%s' '$1' > '$(remote_ssh_colour_file)'"
}

load_remote_deploy_hash() {
    local name="$1"
    printf '%s' "${REMOTE_DEPLOY_HASHES[$name]:-}"
}

# `name|hash` per line for each recorded deploy input. Safe to run in the
# background: it only prints.
fetch_remote_deploy_hashes() {
    local meta
    meta=$(remote_deploy_meta_dir)
    ssh_cmd "META='$meta'; for n in api frontend nginx runtime; do
        printf '%s|' \"\$n\"
        cat \"\$META/\$n\" 2>/dev/null || true
        printf '\n'
    done" 2>/dev/null || true
}

# Reads fetch_remote_deploy_hashes' output on stdin into REMOTE_DEPLOY_HASHES.
# Must run in the deploying shell itself. It used to be one function started
# with `&`, which fills the array in a background subshell and then discards
# it: every "previous" hash read as empty, so every deploy rebuilt the API and
# the frontend and reinstalled nginx, and "nothing to deploy" never happened.
parse_remote_deploy_hashes() {
    local name value
    declare -gA REMOTE_DEPLOY_HASHES=()
    while IFS='|' read -r name value; do
        [[ -n "$name" ]] && REMOTE_DEPLOY_HASHES["$name"]="$value"
    done
}

store_remote_deploy_hash() {
    local name="$1" value="$2"
    ssh_cmd "mkdir -p '$(remote_deploy_meta_dir)' && printf '%s' '$value' > '$(remote_deploy_meta_dir)/$name'"
}

store_remote_deploy_hashes() {
    local meta payload
    meta=$(remote_deploy_meta_dir)
    # A failed nginx install exits the deploy before this runs, so reaching it
    # means the vhosts that were rendered are the ones serving.
    payload=$(printf 'api=%s\nfrontend=%s\nruntime=%s\nnginx=%s\n' \
        "$DEPLOY_API_HASH" "$DEPLOY_FRONTEND_HASH" "$DEPLOY_RUNTIME_HASH" "$DEPLOY_NGINX_HASH")
    ssh_cmd "META='$meta'; mkdir -p \"\$META\"
while IFS='=' read -r k v; do
  [[ -z \"\$k\" ]] && continue
  printf '%s' \"\$v\" > \"\$META/\$k\"
done <<'HASHES'
$payload
HASHES"
}

DEPLOY_API_HASH=""
DEPLOY_FRONTEND_HASH=""
DEPLOY_NGINX_HASH=""
DEPLOY_RUNTIME_HASH=""
DEPLOY_BUILD_API=true
DEPLOY_BUILD_FRONTEND=true
DEPLOY_INSTALL_NGINX=true
DEPLOY_RUNTIME_CHANGED=true

api_build_hash() {
    hash_repo_subset .dockerignore Dockerfile requirements.txt alembic.ini pyproject.toml uv.lock \
        "*.py" analytics control_plane routes serverless templates migrations \
        "scripts/*.py" "scripts/*.sh" "scripts/*.pub" "scripts/*.sig" \
        api auth billing core hosts privacy workers \
        hpc/slurm-local/conf/xcelsior-profiles.json
}

runtime_build_hash() {
    local compose_hash env_hash
    compose_hash=$(hash_repo_subset docker-compose.yml docker-compose.override.yml)
    if [[ -n "${SKIP_PROD_ENV_PUSH:-}" ]]; then
        # Production keeps its own environment. Hash that file in place:
        # hashing the developer's .env misses real production flag changes.
        env_hash=$(ssh_cmd "sha256sum /opt/xcelsior/.env | cut -d' ' -f1") || return 1
    else
        env_hash=$(sha256sum "$ENV_FILE" | cut -d' ' -f1) || return 1
    fi
    [[ "$env_hash" =~ ^[0-9a-f]{64}$ ]] || return 1
    printf '%s\n%s' "$compose_hash" "$env_hash" | sha256sum | cut -d' ' -f1
}

detect_deploy_inputs() {
    local hash_dir
    hash_dir=$(mktemp -d)
    _deploy_mark "diff-start"

    # One SSH round-trip for all remote hashes, overlapped with local hashing.
    fetch_remote_deploy_hashes >"$hash_dir/remote" & local pid_remote=$!

    # Hash local inputs in parallel (CPU-bound).
    api_build_hash >"$hash_dir/api" & local pid_api=$!
    frontend_build_hash >"$hash_dir/frontend" & local pid_frontend=$!
    hash_repo_subset nginx api/nginx scripts/render_nginx_vhosts.py api/scripts/render_nginx_vhosts.py scripts/install_nginx_vhosts.sh api/scripts/install_nginx_vhosts.sh scripts/check_ingress_policy.py api/scripts/check_ingress_policy.py >"$hash_dir/nginx" & local pid_nginx=$!
    runtime_build_hash >"$hash_dir/runtime" & local pid_runtime=$!

    # Wait on each pid. A bare `wait` reaps them first, and the following
    # `wait "$pid"` then fails with "not a child of this shell".
    wait "$pid_api" || error "Cannot fingerprint the API build inputs"
    wait "$pid_frontend" || error "Cannot fingerprint the frontend build inputs"
    wait "$pid_nginx" || error "Cannot fingerprint the nginx inputs"
    wait "$pid_runtime" || error "Cannot fingerprint the effective runtime configuration"
    wait "$pid_remote" || error "Cannot read the deployed configuration fingerprints"
    parse_remote_deploy_hashes <"$hash_dir/remote"

    DEPLOY_API_HASH=$(cat "$hash_dir/api")
    DEPLOY_FRONTEND_HASH=$(cat "$hash_dir/frontend")
    DEPLOY_NGINX_HASH=$(cat "$hash_dir/nginx")
    DEPLOY_RUNTIME_HASH=$(cat "$hash_dir/runtime")
    rm -rf "$hash_dir"
    if [[ -n "${DEPLOY_RELEASE_CONFIG:-}" ]]; then
        # A newly published digest can change even if its source commit is the same.
        local release_hash
        release_hash=$(printf '%s\n' "$DEPLOY_RELEASE_CONFIG" | sha256sum | cut -d' ' -f1)
        DEPLOY_API_HASH=$(printf '%s\n%s\n' "$DEPLOY_API_HASH" "$release_hash" | sha256sum | cut -d' ' -f1)
        DEPLOY_FRONTEND_HASH=$(printf '%s\n%s\n' "$DEPLOY_FRONTEND_HASH" "$release_hash" | sha256sum | cut -d' ' -f1)
    fi

    local prev_api_hash prev_frontend_hash prev_nginx_hash prev_runtime_hash
    prev_api_hash=$(load_remote_deploy_hash api)
    prev_frontend_hash=$(load_remote_deploy_hash frontend)
    prev_nginx_hash=$(load_remote_deploy_hash nginx)
    prev_runtime_hash=$(load_remote_deploy_hash runtime)

    [[ -n "$prev_api_hash" && "$DEPLOY_API_HASH" == "$prev_api_hash" ]] && DEPLOY_BUILD_API=false || DEPLOY_BUILD_API=true
    [[ -n "$prev_frontend_hash" && "$DEPLOY_FRONTEND_HASH" == "$prev_frontend_hash" ]] && DEPLOY_BUILD_FRONTEND=false || DEPLOY_BUILD_FRONTEND=true
    [[ -n "$prev_nginx_hash" && "$DEPLOY_NGINX_HASH" == "$prev_nginx_hash" ]] && DEPLOY_INSTALL_NGINX=false || DEPLOY_INSTALL_NGINX=true
    [[ -n "$prev_runtime_hash" && "$DEPLOY_RUNTIME_HASH" == "$prev_runtime_hash" ]] && DEPLOY_RUNTIME_CHANGED=false || DEPLOY_RUNTIME_CHANGED=true

    _deploy_mark "diff-done"
    log "Deploy diff: api_build=${DEPLOY_BUILD_API} frontend_build=${DEPLOY_BUILD_FRONTEND} nginx=${DEPLOY_INSTALL_NGINX} runtime=${DEPLOY_RUNTIME_CHANGED}"
}

persist_deploy_inputs() {
    store_remote_deploy_hashes
}

require_local_docker_build_catalog() {
    [[ "$DEPLOY_BUILD_API" == true && -z "${DEPLOY_RELEASE_CONFIG:-}" ]] || return 0
    local catalog="$PROJECT_DIR/billing/stripe_catalog.json"
    [[ -f "$catalog" && -s "$catalog" && -r "$catalog" ]] \
        || error "Source API builds require the verified billing/stripe_catalog.json export in the release checkout. Stage it before deploying."
}

deploy_ssh_gateway_blue_green() {
    # SSH listeners bind instance ports with SO_REUSEPORT — start standby first so
    # it shares listeners, then drain the live gateway.
    local live_colour ssh_stop_sec
    live_colour=$(read_remote_ssh_colour)
    ssh_stop_sec="${XCELSIOR_SSH_GW_DEPLOY_STOP_SEC:-300}"

    local live_service standby_service live_health standby_health
    if [[ "$live_colour" == "green" ]]; then
        live_service="ssh-gateway"
        standby_service="ssh-gateway-blue"
        live_health=9510
        standby_health=9511
    else
        live_service="ssh-gateway-blue"
        standby_service="ssh-gateway"
        live_health=9511
        standby_health=9510
    fi

    log "SSH gateway blue-green: live=$live_colour ($live_service:$live_health) → $standby_service:$standby_health"

    log "Starting standby SSH gateway ($standby_service)..."
    ssh_cmd "cd /opt/xcelsior && api/scripts/with-runtime-secrets.sh docker compose --profile blue up -d --no-deps $standby_service" \
        || error "Standby SSH gateway ($standby_service) failed to start"

    local standby_ok=false
    for i in {1..60}; do
        if ssh_cmd "curl -sf http://127.0.0.1:$standby_health/ >/dev/null" &>/dev/null; then
            standby_ok=true
            break
        fi
        sleep 2
    done

    if [[ "$standby_ok" != true ]]; then
        warn "Standby SSH gateway ($standby_service:$standby_health) not healthy after 120s — aborting handoff"
        ssh_cmd "cd /opt/xcelsior && docker compose --profile blue stop $standby_service 2>/dev/null" || true
        error "SSH gateway handoff aborted — live ($live_service) left running. Check standby logs and retry."
    fi
    success "Standby SSH gateway ($standby_service:$standby_health) is healthy"

    log "Draining live SSH gateway ($live_service) — deploy waits up to ${ssh_stop_sec}s (reuseport keeps new SSH on standby)..."
    ssh_cmd "cd /opt/xcelsior && docker compose --profile blue stop -t $ssh_stop_sec $live_service" \
        || warn "Live SSH gateway stop returned non-zero (active relays may still be draining)"
    success "Live SSH gateway ($live_service) stop issued"

    local new_colour
    if [[ "$live_colour" == "green" ]]; then new_colour="blue"; else new_colour="green"; fi
    store_remote_ssh_colour "$new_colour"
    success "SSH gateway live colour: $new_colour ($standby_service)"
}

wait_for_api_readiness() {
    local port="$1" attempts="${2:-60}" attempt
    for ((attempt = 1; attempt <= attempts; attempt++)); do
        if ssh_cmd "curl -fsS --max-time 10 http://127.0.0.1:$port/readyz" >/dev/null 2>&1; then
            return 0
        fi
        if ((attempt < attempts)); then sleep 2; fi
    done
    return 1
}

# Compose does not inject .env into a container. Enrollment settings reach
# the API only when the preserved production override names them and mounts
# the SPIRE socket and CLI. Secrets stay in /etc/xcelsior/spire and .env.
ensure_prod_spire_enrollment() {
    [[ "${TARGET_ENV:-}" == "prod" ]] || return 0
    # api and api-blue are different services. The live slot is whichever one
    # nginx is routing to, so both blocks need the socket and the CLI.
    log "Ensuring both API slots can reach the SPIRE server..."
    ssh_cmd "python3 - /etc/xcelsior/spire/api-enrollment.env /opt/xcelsior/docker-compose.override.yml /opt/xcelsior/.env" \
        < "$SCRIPT_DIR/spire_enrollment_override.py" \
        || error "Could not wire SPIRE enrollment into the API compose override"
    success "API SPIRE enrollment wiring is present"
}

deploy_docker() {
    require_release_disk_headroom
    log "Deploying with Docker Compose ($TARGET_ENV)..."

    # Verify .env exists on server
    ssh_cmd "test -f /opt/xcelsior/.env" || error ".env file not found on server"
    ensure_remote_deploy_state_dir

    # Keep the pinned configuration in scope for migrations and every
    # blue-green command, including nested calls to ssh_cmd.
    local DEPLOY_RELEASE_COMPOSE_FILES="" build_prefix="" mcp_build="--build "
    if [[ -n "${DEPLOY_RELEASE_CONFIG:-}" ]]; then
        DEPLOY_RELEASE_COMPOSE_FILES=$(ssh_cmd "cd /opt/xcelsior && python3 api/scripts/release_images.py stage-compose '$(remote_deploy_state_dir)'" <<< "$DEPLOY_RELEASE_CONFIG") \
            || error "Could not stage the pull-only Compose configuration."
        [[ -n "$DEPLOY_RELEASE_COMPOSE_FILES" ]] || error "No staged Compose configuration was returned."
        log "Pulling release images by digest..."
        if [[ "${XCELSIOR_DEPLOY_GHCR_AUTH:-host}" == github-cli ]]; then
            local image
            for image in api frontend mcp; do
                python3 "$SCRIPT_DIR/release_images.py" pull-token "$image" |
                    ssh_cmd "cd /opt/xcelsior && python3 api/scripts/release_images.py pull '$image'" \
                    || error "Release image pull failed for $image before migration or activation."
            done
        else
            ssh_cmd "cd /opt/xcelsior && docker compose --profile blue pull --policy always api frontend mcp" \
                || error "Release image pull failed before migration or activation."
        fi
        local release_commit
        release_commit=$(git -C "$PROJECT_DIR" rev-parse HEAD) || error "Could not resolve the release commit."
        ssh_cmd "cd /opt/xcelsior && python3 api/scripts/release_images.py verify-pull '$release_commit'" \
            || error "Pulled image source verification failed before migration or activation."
        mcp_build=""
    else
        build_prefix=$(remote_docker_build_prefix)
    fi

    if [[ -n "$DEPLOY_RELEASE_COMPOSE_FILES" ]]; then
        success "Pinned release images are present"
    elif [[ "$DEPLOY_BUILD_API" == true && "$DEPLOY_BUILD_FRONTEND" == true ]]; then
        validate_build_env
        verify_frontend_desktop_runtime_on_remote
        log "Building API + frontend images in parallel on remote (BuildKit cache=${DEPLOY_BUILD_CACHE})..."
        local build_args
        build_args=$(collect_frontend_build_args)
        # Serial unless the target has headroom. Building the API set and the
        # Next.js image concurrently on a small host makes the kernel choose,
        # and it chooses the largest resident process — which is the API that is
        # still serving traffic. That is what killed production on 2026-08-04,
        # 98 seconds before the migration step ran, and it reports as
        # `Exited (137)` with `OOMKilled=false` because the cgroup never
        # triggered. Minutes of wall clock is the cheaper side of that trade.
        local avail_mb
        avail_mb=$(ssh_cmd "awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo" 2>/dev/null || echo 0)
        local parallel_floor="${XCELSIOR_DEPLOY_PARALLEL_BUILD_MIN_MB:-6144}"
        if [[ "${avail_mb:-0}" -ge "$parallel_floor" ]]; then
            log "Target reports ${avail_mb}MB available (>= ${parallel_floor}MB) — building in parallel"
            ssh_cmd "cd /opt/xcelsior && set -e
$build_prefix
api_pid=''
fe_pid=''
(docker compose --profile blue build api api-blue scheduler-worker bg-worker ssh-gateway ssh-gateway-blue) & api_pid=\$!
(docker compose build $build_args frontend) & fe_pid=\$!
wait \"\$api_pid\"
wait \"\$fe_pid\"
" || error "Parallel docker build failed"
        else
            warn "Target reports ${avail_mb}MB available (< ${parallel_floor}MB) — building serially to avoid OOM-killing the live API"
            ssh_cmd "cd /opt/xcelsior && set -e
$build_prefix
docker compose --profile blue build api api-blue scheduler-worker bg-worker ssh-gateway ssh-gateway-blue
docker compose build $build_args frontend
" || error "Serial docker build failed"
        fi
        success "API + frontend images built"
    elif [[ "$DEPLOY_BUILD_API" == true ]]; then
        log "Building API + scheduler-worker + bg-worker images (BuildKit cache=${DEPLOY_BUILD_CACHE})..."
        ssh_cmd "cd /opt/xcelsior && $build_prefix docker compose --profile blue build api api-blue scheduler-worker bg-worker ssh-gateway ssh-gateway-blue" || error "API/scheduler-worker/bg-worker/ssh-gateway build failed"
        success "API + scheduler-worker + bg-worker images built"
    elif [[ "$DEPLOY_BUILD_FRONTEND" == true ]]; then
        validate_build_env
        verify_frontend_desktop_runtime_on_remote
        log "Building frontend image (explicit build args, BuildKit cache=${DEPLOY_BUILD_CACHE})..."
        local build_args
        build_args=$(collect_frontend_build_args)
        ssh_cmd "cd /opt/xcelsior && $build_prefix docker compose build $build_args frontend" || error "Frontend build failed"
        success "Frontend image built"
    else
        log "Image build inputs unchanged — skipping docker image rebuilds"
    fi

    # These fingerprints mean activated, healthy inputs, not merely built images.
    # Persisting here lets a failed migration or partial rollout make the next
    # deploy skip the API/frontend activation it still owes. The callers record
    # them only after deploy_docker succeeds. Retries reuse Docker's build cache;
    # the memory-headroom check above still prevents unsafe parallel builds.

    # Run Alembic migrations (P3/C8 — fatal; silent-warn hides broken schema).
    # If this fails, aborting is far safer than running new code against an
    # old schema. A failed deploy can be rolled back; a corrupted schema can't.
    log "Running database migrations..."
    # `--no-deps`: the migration needs Postgres, which is on the host, and
    # nothing else. Without it `compose run` starts every `depends_on` of `api`,
    # including the bundled redis — which cannot bind 127.0.0.1:6379 on a host
    # whose own redis-server already holds it, goes unhealthy, and fails the
    # migration. That is how the 2026-10-05 redeploy stopped; it also left the
    # container crash-looping, ready to take the port the next time the
    # host's redis restarted.
    # A contract migration ships in the release after the code that stopped
    # writing what it drops is live (blue-green runs migrations while the old
    # release still serves). XCELSIOR_DEPLOY_MIGRATION_TARGET=<rev> stops this
    # release there; the next deploy, with it unset, finishes at head.
    local migration_target="${XCELSIOR_DEPLOY_MIGRATION_TARGET:-head}"
    [[ "$migration_target" == "head" || "$migration_target" =~ ^[0-9]{3}$ ]] \
        || error "XCELSIOR_DEPLOY_MIGRATION_TARGET must be head or a three-digit revision"
    # run_db_migrations.py also grants the runtime roles what the new schema
    # gives them (from this release's image), so a table this release created
    # is usable the moment its API goes live.
    ssh_cmd "cd /opt/xcelsior && python3 api/scripts/run_db_migrations.py --target ${migration_target}" || error "Migration or runtime grants failed — aborting before API activation."
    success "Migrations applied (target ${migration_target})"

    # ── Blue-green zero-downtime swap ────────────────────────────────────
    # Only roll the API when the image or runtime (.env) changed. Frontend-only
    # deploys must not touch the live API, ssh-gateway, or scheduler (keeps
    # running instances + web terminals connected).
    local final_port final_colour
    if [[ "$DEPLOY_BUILD_API" == true || "$DEPLOY_RUNTIME_CHANGED" == true ]]; then
        # Persisted outside /opt/xcelsior so rsync deploy does not reset colour.
        local live_colour
        live_colour=$(read_remote_api_colour)

        local standby_service standby_port live_service live_port
        if [[ "$live_colour" == "green" ]]; then
            live_service="api"        ; live_port=9500
            standby_service="api-blue"; standby_port=9501
        else
            live_service="api-blue"   ; live_port=9501
            standby_service="api"     ; standby_port=9500
        fi

        log "Blue-green deploy: live=$live_colour ($live_service:$live_port) → standby=$standby_service:$standby_port"

        # 1. Start the standby service on the other port
        log "Starting standby API on port $standby_port..."
        ssh_cmd "cd /opt/xcelsior && api/scripts/with-runtime-secrets.sh docker compose --profile blue up -d --no-deps $standby_service" || error "Standby API ($standby_service) failed to start"

        # 2. Require dependencies and runtime credentials, not just liveness.
        # /healthz can pass while NFS, auth, or terminal access is broken.
        if ! wait_for_api_readiness "$standby_port"; then
            warn "Standby API ($standby_service:$standby_port) failed readiness — aborting swap"
            ssh_cmd "cd /opt/xcelsior && docker compose --profile blue stop $standby_service 2>/dev/null" || true
            error "Blue-green swap aborted — live API ($live_service:$live_port) left running. Check standby logs and retry."
        fi
        success "Standby API ($standby_service:$standby_port) is ready"

        # 3. Swap nginx upstream to point at the standby (now primary)
        log "Swapping nginx upstream to port $standby_port..."
        ssh_cmd "sudo sed -i \
            -e '/upstream xcelsior_api/,/}/{ \
                s/server 127.0.0.1:${standby_port} backup;/server 127.0.0.1:${standby_port};/; \
                s/server 127.0.0.1:${standby_port};/server 127.0.0.1:${standby_port};/; \
                s/server 127.0.0.1:${live_port} backup;/server 127.0.0.1:${live_port} backup;/; \
                s/server 127.0.0.1:${live_port};/server 127.0.0.1:${live_port} backup;/ \
            }' /etc/nginx/sites-available/xcelsior && sudo nginx -t && sudo nginx -s reload" \
            || error "Nginx upstream swap failed"
        success "Nginx now routing to $standby_service:$standby_port"

        # 4. Gracefully stop the old live service (120s drain — terminals + SSE)
        log "Draining old API ($live_service:$live_port)..."
        ssh_cmd "cd /opt/xcelsior && docker compose --profile blue stop -t 120 $live_service" || warn "Old API stop returned non-zero"
        success "Old API ($live_service) stopped"

        # 5. Record the new live colour
        local new_colour
        if [[ "$live_colour" == "green" ]]; then new_colour="blue"; else new_colour="green"; fi
        store_remote_api_colour "$new_colour"
        success "Deploy state: $new_colour is now live"

        ssh_cmd "cd /opt/xcelsior && api/scripts/with-runtime-secrets.sh docker compose --profile blue up -d --no-deps scheduler-worker" || error "Scheduler-worker restart failed"
        success "Scheduler-worker restarted"

        ssh_cmd "cd /opt/xcelsior && api/scripts/with-runtime-secrets.sh docker compose --profile blue up -d --no-deps bg-worker" || error "bg-worker restart failed"
        success "bg-worker restarted"

        deploy_ssh_gateway_blue_green
    else
        log "API image/runtime unchanged — skipping blue-green swap (live API + ssh-gateway untouched)"
    fi

    if [[ "$DEPLOY_BUILD_FRONTEND" == true ]]; then
        ssh_cmd "cd /opt/xcelsior && docker compose up -d --no-deps frontend" || error "Frontend restart failed"
        success "Frontend restarted"
    else
        log "Frontend image unchanged — skipping frontend restart"
    fi

    log "Starting Jaeger (OTLP trace collector)..."
    ssh_cmd "cd /opt/xcelsior && docker compose up -d --no-deps jaeger" || warn "Jaeger failed to start — traces will not export"
    ssh_cmd "curl -sf http://127.0.0.1:4317 >/dev/null 2>&1 || true"  # gRPC port open check via compose health
    if ssh_cmd "docker ps --format '{{.Names}}' | grep -q jaeger"; then
        success "Jaeger running (UI http://127.0.0.1:16686 on server)"
    else
        warn "Jaeger container not running — set OTEL_EXPORTER_OTLP_ENDPOINT after fixing"
    fi

    # The collector is the host's OTLP ingress: the API's traces, container
    # logs, and Cowork events arriving through otel.xcelsior.ca. Loki is also
    # native Grafana's log datasource (127.0.0.1:3110).
    log "Starting the OTel collector, Loki and Tempo..."
    if ssh_cmd "cd /opt/xcelsior && docker compose up -d --no-deps loki tempo otel-collector"; then
        success "OTel collector, Loki and Tempo running"
    else
        warn "Observability services failed to start — Cowork events and container logs will not reach Loki"
    fi

    if [[ "${XCELSIOR_DEPLOY_SKIP_MCP:-0}" == "1" ]]; then
        warn "XCELSIOR_DEPLOY_SKIP_MCP=1 — skipping MCP blue-green promotion. Previous MCP replica remains live. Run a normal deploy after minting a valid XCELSIOR_MCP_SMOKE_TOKEN."
    else
    local mcp_live_colour mcp_live_service mcp_live_port mcp_standby_service mcp_standby_port
    mcp_live_colour=$(read_remote_mcp_colour)
    if [[ "$mcp_live_colour" == "green" ]]; then
        mcp_live_service=mcp; mcp_live_port=8770
        mcp_standby_service=mcp-blue; mcp_standby_port=8771
    else
        mcp_live_service=mcp-blue; mcp_live_port=8771
        mcp_standby_service=mcp; mcp_standby_port=8770
    fi
    # Live API port (post-swap) — the runtime smoke-token mint hits its
    # /oauth/token to mint a short-lived MCP-audience bearer.
    local live_colour_api live_port_api
    live_colour_api=$(read_remote_api_colour)
    if [[ "$live_colour_api" == "blue" ]]; then live_port_api=9501; else live_port_api=9500; fi
    log "MCP blue-green: live=$mcp_live_service:$mcp_live_port → standby=$mcp_standby_service:$mcp_standby_port"
    ssh_cmd "cd /opt/xcelsior && docker compose --profile blue up -d ${mcp_build}--no-deps $mcp_standby_service" \
        || error "Standby MCP failed to start; previous MCP remains live"
    local mcp_standby_ok=false
    for i in {1..30}; do
        if ssh_cmd "curl -sf --max-time 3 http://127.0.0.1:$mcp_standby_port/readyz >/dev/null"; then
            mcp_standby_ok=true
            break
        fi
        sleep 2
    done
    if [[ "$mcp_standby_ok" != true ]]; then
        ssh_cmd "cd /opt/xcelsior && docker compose --profile blue stop $mcp_standby_service" || true
        error "Standby MCP health failed; previous MCP remains live"
    fi
    # Real protocol gate: the official SDK performs bearer auth, initialize,
    # session negotiation, and tools/list on the direct standby port. The
    # token travels over stdin, never argv or the container environment.
    #
    # Token source (in order): a static XCELSIOR_MCP_SMOKE_TOKEN if present;
    # otherwise mint a short-lived MCP-audience token at runtime from the
    # MCP client credentials via the local /oauth/token endpoint. The mint
    # keeps no persistent secret and needs no elevated token TTL.
    ssh_cmd "cd /opt/xcelsior && \
        TOKEN=\$(sed -n 's/^XCELSIOR_MCP_SMOKE_TOKEN=//p' .env | tail -1); \
        if [ -z \"\$TOKEN\" ]; then \
          CID=\$(sed -n 's/^XCELSIOR_MCP_CLIENT_ID=//p' .env | tail -1); \
          CSEC=\$(sed -n 's/^XCELSIOR_MCP_CLIENT_SECRET=//p' .env | tail -1); \
          AUD=\$(sed -n 's/^XCELSIOR_MCP_RESOURCE_AUDIENCE=//p' .env | tail -1); \
          AUD=\${AUD:-https://mcp.xcelsior.ca/mcp}; \
          test -n \"\$CID\" && test -n \"\$CSEC\"; \
          TOKEN=\$(curl -sS --max-time 10 -X POST http://127.0.0.1:$live_port_api/oauth/token \
            -H 'Content-Type: application/x-www-form-urlencoded' \
            --data-urlencode 'grant_type=client_credentials' \
            --data-urlencode \"client_id=\$CID\" \
            --data-urlencode \"client_secret=\$CSEC\" \
            --data-urlencode \"resource=\$AUD\" \
            | python3 -c 'import sys,json; print(json.load(sys.stdin).get(\"access_token\",\"\"))'); \
        fi; \
        test -n \"\$TOKEN\"; \
        printf '%s' \"\$TOKEN\" | docker compose --profile blue exec -T \
          $mcp_standby_service node dist/protocol-smoke.js \
          http://127.0.0.1:$mcp_standby_port/mcp" \
        || {
            ssh_cmd "cd /opt/xcelsior && docker compose --profile blue stop $mcp_standby_service" || true
            error "MCP protocol smoke failed; previous MCP remains live"
        }
    ssh_cmd "for f in /etc/nginx/sites-available/xcelsior /etc/nginx/sites-available/mcp-xcelsior; do \
        [ -f \"\$f\" ] || continue; \
        sudo cp \"\$f\" \"\$f.pre-mcp-swap\"; \
        sudo sed -i \
          -e '/upstream xcelsior_mcp/,/}/{s/server 127.0.0.1:${mcp_standby_port} backup;/server 127.0.0.1:${mcp_standby_port};/;s/server 127.0.0.1:${mcp_live_port};/server 127.0.0.1:${mcp_live_port} backup;/}' \
          \"\$f\"; \
      done; sudo nginx -t && sudo nginx -s reload" \
        || {
            ssh_cmd "for f in /etc/nginx/sites-available/xcelsior /etc/nginx/sites-available/mcp-xcelsior; do \
                [ -f \"\$f.pre-mcp-swap\" ] && sudo mv \"\$f.pre-mcp-swap\" \"\$f\"; \
              done; sudo nginx -t && sudo nginx -s reload" || true
            ssh_cmd "cd /opt/xcelsior && docker compose --profile blue stop $mcp_standby_service" || true
            error "MCP Nginx swap failed; previous MCP restored"
        }
    # Keep the old replica alive until the canonical edge proves it can reach
    # the promoted colour. A bad route/certificate/upstream swap restores the
    # saved configs while the previous image is still serving.
    # Protected-resource metadata must be reachable *and* an unauthenticated
    # initialize must carry the RFC 9728 challenge that points at it. Without
    # the header a connector reports "couldn't connect" while our logs show an
    # ordinary 401 — nothing looks broken on either side, so it is checked here
    # on every deploy rather than left to a reviewer to discover.
    ssh_cmd "curl -fsS --max-time 10 \
        https://mcp.xcelsior.ca/.well-known/oauth-protected-resource \
        | grep -q 'resource' && \
      curl -sS --max-time 10 -o /dev/null -D - -X POST https://mcp.xcelsior.ca/mcp \
        -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
        --data '{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}' \
        | grep -qi '^www-authenticate:.*resource_metadata='" \
        || {
            ssh_cmd "for f in /etc/nginx/sites-available/xcelsior /etc/nginx/sites-available/mcp-xcelsior; do \
                [ -f \"\$f.pre-mcp-swap\" ] && sudo mv \"\$f.pre-mcp-swap\" \"\$f\"; \
              done; sudo nginx -t && sudo nginx -s reload" || true
            ssh_cmd "cd /opt/xcelsior && docker compose --profile blue stop $mcp_standby_service" || true
            error "Canonical MCP post-swap smoke failed; previous MCP restored"
        }
    ssh_cmd "sudo rm -f /etc/nginx/sites-available/xcelsior.pre-mcp-swap /etc/nginx/sites-available/mcp-xcelsior.pre-mcp-swap" || true
    ssh_cmd "cd /opt/xcelsior && docker compose --profile blue stop -t 120 $mcp_live_service" \
        || warn "Old MCP drain returned non-zero"
    if [[ "$mcp_live_colour" == "green" ]]; then
        store_remote_mcp_colour blue
    else
        store_remote_mcp_colour green
    fi
    success "MCP promoted on canonical and compatibility routes"
    fi  # end XCELSIOR_DEPLOY_SKIP_MCP guard

    # Final health check — whichever port is now live
    final_colour=$(read_remote_api_colour)
    if [[ "$final_colour" == "blue" ]]; then final_port=9501; else final_port=9500; fi

    log "Verifying API readiness on port $final_port ($final_colour)..."
    if ! wait_for_api_readiness "$final_port" 15; then
        error "Live API failed /readyz — deployment is incomplete. Inspect readiness before retrying."
    fi
    success "API is ready on port $final_port"

    log "Verifying worker PATCH OAuth gate in running API container…"
    local api_container
    api_container=$(ssh_cmd "docker ps --format '{{.Names}}' | grep -E 'xcelsior-api' | head -1" 2>/dev/null || true)
    if [[ -n "$api_container" ]] && ssh_cmd "docker exec $api_container sh -c 'grep -q client_credentials /app/api/routes/instances.py 2>/dev/null || grep -q client_credentials /app/routes/instances.py'" 2>/dev/null; then
        success "Worker PATCH accepts OAuth client_credentials"
    else
        warn "Worker PATCH OAuth gate missing in container — jobs may stick in leased/starting"
    fi

    log "Verifying /readyz and PayPal…"
    local readyz_out="" paypal_out=""
    # Background assignments live in subshells and leave these variables
    # empty, falsely reporting missing readiness probes and disabled PayPal.
    readyz_out=$(ssh_cmd "curl -sf --max-time 10 http://localhost:$final_port/readyz" 2>/dev/null) \
        || error "Live API readiness regressed during final verification"
    paypal_out=$(ssh_cmd "curl -sf --max-time 10 http://localhost:$final_port/api/billing/paypal/enabled" 2>/dev/null || true)
    if grep -q nfs_volumes <<<"$readyz_out"; then
        success "readyz includes nfs_volumes probe"
    else
        warn "readyz missing nfs_volumes — deploy may be on an older API build"
    fi
    if grep -q '"enabled":true' <<<"$paypal_out"; then
        success "PayPal enabled on API"
    else
        warn "PayPal not enabled — check PAYPAL_CLIENT_ID/SECRET in .env"
    fi

    # The container table is printed once, by the health checks that follow.

    # Dangling images and dangling build cache are unreferenced. Prune those
    # on every deploy. With the cache left on, keep records the next build
    # can still hit; `builder prune` without -a does not delete those.
    if [[ -n "$DEPLOY_RELEASE_COMPOSE_FILES" ]]; then
        log "Pruning dangling Docker images..."
        ssh_cmd "docker image prune -f >/dev/null 2>&1" || true
    elif [[ "$DEPLOY_BUILD_CACHE" == "1" ]]; then
        log "Pruning dangling Docker images and build cache..."
        ssh_cmd "docker image prune -f >/dev/null 2>&1; docker builder prune -f >/dev/null 2>&1" || true
    else
        log "Pruning unused Docker images and build cache..."
        ssh_cmd "docker image prune -af 2>/dev/null; docker builder prune -af --keep-storage=1G 2>/dev/null" || true
    fi
    success "Docker cleanup complete"
    success "Docker deployment complete (blue-green)"
}

deploy_systemd() {
    log "Deploying with systemd..."

    ssh_cmd << 'EOF'
set -e
cd /opt/xcelsior

# Create venv if needed
if [ ! -d venv ]; then
    python3.12 -m venv venv || python3.11 -m venv venv || python3 -m venv venv
fi

# Install dependencies
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Ensure .env exists
if [ ! -f .env ]; then
    echo "ERROR: .env file not found"
    exit 1
fi

# Restart services
sudo systemctl restart xcelsior-api
sudo systemctl restart xcelsior-health

# Wait and check health
sleep 5
if curl -sf http://localhost:9500/healthz > /dev/null; then
    echo "API is healthy!"
else
    echo "WARNING: Health check failed"
    sudo journalctl -u xcelsior-api --no-pager -n 50
fi

sudo systemctl status xcelsior-api --no-pager
EOF
    success "Systemd deployment complete"
}

# ── Rollback ──────────────────────────────────────────────────────────
rollback() {
    # This used to `docker compose down` — every service, a full outage — then
    # untar the newest backup and run a bare `docker compose up -d`. In the
    # blue-green layout that starts the green slot rather than the profiled blue
    # one nginx points at, plus the bundled redis, which cannot bind beside the
    # host's redis-server; `api` waits for redis to be healthy, so the API never
    # came back. An emergency command that turns a bad deploy into an outage is
    # worse than none.
    #
    # The reliable rollback is the tested path: deploy the previous commit. It
    # rebuilds, migrates (forward-only, by the expand-contract rule), and swaps
    # blue/green with health checks like any deploy. This prints exactly that.
    local record archive marker previous
    record=$(ssh_cmd "bash -s" << 'EOF'
# A retry can archive a synced checkout whose promotion never finished.
# Consult its recorded release marker, continuing to older backups as needed.
while IFS= read -r archive; do
    if marker=$(tar -xzOf "$archive" xcelsior/.deploy_hash 2>/dev/null) &&
        [[ "$marker" =~ ^[0-9a-f]{40}(@[0-9]{3})?$ ]]; then
        printf '%s\t%s\n' "$archive" "$marker"
        exit 0
    fi
done < <(ls -t /opt/xcelsior-backups/xcelsior_*.tar.gz 2>/dev/null)
exit 1
EOF
    ) || error "No backup records a valid deployed revision in /opt/xcelsior-backups."
    IFS=$'\t' read -r archive marker <<< "$record"
    previous=${marker%%@*}
    warn "Rollback requires redeploying the recorded source through the normal release path."
    echo
    echo "  The previous recorded release is $marker ($archive)."
    echo "  Stage the verified Stripe catalog and redeploy the recorded source."
    echo
    echo "    git -C \"$PROJECT_DIR\" worktree add --detach /tmp/xcelsior-rollback $previous"
    echo "    cp \"$PROJECT_DIR/.env\" /tmp/xcelsior-rollback/.env"
    echo "    cp \"$PROJECT_DIR/billing/stripe_catalog.json\" /tmp/xcelsior-rollback/billing/stripe_catalog.json"
    echo "    (cd /tmp/xcelsior-rollback && ./api/scripts/deploy.sh --docker)"
    echo
    echo "  Production's .env is kept by the deploy regardless of the copied one."
    exit 1
}

# ── Local Test Deployment ──────────────────────────────────────────────
deploy_test_local() {
    log "Deploying test environment locally..."

    # The xcelsior-test compose stack owns the `xcelsior_test` database.
    # .env.test points XCELSIOR_POSTGRES_DB/_DSN at `xcelsior_pytest` for the
    # local pytest suite (scripts/setup_pytest_db.sh) — the always-on stack
    # must never follow it there: its scheduler/autoscaler mutates pytest
    # fixtures mid-run and its pools camp on the pytest DB's connection
    # budget (observed as full-suite flakes and pool timeouts).
    local stack_db="${XCELSIOR_STACK_POSTGRES_DB:-xcelsior_test}"
    local pg_password
    pg_password=$(grep '^XCELSIOR_POSTGRES_PASSWORD=' "$ENV_FILE" | cut -d= -f2-)
    local stack_dsn="postgresql://xcelsior:${pg_password}@localhost:5432/${stack_db}"

    # It owns its redis too. That service runs with host networking, so where
    # the default compose project (or any redis) already holds 6379 the stack's
    # redis cannot bind, never turns healthy, and `depends_on: service_healthy`
    # holds the test API down. .env.test keeps 6379 for pytest, so only the
    # port is swapped here, keeping any password in the URL.
    local stack_redis_port="${XCELSIOR_STACK_REDIS_PORT:-6380}"
    local base_redis_url stack_redis_url
    base_redis_url=$(grep '^XCELSIOR_AUTH_REDIS_URL=' "$ENV_FILE" | cut -d= -f2-)
    stack_redis_url=$(printf '%s' "${base_redis_url:-redis://localhost:6379/0}" |
        sed -E "s#^(redis://([^@/]*@)?[^:/]+):[0-9]+#\1:${stack_redis_port}#")

    # Run Alembic migrations on the STACK database (not the pytest one)
    log "Running test database migrations (${stack_db})..."
    (
        cd "$PROJECT_DIR"
        export XCELSIOR_POSTGRES_DSN="$stack_dsn"
        source venv/bin/activate 2>/dev/null || true
        # C8 — fatal on migration failure. Silent-warn hides real bugs;
        # aborting here forces the operator to fix the migration before
        # any downstream test run looks deceptively green.
        alembic upgrade head || { echo "ERROR: alembic upgrade head failed"; exit 1; }
    ) || error "Test database migration failed — aborting."
    success "Test database migrated"

    # Start with docker compose using the test env file. Exported process env
    # wins over --env-file during compose interpolation, pinning every
    # component-built XCELSIOR_POSTGRES_DSN in docker-compose.yml to the
    # stack's own database, and the redis port and URL (which MCP inherits)
    # to the stack's own redis. Auth is persistent, as on prod: .env.test turns
    # it off for pytest, and gunicorn.conf.py refuses per-process auth with more
    # than one worker, so following .env.test left the test API crash-looping.
    # The scheduler is `active`, as on prod: paid launches need the native
    # scheduler to own the queue, and the compose default is `paused`.
    log "Starting test containers (redis on ${stack_redis_port})..."
    cd "$PROJECT_DIR"
    XCELSIOR_POSTGRES_DB="$stack_db" \
    XCELSIOR_POSTGRES_DSN="$stack_dsn" \
    XCELSIOR_REDIS_PORT="$stack_redis_port" \
    XCELSIOR_AUTH_REDIS_URL="$stack_redis_url" \
    XCELSIOR_SCHEDULER_MODE="${XCELSIOR_STACK_SCHEDULER_MODE:-active}" \
        docker compose --env-file .env.test -p xcelsior-test up -d --build

    # Wait for health
    local api_port
    api_port=$(grep '^XCELSIOR_BASE_URL=' "$ENV_FILE" | grep -oP ':\K[0-9]+' || echo "9501")
    log "Waiting for test API on port $api_port..."
    for i in {1..20}; do
        if curl -sf "http://localhost:$api_port/healthz" > /dev/null 2>&1; then
            success "Test API is healthy at http://localhost:$api_port"
            break
        fi
        if [[ $i -eq 20 ]]; then
            warn "Test API not responding. Check: docker compose -p xcelsior-test logs"
        fi
        sleep 2
    done

    docker compose -p xcelsior-test ps

    # Every customer launch is priced from the live price book. A new test
    # database has none until an admin prices its GPU types and publishes
    # (/api/admin/price-book), so say so instead of leaving every launch to be
    # refused without a reason.
    if docker compose -p xcelsior-test exec -T api python -c \
        "from db import pg_connection
with pg_connection() as conn:
    raise SystemExit(0 if conn.execute('SELECT 1 FROM live_price_book').fetchone() else 1)"; then
        success "Test stack has a live price book"
    else
        warn "Test stack ${stack_db} has no live price book: launches are refused until an admin publishes one (/api/admin/price-book)."
    fi

    switch_local_worker test

    success "Test environment running (worker -> test)"
    log "Restore prod: ./scripts/deploy.sh --test-stop"
}

stop_test_local() {
    log "Stopping test environment..."
    cd "$PROJECT_DIR"
    docker compose --env-file .env.test -p xcelsior-test down --remove-orphans
    switch_local_worker prod
    success "Test environment stopped; local worker restored to prod"
}

restore_prod_worker() {
    switch_local_worker prod
}

# ── Health Check ──────────────────────────────────────────────────────
health_check() {
    log "Running health checks..."

    if ! ssh_cmd "systemctl is-active --quiet nginx"; then
        warn "nginx not active under systemd — attempting repair"
        repair_nginx_systemd || warn "nginx repair failed"
    fi

    # Public check via nginx / Cloudflare with a short retry window after restarts
    local public_ok=false
    for _ in {1..10}; do
        if curl -sf "https://$DOMAIN/healthz" > /dev/null; then
            public_ok=true
            break
        fi
        sleep 2
    done
    if [ "$public_ok" = true ]; then
        success "Public endpoint healthy: https://$DOMAIN/healthz"
    else
        warn "Public endpoint not responding after retries"
    fi

    # Remote internal checks (separate calls for reliability)
    log "Docker status:"
    ssh_cmd "cd /opt/xcelsior && docker compose ps" || true

    log "API health:"
    local live_colour live_port
    live_colour=$(read_remote_api_colour)
    if [[ "$live_colour" == "blue" ]]; then live_port=9501; else live_port=9500; fi
    if ssh_cmd "curl -sf http://127.0.0.1:$live_port/healthz" &>/dev/null; then
        success "API healthy on port $live_port ($live_colour)"
    else
        warn "API not responding on port $live_port ($live_colour)"
    fi

    log "Nginx status:"
    ssh_cmd "sudo systemctl status nginx --no-pager -l | head -10" || true
}

# ── Post-deploy synthetic gate ───────────────────────────────────────
# A deploy is not done until the customer-facing checks pass against the site
# it just changed: sign in, the console, GPU browsing, pricing, a launch plan,
# the wallet, MCP and serverless (api/synthetic/README.md). The same suite runs
# every ten minutes from GitHub; here there is no next run to wait for, so one
# failed check (after its retry) fails the deploy, alerts on Telegram at once,
# and prints the rollback. XCELSIOR_DEPLOY_SKIP_SYNTHETIC=1 skips it, loudly.
synthetic_gate() {
    local label="$1"
    if [[ "${XCELSIOR_DEPLOY_SKIP_SYNTHETIC:-0}" == "1" ]]; then
        warn "XCELSIOR_DEPLOY_SKIP_SYNTHETIC=1 — skipping the post-deploy synthetic gate; nothing has checked the site as a customer would"
        return 0
    fi
    local suite="$PROJECT_DIR/api/synthetic"
    local results email password token chat
    results="$(mktemp -d "${TMPDIR:-/tmp}/xcelsior-synthetic-gate.XXXXXX")"
    email="${SYNTHETIC_EMAIL:-}"
    password="${SYNTHETIC_PASSWORD:-}"
    if [[ -z "$email" || -z "$password" ]] && [[ -f "$PROJECT_DIR/.env.audit" ]]; then
        [[ -n "$email" ]] || email="$(ENV_FILE="$PROJECT_DIR/.env.audit" get_env_value AUDIT_EMAIL)"
        [[ -n "$password" ]] || password="$(ENV_FILE="$PROJECT_DIR/.env.audit" get_env_value AUDIT_PASSWORD)"
    fi
    # The second test customer, for the tenancy check (api/synthetic/checks/tenancy.spec.ts).
    local tenant_b_email tenant_b_password
    tenant_b_email="${SYNTHETIC_TENANT_B_EMAIL:-}"
    tenant_b_password="${SYNTHETIC_TENANT_B_PASSWORD:-}"
    if [[ -z "$tenant_b_email" || -z "$tenant_b_password" ]] && [[ -f "$PROJECT_DIR/.env.audit-b" ]]; then
        [[ -n "$tenant_b_email" ]] || tenant_b_email="$(ENV_FILE="$PROJECT_DIR/.env.audit-b" get_env_value AUDIT_B_EMAIL)"
        [[ -n "$tenant_b_password" ]] || tenant_b_password="$(ENV_FILE="$PROJECT_DIR/.env.audit-b" get_env_value AUDIT_B_PASSWORD)"
    fi
    token="${XCELSIOR_TG_MONITOR_TOKEN:-}"
    chat="${XCELSIOR_TG_CHAT_ID:-}"
    if [[ -f "${ENV_FILE:-}" ]]; then
        [[ -n "$token" ]] || token="$(get_env_value XCELSIOR_TG_MONITOR_TOKEN)"
        [[ -n "$chat" ]] || chat="$(get_env_value XCELSIOR_TG_CHAT_ID)"
    fi

    log "Post-deploy synthetic gate: customer-facing checks against https://$DOMAIN"
    # A deploy started by a one-line SSH command never reads the shell profile
    # that puts nvm's Node on PATH, so npx was missing and the gate could not
    # start (2026-12-17). Load nvm here when npx is not already on PATH.
    if ! command -v npx >/dev/null 2>&1 && [[ -s "${NVM_DIR:-$HOME/.nvm}/nvm.sh" ]]; then
        set +u
        # shellcheck disable=SC1091
        source "${NVM_DIR:-$HOME/.nvm}/nvm.sh" >/dev/null 2>&1 || true
        set -u
    fi
    if [[ ! -d "$suite/node_modules/@playwright/test" ]]; then
        (cd "$suite" && npm ci --no-audit --no-fund --silent) || warn "Could not install the synthetic suite"
    fi
    # The suite's own exit status is not the verdict: the report is, so a
    # suite that could not start fails the gate instead of passing it. The
    # vital lane plus the sweep's critical checks (gate-sweep: every route's
    # access, the payment webhooks, one customer against another's records;
    # gate-console: the admin pages as a customer), about five minutes; the
    # sweep's warnings are left to its next scheduled run.
    (
        cd "$suite" &&
            SYNTHETIC_EMAIL="$email" SYNTHETIC_PASSWORD="$password" \
            SYNTHETIC_TENANT_B_EMAIL="$tenant_b_email" SYNTHETIC_TENANT_B_PASSWORD="$tenant_b_password" \
            SYNTHETIC_BASE_URL="https://$DOMAIN" SYNTHETIC_OUTPUT_DIR="$results" \
            npx playwright test --project=outside --project=console --project=gate-sweep --project=gate-console
    ) || true
    if XCELSIOR_TG_MONITOR_TOKEN="$token" XCELSIOR_TG_CHAT_ID="$chat" \
        python3 "$SCRIPT_DIR/synthetic_alerts.py" gate --report "$results/report.json" --label "$label"; then
        success "Post-deploy synthetic gate passed"
        rm -rf "$results"
        return 0
    fi
    warn "Report and screenshots: $results"
    error "Post-deploy synthetic gate FAILED: this release is live and a customer-facing check fails. Roll back with: $0 --rollback"
}

# ── Main ──────────────────────────────────────────────────────────────
print_usage() {
    cat << EOF
${BOLD}Xcelsior Deployment Script${NC}

${CYAN}Usage:${NC}
  $0                    Full production deploy (backup, sync, build, restart)
  $0 --quick            Quick prod deploy (sync + restart, no rebuild)
  $0 --test             Deploy test stack + switch local GPU worker to test API
  $0 --test-stop        Stop test stack + restore local GPU worker to prod
  $0 --worker-prod      Restore local GPU worker to prod (no deploy)
  $0 --worker-test      Point local GPU worker at test API (stack must be up)
  $0 --setup            First-time server setup
  $0 --ssl              Setup SSL certificates
  $0 --rollback         Print the previous release and redeploy commands
  $0 --health           Run health checks
  $0 --fix-infra        Repair nginx systemd + start Jaeger on prod (no full deploy)
  $0 --post-merge       Deploy main + migrations + health + post_merge_smoke.sh
  $0 --smoke            Run post_merge_smoke.sh locally (no deploy)
  $0 --systemd          Deploy using systemd instead of Docker
  $0 --drain-host ID    Mark a worker host as draining
  $0 --undrain-host ID  Restore a drained worker host
  $0 --guard-host ID    Fail unless a drained host has no active interactive or serverless workers
  $0 --help             Show this help

${CYAN}Environment files:${NC}
  .env                  Production config → deployed to VPS
  .env.test             Test config → used locally for testing

${CYAN}Environment variables:${NC}
  XCELSIOR_DEPLOY_USER  SSH user (default: root; linuxuser was the Vultr box)
  XCELSIOR_DEPLOY_HOST  VPS IP (default: 46.225.20.97)
  XCELSIOR_SSH_KEY      SSH key path (default: ~/.ssh/xcelsior)
  XCELSIOR_DEPLOY_SYNC  rsync (default, fast delta) or tarball (legacy)
  XCELSIOR_DEPLOY_COMPRESS  zstd (default) | gzip | none — installs zstd/pigz/rsync as needed
  XCELSIOR_DEPLOY_TIMING  Set to 1 to log per-step durations
  XCELSIOR_DEPLOY_SYNC_HOSTS  Comma-separated mirror hosts (rsync-only, parallel)
  XCELSIOR_DEPLOY_BUILD_CACHE  1 (default) keep BuildKit cache between deploys; still prune dangling images and dangling build cache
  XCELSIOR_DEPLOY_IMAGE_MANIFEST  Pull pinned GHCR images built by release_images.py, including MCP, instead of building on prod
  XCELSIOR_DEPLOY_GHCR_AUTH  host (default) or github-cli for short-lived pull tokens from the workstation
  XCELSIOR_DOCKER_BUILD_CACHE_DIR  Remote cache dir (default: /opt/xcelsior-backups/docker-build-cache)
  XCELSIOR_SSH_CONTROL_PATH  SSH mux socket (default: ~/.ssh/cm-xcelsior-%r@%h:%p)
  XCELSIOR_DEPLOY_SLURM_PLACEMENT  1 places jobs on Slurm. Every other value leaves placement off. Charging is not a deploy switch.

${CYAN}Examples:${NC}
  # First-time setup
  ./scripts/deploy.sh --setup
  ./scripts/deploy.sh --ssl
  ./scripts/deploy.sh

  # Normal production deployment
  ./scripts/deploy.sh

  # Quick production update (no rebuild)
  ./scripts/deploy.sh --quick

  # Run test environment locally
  ./scripts/deploy.sh --test

  # Stop test environment and restore prod worker
  ./scripts/deploy.sh --test-stop

  # Manually switch worker only
  ./scripts/deploy.sh --worker-prod
  ./scripts/deploy.sh --worker-test

  # Worker maintenance
  ./scripts/deploy.sh --drain-host gpu-worker-01
  ./scripts/deploy.sh --guard-host gpu-worker-01
  ./scripts/deploy.sh --undrain-host gpu-worker-01
EOF
}

main() {
    case "${1:-}" in
        --help|-h)
            print_usage
            exit 0
            ;;
        ""|--docker|--quick|--post-merge)
            prepare_release_images
            ;;
    esac

    init_deploy_targets
    init_deploy_compress
    ensure_local_deploy_tools
    init_rsync_compress

    echo -e "${CYAN}${BOLD}"
    echo "╔════════════════════════════════════════════════╗"
    echo "║         XCELSIOR DEPLOYMENT SCRIPT             ║"
    echo "║              xcelsior.ca                       ║"
    echo "╚════════════════════════════════════════════════╝"
    echo -e "${NC}"

    if [[ ${#DEPLOY_SYNC_HOSTS[@]} -gt 0 ]]; then
        log "Mirror sync hosts: ${DEPLOY_SYNC_HOSTS[*]} (code-only, parallel with primary deploy)"
    fi

    case "${1:-}" in
        --test)
            TARGET_ENV="test"
            resolve_env
            deploy_test_local
            ;;
        --test-stop)
            TARGET_ENV="test"
            resolve_env
            stop_test_local
            ;;
        --worker-prod)
            restore_prod_worker
            ;;
        --worker-test)
            switch_local_worker test
            ;;
        --setup)
            TARGET_ENV="prod"
            resolve_env
            check_ssh
            setup_server
            setup_systemd
            success "Setup complete. Run --ssl next, then deploy."
            ;;
        --ssl)
            TARGET_ENV="prod"
            resolve_env
            check_ssh
            setup_ssl
            success "SSL setup complete. Ready for deployment."
            ;;
        --quick)
            TARGET_ENV="prod"
            resolve_env
            check_ssh
            apply_slurm_placement_policy
            detect_deploy_inputs
            require_local_docker_build_catalog
            sync_code
            if [[ "$DEPLOY_INSTALL_NGINX" == true ]]; then
                install_nginx_configs
            else
                log "Nginx configs unchanged — skipping"
            fi
            deploy_docker
            wait_mirror_syncs
            persist_deploy_inputs
            local quick_hash
            quick_hash=$(git -C "$PROJECT_DIR" rev-parse HEAD 2>/dev/null || echo "unknown")
            ssh_cmd "echo '$quick_hash' | sudo tee /opt/xcelsior/.deploy_hash > /dev/null"
            synthetic_gate "prod quick deploy ${quick_hash:0:8}"
            ;;
        --rollback)
            check_ssh
            rollback
            health_check
            ;;
        --health)
            check_ssh
            health_check
            ;;
        --fix-infra)
            TARGET_ENV="prod"
            resolve_env
            check_ssh
            repair_nginx_systemd
            install_nginx_configs
            ssh_cmd "cd /opt/xcelsior && docker compose pull jaeger 2>/dev/null; docker compose up -d --no-deps jaeger" \
                || warn "Jaeger start failed"
            health_check
            log "OTEL in API logs:"
            ssh_cmd "docker ps --format '{{.Names}}' | grep -E 'api|jaeger'" || true
            ssh_cmd "docker logs \$(docker ps --format '{{.Names}}' | grep api-blue | head -1) 2>&1 | grep OTEL | tail -3" \
                || ssh_cmd "docker logs \$(docker ps --format '{{.Names}}' | grep -E '^xcelsior-api-' | grep -v blue | head -1) 2>&1 | grep OTEL | tail -3" \
                || true
            success "Infrastructure repair complete"
            ;;
        --smoke)
            bash "$SCRIPT_DIR/post_merge_smoke.sh"
            ;;
        --post-merge)
            TARGET_ENV="prod"
            resolve_env
            ensure_prod_worker_if_test
            check_ssh
            apply_slurm_placement_policy
            detect_deploy_inputs
            require_local_docker_build_catalog
            backup_current
            sync_code
            if [[ "$DEPLOY_INSTALL_NGINX" == true ]]; then
                install_nginx_configs
            fi
            deploy_docker
            wait_mirror_syncs
            persist_deploy_inputs
            local_hash=$(git -C "$PROJECT_DIR" rev-parse HEAD 2>/dev/null || echo "unknown")
            ssh_cmd "echo '$local_hash' | sudo tee /opt/xcelsior/.deploy_hash > /dev/null"
            health_check
            bash "$SCRIPT_DIR/post_merge_smoke.sh"
            synthetic_gate "prod post-merge ${local_hash:0:8}"
            success "Post-merge deploy + smoke complete"
            ;;
        --systemd)
            TARGET_ENV="prod"
            resolve_env
            check_ssh
            apply_slurm_placement_policy
            backup_current
            sync_code
            install_nginx_configs
            deploy_systemd
            wait_mirror_syncs
            health_check
            ;;
        --drain-host)
            TARGET_ENV="prod"
            resolve_env
            [[ -n "${2:-}" ]] || error "Missing host ID for --drain-host"
            drain_worker_host "$2"
            ;;
        --undrain-host)
            TARGET_ENV="prod"
            resolve_env
            [[ -n "${2:-}" ]] || error "Missing host ID for --undrain-host"
            undrain_worker_host "$2"
            ;;
        --guard-host)
            TARGET_ENV="prod"
            resolve_env
            [[ -n "${2:-}" ]] || error "Missing host ID for --guard-host"
            guard_worker_host "$2"
            ;;
        ""|--docker)
            TARGET_ENV="prod"
            resolve_env
            ensure_prod_worker_if_test
            check_ssh
            apply_slurm_placement_policy
            detect_deploy_inputs

            # ── Smart conditional steps ──
            local local_hash remote_hash
            local_hash=$(git -C "$PROJECT_DIR" rev-parse HEAD 2>/dev/null || echo "unknown")
            remote_hash=$(ssh_cmd "cat /opt/xcelsior/.deploy_hash 2>/dev/null" || echo "none")

            if [[ "$local_hash" == "$remote_hash" && "$DEPLOY_BUILD_API" == false && "$DEPLOY_BUILD_FRONTEND" == false && "$DEPLOY_INSTALL_NGINX" == false && "$DEPLOY_RUNTIME_CHANGED" == false ]]; then
                log "Remote is already at ${BOLD}${local_hash:0:8}${NC} — nothing to deploy."
                health_check
                exit 0
            fi

            require_local_docker_build_catalog
            backup_current
            sync_code
            ensure_prod_spire_enrollment

            if [[ "$DEPLOY_INSTALL_NGINX" == true ]]; then
                install_nginx_configs
            else
                log "Nginx configs unchanged — skipping"
            fi

            deploy_docker

            wait_mirror_syncs
            persist_deploy_inputs
            # A release stopped at a staged migration target is not complete:
            # record the target so the next deploy of this commit is not
            # skipped as "nothing to deploy" and finishes the migration.
            local deployed_marker="$local_hash"
            if [[ -n "${XCELSIOR_DEPLOY_MIGRATION_TARGET:-}" && "${XCELSIOR_DEPLOY_MIGRATION_TARGET}" != head ]]; then
                deployed_marker="${local_hash}@${XCELSIOR_DEPLOY_MIGRATION_TARGET}"
            fi
            ssh_cmd "echo '$deployed_marker' | sudo tee /opt/xcelsior/.deploy_hash > /dev/null"
            health_check
            synthetic_gate "prod deploy ${local_hash:0:8}"
            success "Deployment complete! Visit https://$DOMAIN"
            ;;
        *)
            error "Unknown option: $1. Use --help for usage."
            ;;
    esac
}

main "$@"
