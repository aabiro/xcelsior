#!/usr/bin/env bash
# install.sh — Bootstrap installer for Xcelsior provider nodes.
#
# Usage:
#   curl -fsSL https://xcelsior.ca/install.sh | bash
#   bash install.sh --wizard          # Full interactive wizard
#   bash install.sh --agent-only      # Just install the worker agent
#   bash install.sh --uninstall       # Remove systemd units + config
#   bash install.sh --update          # Re-download agent + restart
#   bash install.sh --help
#
set -euo pipefail

XCELSIOR_API="${XCELSIOR_API_URL:-https://xcelsior.ca}"
# Your settings stay in your home directory; systemd reads worker.env as root
# before the service starts, so the worker never needs access to your home.
CONFIG_DIR="${XCELSIOR_CONFIG_DIR:-$HOME/.xcelsior}"
ENV_FILE="$CONFIG_DIR/worker.env"
# The worker runs as a dedicated system user, from code that user owns (so the
# agent can self-update). Root-only steps (mounts, encrypted volumes) go through
# xcelsior-privd, a root helper that validates every request (issue #65).
SERVICE_USER="xcelsior"
INSTALL_DIR="${XCELSIOR_INSTALL_DIR:-/opt/xcelsior}"
LIB_DIR="$INSTALL_DIR/lib"
AGENT_PATH="$INSTALL_DIR/worker_agent.py"
VENV_DIR="$INSTALL_DIR/venv"
VENV_PYTHON="$VENV_DIR/bin/python3"
PRIVD_DIR="/usr/local/libexec/xcelsior"
PRIVD_CONF="/etc/xcelsior/privileged.conf"
AGENT_TLS_DIR="/etc/xcelsior/agent-tls"
# Host identity for agent.xcelsior.ca (issue #67): a SPIRE agent attests once with
# a single-use join token, then the worker gets hourly X.509-SVIDs (CN=<host_id>).
SPIRE_VERSION="1.11.2"
SPIRE_SHA256_AMD64="ac53853d478175f15cec8a3757d71638d0821126c0d69583ed4141399e01c49f"
SPIRE_SHA256_ARM64="256a8c027eb028c40d27b8d9620763923537102178b3abf698ea12882856cca4"
SVID_DIR="/run/xcelsior-svid"
SPIRE_SOCKET="/run/spire/agent/public/api.sock"
# Our own tailscaled instance: never touches a provider's personal Tailscale.
MESH_SOCKET="/var/run/tailscale-xcelsior.sock"
readonly WIZARD_PACKAGE="@xcelsior-gpu/wizard@0.1.13"
AGENT_SIGNING_PUB_EMBEDDED='-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEAa8ybnMNSvU/2/QRbDJ5Y1F6LzusKKu1ACYMeMhyyRXs=
-----END PUBLIC KEY-----'

RED='\033[0;31m'
GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${CYAN}[xcelsior]${NC} $*"; }
ok()    { echo -e "${GREEN}[✓]${NC} $*"; }
warn()  { echo -e "${YELLOW}[!]${NC} $*"; }

# ── Stopping, and saying where the fix is ────────────────────────────
# Every stop names an issue from hosts/host_issues.py (install_*), so the
# dashboard page this installer links to shows what happened, why, how to fix
# it and how to start again. fail_as <code> <message> stops with that issue;
# fail <message> stops with the issue of the step running (INSTALL_STAGE_CODE).
# A stop inside run_step's background step also writes the issue to
# _ISSUE_FILE, so the installer itself still knows it when it exits.

INSTALL_STAGE_CODE="install_step_failed"
INSTALL_ISSUE_CODE=""
INSTALL_FAIL_MESSAGE=""
INSTALL_FAILED_STEP=""
INSTALL_REPORTED=""
INSTALL_NO_HEARTBEAT=""
_ISSUE_FILE=""

_stop_with() {
    INSTALL_ISSUE_CODE="$1"
    INSTALL_FAIL_MESSAGE="$2"
    if [ -n "$_ISSUE_FILE" ]; then
        printf '%s\t%s\n' "$1" "$2" > "$_ISSUE_FILE" 2>/dev/null || true
    fi
    echo -e "${RED}[✗]${NC} $2"
    exit 1
}
fail()    { _stop_with "${INSTALL_STAGE_CODE:-install_step_failed}" "$*"; }
fail_as() { local code="$1"; shift; _stop_with "$code" "$*"; }
# _stage <code>: what a failure in the step that starts now means.
_stage()  { INSTALL_STAGE_CODE="$1"; }

# ── This install, live on the dashboard ──────────────────────────────
# A command copied from the dashboard carries a setup token
# (XCELSIOR_SETUP_TOKEN, an install the owner started there). The installer
# then posts each step to that install, and the owner watches it on the
# hosting page. The token goes only in a request header read from a private
# file: never on a command line, never in the install log, never to a child
# process. It can do nothing but post this install's steps. Without one,
# nothing is sent. A post never stops the install and is bounded to a few
# seconds; after Xcelsior fails to answer once, or refuses the token, the
# install stops posting and carries on.

SETUP_TOKEN="${XCELSIOR_SETUP_TOKEN:-}"
unset XCELSIOR_SETUP_TOKEN
SETUP_SESSION_ID=""
SETUP_HEADER_FILE=""
STEP_TITLE=""

# _json_str <text>: the text as a JSON string.
_json_str() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    s="${s//$'\n'/\\n}"
    s="${s//$'\t'/ }"
    s="${s//$'\r'/}"
    s="${s//$'\e'/\\u001b}"
    s="${s//[[:cntrl:]]/}"
    printf '"%s"' "$s"
}

# _event_json <kind> <level> <issue code or ""> <message> <data JSON>
_event_json() {
    local at code=null
    printf -v at '%(%s)T' -1
    [ -n "$3" ] && code="\"$3\""
    printf '{"at":%s,"kind":"%s","level":"%s","message":%s,"issue_code":%s,"data":%s}' \
        "$at" "$1" "$2" "$(_json_str "$4")" "$code" "${5:-{\}}"
}

# _step_data <status>: the step running now, for the dashboard's progress.
_step_data() {
    printf '{"step":%s,"n":%s,"of":%s,"status":"%s"}' \
        "$(_json_str "${STEP_TITLE:-Setup}")" "${STEP_NOW:-0}" "${STEP_TOTAL:-0}" "$1"
}

_setup_off() {
    SETUP_TOKEN=""
    case "$1" in
        refused) warn "The dashboard link in this command has expired, so this install is not shown on the dashboard. The install continues." ;;
        *) warn "Xcelsior did not answer, so this install's progress is not shown on the dashboard. The install continues." ;;
    esac
}

# _setup_send <state> <events JSON array>: post to this install's page. Never fails.
_setup_send() {
    [ -n "$SETUP_TOKEN" ] || return 0
    command -v curl >/dev/null 2>&1 || return 0
    local state="$1" events="$2" host_id host_json=null body reply code sid
    host_id="$(_env_value XCELSIOR_HOST_ID 2>/dev/null || true)"
    [ -n "$host_id" ] && host_json="$(_json_str "$host_id")"
    if [ -z "$SETUP_HEADER_FILE" ] || [ ! -f "$SETUP_HEADER_FILE" ]; then
        SETUP_HEADER_FILE="$(mktemp 2>/dev/null)" || return 0
        chmod 600 "$SETUP_HEADER_FILE" 2>/dev/null || true
        printf 'X-Setup-Token: %s\n' "$SETUP_TOKEN" > "$SETUP_HEADER_FILE"
    fi
    body="{\"state\":\"$state\",\"host_id\":$host_json,\"events\":$events}"
    if ! reply="$(printf '%s' "$body" | curl -sS --connect-timeout 2 --max-time 4 \
        -X POST -H "@$SETUP_HEADER_FILE" -H 'Content-Type: application/json' \
        --data-binary @- -w '\n%{http_code}' "$XCELSIOR_API/api/hosts/setup/events" 2>/dev/null)"; then
        _setup_off unreachable
        return 0
    fi
    code="${reply##*$'\n'}"
    case "$code" in
        2??)
            sid="$(printf '%s' "${reply%$'\n'*}" \
                | sed -n 's/.*"session_id"[[:space:]]*:[[:space:]]*"\(setup-[A-Za-z0-9_-]*\)".*/\1/p' \
                | head -n1)"
            [ -n "$sid" ] && SETUP_SESSION_ID="$sid"
            ;;
        401|403|404) _setup_off refused ;;
        *) _log "the dashboard did not take this install's progress (HTTP $code)" ;;
    esac
    return 0
}

# _setup_step <status>: one step's progress (running, ok or fail).
_setup_step() {
    [ -n "$SETUP_TOKEN" ] && [ "${STEP_NOW:-0}" -gt 0 ] || return 0
    local message
    case "$1" in
        running) message="Step $STEP_NOW of $STEP_TOTAL: $STEP_TITLE" ;;
        ok) message="$STEP_TITLE: done" ;;
        *) message="$STEP_TITLE: stopped" ;;
    esac
    printf '%s' "$(_event_json install.step "$([ "$1" = fail ] && echo error || echo info)" "" "$message" "$(_step_data "$1")")"
}

# _redacted_log_tail: the install log's last lines, with nothing secret left in them.
_redacted_log_tail() {
    [ -r "$INSTALL_LOG" ] || return 0
    tail -n 20 "$INSTALL_LOG" 2>/dev/null | sed -E \
        -e 's/(bearer[[:space:]]+)[^[:space:]"'"'"'&]+/\1[redacted]/gI' \
        -e 's/((bearer|token|api[_-]?key|secret|password|passwd|authorization)([[:space:]]*[:=][[:space:]]*|[[:space:]]+)"?)[^[:space:]"'"'"'&]+/\1[redacted]/gI' \
        -e 's/([?&](sig|signature|token|key|x-amz-[a-z-]+)=)[^&[:space:]]+/\1[redacted]/gI' \
        -e 's/xcs_[A-Za-z0-9_-]{8,}/[redacted]/g' \
        -e 's/[A-Za-z0-9_-]{40,}/[redacted]/g' \
        | cut -c1-300
}

_log_tail_json() {
    local out="" line
    while IFS= read -r line; do
        out="${out:+$out,}$(_json_str "$line")"
    done < <(_redacted_log_tail)
    printf '[%s]' "$out"
}

_urlencode() {
    local s="$1" out="" c i
    for ((i = 0; i < ${#s}; i++)); do
        c="${s:i:1}"
        case "$c" in
            [A-Za-z0-9._~-]) out+="$c" ;;
            *) printf -v c '%%%02X' "'$c"; out+="$c" ;;
        esac
    done
    printf '%s' "$out"
}

# _panel_url <issue code>: the dashboard page that explains it, for this machine.
_panel_url() {
    local url="$XCELSIOR_API/dashboard/hosting?issue=$1" host_id
    [ -n "$SETUP_SESSION_ID" ] && url+="&session=$SETUP_SESSION_ID"
    host_id="$(_env_value XCELSIOR_HOST_ID 2>/dev/null || true)"
    [ -n "$host_id" ] && url+="&host=$(_urlencode "$host_id")"
    printf '%s' "$url"
}

# _report_issue <code> <message> [level]: say where the fix is, here and on the dashboard.
_report_issue() {
    local code="$1" message="$2" level="${3:-error}" events step_event data
    INSTALL_REPORTED=1
    step_event="$(_setup_step fail)"
    data="{\"step\":$(_json_str "${INSTALL_FAILED_STEP:-${STEP_TITLE:-Setup}}"),\"log_tail\":$(_log_tail_json)}"
    events="${step_event:+$step_event,}$(_event_json install.failed "$level" "$code" "$message" "$data")"
    _setup_send failed "[$events]"
    echo ""
    echo -e "${RED}[✗]${NC} What happened and how to fix it, on your dashboard (sign in if asked):"
    echo "    $(_panel_url "$code")"
    info "When it is fixed, run the same install command again."
}

# _on_exit: an install that stopped says what stopped it, and where the fix is.
_on_exit() {
    local rc=$? code message
    set +e
    trap - EXIT
    if [ "$rc" -ne 0 ] && [ -z "$INSTALL_REPORTED" ]; then
        if [ "$rc" -eq 130 ]; then
            INSTALL_REPORTED=1
            _setup_send failed "[$(_event_json install.failed warn install_step_failed \
                "The installer was stopped before it finished." \
                "{\"step\":$(_json_str "${STEP_TITLE:-Setup}")}")]"
        else
            code="$INSTALL_ISSUE_CODE"
            message="$INSTALL_FAIL_MESSAGE"
            if [ -z "$code" ] && [ -n "$_ISSUE_FILE" ] && [ -s "$_ISSUE_FILE" ]; then
                IFS=$'\t' read -r code message < "$_ISSUE_FILE"
            fi
            code="${code:-${INSTALL_STAGE_CODE:-install_step_failed}}"
            [ -n "$message" ] \
                || message="${INSTALL_FAILED_STEP:-${STEP_TITLE:-A step}} failed (exit code $rc)."
            _report_issue "$code" "$message" error
        fi
    fi
    [ -n "$_ISSUE_FILE" ] && rm -f "$_ISSUE_FILE"
    [ -n "$SETUP_HEADER_FILE" ] && rm -f "$SETUP_HEADER_FILE"
    return 0
}

# _install_finished: the dashboard hears that the install reached its end.
_install_finished() {
    local events step_event host_id
    step_event="$(_setup_step ok)"
    host_id="$(_env_value XCELSIOR_HOST_ID 2>/dev/null || true)"
    events="${step_event:+$step_event,}$(_event_json install.finished info "" \
        "The installer finished; the worker is running." "{\"host_id\":$(_json_str "$host_id")}")"
    _setup_send finished "[$events]"
}

# ── Output: one line per step ────────────────────────────────────────
# Long steps (downloads, Python packages, Tailscale, the proxy) write their
# output to the install log behind a spinner. The host sees one line per
# step, and the last lines of the log only when a step fails.

INSTALL_LOG="${XCELSIOR_INSTALL_LOG:-$CONFIG_DIR/install.log}"
SPINNER_FRAMES=(⠋ ⠙ ⠹ ⠸ ⠼ ⠴ ⠦ ⠧ ⠇ ⠏)
STEP_TOTAL=0
STEP_NOW=0

_open_log() {
    [ -n "${_LOG_READY:-}" ] && return 0
    if ! { mkdir -p "$(dirname "$INSTALL_LOG")" && touch "$INSTALL_LOG"; } 2>/dev/null; then
        INSTALL_LOG="$(mktemp)"
    fi
    chmod 600 "$INSTALL_LOG" 2>/dev/null || true
    _LOG_READY=1
}

_log() {
    _open_log
    printf '%s\n' "$*" >> "$INSTALL_LOG" 2>/dev/null || true
}

_show_log_tail() {
    echo -e "${RED}[✗]${NC} $1 failed. The last lines of $INSTALL_LOG:"
    tail -n 20 "$INSTALL_LOG" 2>/dev/null | sed 's/^/    /'
}

# step <title>: "Step 2 of 5  Connecting your account", on the manual paths only
# (main sets STEP_TOTAL; the wizard sources these functions without it).
step() {
    [ "$STEP_TOTAL" -gt 0 ] || return 0
    local done_event
    done_event="$(_setup_step ok)"
    STEP_NOW=$((STEP_NOW + 1))
    STEP_TITLE="$*"
    if [ "$STEP_NOW" -gt 1 ]; then
        echo ""
    fi
    echo -e "${CYAN}Step $STEP_NOW of $STEP_TOTAL${NC}  $*"
    if [ -n "$SETUP_TOKEN" ]; then
        _setup_send running "[${done_event:+$done_event,}$(_setup_step running)]"
    fi
}

_spinner_on() { [ -t 1 ] && [ "${TERM:-dumb}" != dumb ]; }

# run_step [--sudo] <label> <command...>: runs a long step with its output in
# the install log and a spinner on a terminal. A failure shows the log's last
# lines and stops the installer.
run_step() {
    local needs_sudo="" label pid rc=0 frame=0
    if [ "$1" = "--sudo" ]; then
        needs_sudo=1
        shift
    fi
    label="$1"
    shift
    _log "── $label"
    if _spinner_on && [ -n "$needs_sudo" ] && [ "$(id -u)" != 0 ]; then
        # Asked here, in the open: a password prompt under the spinner is hidden.
        sudo -v || fail_as install_step_failed "Administrator access is needed for: $label"
    fi
    "$@" >> "$INSTALL_LOG" 2>&1 &
    pid=$!
    if _spinner_on; then
        while kill -0 "$pid" 2>/dev/null; do
            printf '\r\033[K%s %s' "${SPINNER_FRAMES[frame % ${#SPINNER_FRAMES[@]}]}" "$label"
            frame=$((frame + 1))
            sleep 0.1
        done
        printf '\r\033[K'
    fi
    wait "$pid" || rc=$?
    if [ "$rc" -ne 0 ]; then
        INSTALL_FAILED_STEP="$label"
        _show_log_tail "$label"
        exit "$rc"
    fi
}

# quietly <command...>: a short command whose chatter ("Created symlink ...")
# belongs in the log. A failure still shows the log's last lines and stops.
quietly() {
    local rc=0
    _open_log
    "$@" >> "$INSTALL_LOG" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then
        INSTALL_FAILED_STEP="$*"
        _show_log_tail "$*"
        exit "$rc"
    fi
}

# ── Questions ────────────────────────────────────────────────────────
# Answers are read from the terminal, never from stdin. Under
# `curl ... | bash` stdin is the script itself: a plain `read` met its end,
# and set -e stopped a first install without a word, right after it began
# to ask for the Host ID.

have_terminal() { { : </dev/tty; } 2>/dev/null; }

# ask <variable> <prompt> [secret]
ask() {
    local _answer=""
    if [ "${3:-}" = secret ]; then
        IFS= read -rsp "$2" _answer </dev/tty || true
        echo "" >&2
    else
        IFS= read -rp "$2" _answer </dev/tty || true
    fi
    printf -v "$1" '%s' "$_answer"
}

_trim() {
    local s="$1"
    s="${s#"${s%%[![:space:]]*}"}"
    printf '%s' "${s%"${s##*[![:space:]]}"}"
}

# ── Which GPUs this machine rents out ────────────────────────────────
# On a machine with more than one GPU the host ticks the ones to rent out.
# worker.env's XCELSIOR_GPU_UUIDS then names them, and the worker never
# reports, benchmarks or rents out another (agent 2.5.5). One GPU: no
# question and no setting, so the worker offers every GPU, as before. The
# wizard asks the same question in its own steps.

GPU_UUID_RE='^GPU-[A-Za-z0-9-]{1,100}$'
HOST_GPUS=()        # "index|uuid|label" per GPU, in nvidia-smi's order
GPU_PICKED=()       # 1 = rent out, 0 = keep, per HOST_GPUS entry
RENTED_GPU_UUIDS="" # comma-separated; empty on a one-GPU machine

# Prints "index|uuid|label" per GPU, in nvidia-smi's order (PCI bus order,
# which follows the slots on most boards). Labels read "RTX 4090 · 24 GB", as
# in the wizard.
list_host_gpus() {
    local out index uuid name mib tenths size
    out="$(nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv,noheader,nounits 2>/dev/null)" || return 0
    while IFS=',' read -r index uuid name mib _; do
        index="$(_trim "$index")"
        uuid="$(_trim "$uuid")"
        name="$(_trim "$name")"
        mib="$(_trim "$mib")"
        mib="${mib%%.*}"
        if ! [[ "$index" =~ ^[0-9]+$ && "$uuid" =~ $GPU_UUID_RE && -n "$name" ]]; then
            continue
        fi
        name="${name#NVIDIA }"
        name="${name#GeForce }"
        if [[ "$mib" =~ ^[0-9]+$ ]] && [ "$mib" -gt 0 ]; then
            tenths=$(((mib * 10 + 512) / 1024))
            size="$((tenths / 10))"
            if [ $((tenths % 10)) -ne 0 ]; then
                size="$size.$((tenths % 10))"
            fi
            name="$name · $size GB"
        fi
        printf '%s|%s|%s\n' "$index" "$uuid" "$name"
    done <<< "$out"
}

_gpu_index() { printf '%s' "${1%%|*}"; }
_gpu_uuid() {
    local rest="${1#*|}"
    printf '%s' "${rest%%|*}"
}
_gpu_label() { printf '%s' "${1##*|}"; }

_draw_gpu_picker() {
    local cursor="$1" note="$2" redraw="$3" i row mark pointer
    if [ "$redraw" = 1 ]; then
        printf '\033[%dA' "$((${#HOST_GPUS[@]} + 2))" >&3
    fi
    printf '\r\033[K  Which GPUs do you want to rent out?\n' >&3
    if [ -n "$note" ]; then
        printf '\r\033[K  %b%s%b\n' "$YELLOW" "$note" "$NC" >&3
    else
        printf '\r\033[K  \033[2m↑/↓ move · space select · enter confirm\033[0m\n' >&3
    fi
    for i in "${!HOST_GPUS[@]}"; do
        row="${HOST_GPUS[$i]}"
        mark="[ ]"
        if [ "${GPU_PICKED[$i]}" = 1 ]; then
            mark="${GREEN}[x]${NC}"
        fi
        pointer="  "
        if [ "$i" = "$cursor" ]; then
            pointer="${CYAN}›${NC} "
        fi
        printf '\r\033[K  %b%b GPU %s  %s\n' "$pointer" "$mark" "$(_gpu_index "$row")" "$(_gpu_label "$row")" >&3
    done
}

# Arrow keys (or j/k) move, space ticks, enter confirms.
_pick_gpus_with_keys() {
    local cursor=0 key rest note="" redraw=0 last=$((${#HOST_GPUS[@]} - 1)) i any
    exec 3<>/dev/tty
    trap 'printf "\033[?25h" >/dev/tty 2>/dev/null; exit 130' INT TERM
    printf '\033[?25l' >&3
    while :; do
        _draw_gpu_picker "$cursor" "$note" "$redraw"
        redraw=1
        note=""
        key=""
        if ! IFS= read -rsn1 key <&3; then
            break
        fi
        case "$key" in
            $'\033')
                rest=""
                IFS= read -rsn2 -t 0.1 rest <&3 || true
                case "$rest" in
                    "[A" | "OA") if [ "$cursor" -gt 0 ]; then cursor=$((cursor - 1)); fi ;;
                    "[B" | "OB") if [ "$cursor" -lt "$last" ]; then cursor=$((cursor + 1)); fi ;;
                esac
                ;;
            k) if [ "$cursor" -gt 0 ]; then cursor=$((cursor - 1)); fi ;;
            j) if [ "$cursor" -lt "$last" ]; then cursor=$((cursor + 1)); fi ;;
            " ") GPU_PICKED[cursor]=$((1 - GPU_PICKED[cursor])) ;;
            "" | $'\r' | $'\n')
                any=0
                for i in "${!GPU_PICKED[@]}"; do
                    if [ "${GPU_PICKED[$i]}" = 1 ]; then any=1; fi
                done
                if [ "$any" = 1 ]; then
                    break
                fi
                note="Pick at least one GPU to rent out (space selects it)."
                ;;
        esac
    done
    printf '\033[?25h' >&3
    trap - INT TERM
    exec 3>&-
}

# A terminal that cannot draw the picker (TERM=dumb) gets a typed answer.
_pick_gpus_by_number() {
    local answer row i token found matched tokens
    echo "  This machine has ${#HOST_GPUS[@]} GPUs:"
    for row in "${HOST_GPUS[@]}"; do
        echo "    GPU $(_gpu_index "$row")  $(_gpu_label "$row")"
    done
    while :; do
        ask answer "  Which GPUs do you want to rent out? Their numbers, separated by spaces [all]: "
        read -ra tokens <<< "${answer//,/ }"
        if [ "${#tokens[@]}" -eq 0 ]; then
            for i in "${!HOST_GPUS[@]}"; do GPU_PICKED[i]=1; done
            return 0
        fi
        for i in "${!HOST_GPUS[@]}"; do GPU_PICKED[i]=0; done
        matched=1
        for token in "${tokens[@]}"; do
            found=0
            for i in "${!HOST_GPUS[@]}"; do
                if [ "$(_gpu_index "${HOST_GPUS[$i]}")" = "$token" ]; then
                    GPU_PICKED[i]=1
                    found=1
                fi
            done
            if [ "$found" = 0 ]; then matched=0; fi
        done
        if [ "$matched" = 1 ]; then
            return 0
        fi
        warn "Use the GPU numbers listed above, for example: 0 1"
    done
}

_scan_gpus() { list_host_gpus > "$1"; }

choose_rented_gpus() {
    local listing i row rented="" kept=""
    RENTED_GPU_UUIDS=""
    listing="$(mktemp)"
    run_step "Scanning for GPUs" _scan_gpus "$listing"
    mapfile -t HOST_GPUS < "$listing"
    rm -f "$listing"
    if [ "${#HOST_GPUS[@]}" -lt 2 ]; then
        return 0
    fi
    GPU_PICKED=()
    for i in "${!HOST_GPUS[@]}"; do GPU_PICKED[i]=1; done
    ok "Found ${#HOST_GPUS[@]} GPUs"
    if [ "${TERM:-dumb}" = dumb ]; then
        _pick_gpus_by_number
    else
        _pick_gpus_with_keys
    fi
    for i in "${!HOST_GPUS[@]}"; do
        row="${HOST_GPUS[$i]}"
        if [ "${GPU_PICKED[$i]}" = 1 ]; then
            RENTED_GPU_UUIDS="${RENTED_GPU_UUIDS:+$RENTED_GPU_UUIDS,}$(_gpu_uuid "$row")"
            rented="${rented:+$rented, }GPU $(_gpu_index "$row") $(_gpu_label "$row")"
        else
            kept="${kept:+$kept, }GPU $(_gpu_index "$row") $(_gpu_label "$row")"
        fi
    done
    ok "Renting out: $rented"
    if [ -n "$kept" ]; then
        info "Kept for your own work: $kept"
    fi
}

# ── Platform guard (B10) ─────────────────────────────────────────────

check_platform() {
    local os arch
    _stage install_platform
    os="$(uname -s 2>/dev/null || echo unknown)"
    arch="$(uname -m 2>/dev/null || echo unknown)"
    case "$os" in
        Linux) ;;
        Darwin) fail_as install_platform "This machine is macOS (Darwin), so it cannot host an Xcelsior worker yet. Use a Linux host. WSL2 counts only when systemd is actually running (the systemctl command is available)." ;;
        *) fail_as install_platform "This machine is ${os}, not Linux, so it cannot host an Xcelsior worker yet. Use a Linux host. WSL2 counts only when systemd is actually running (the systemctl command is available)." ;;
    esac
    case "$arch" in
        x86_64|amd64|aarch64|arm64) ;;
        *) fail_as install_platform "This CPU architecture is ${arch}, which this worker does not support. Use an amd64 (x86_64) or arm64 (aarch64) Linux machine." ;;
    esac
    if ! command -v systemctl >/dev/null 2>&1; then
        fail_as install_platform "systemd is not available on this machine (systemctl was not found), so the worker service cannot be installed. Install systemd, or use a Linux distribution that ships it. On WSL2, set systemd=true in /etc/wsl.conf and restart WSL."
    fi
}

# ── Pre-flight checks ────────────────────────────────────────────────

check_deps() {
    _stage install_dependencies
    command -v python3 >/dev/null 2>&1 || fail_as install_dependencies "python3 is not installed, so the worker cannot run. Install Python 3 from your distribution packages (for example: sudo apt-get install -y python3 python3-venv) and run the installer again."
    command -v docker >/dev/null 2>&1 || fail_as install_docker "docker is not installed, so rented GPUs cannot start containers. Install Docker Engine, start it, and add your user to the docker group: https://docs.docker.com/engine/install/"
    command -v curl >/dev/null 2>&1 || fail_as install_dependencies "curl is not installed, so the installer cannot download the worker. Install curl (for example: sudo apt-get install -y curl) and run the installer again."
    command -v openssl >/dev/null 2>&1 || fail_as install_dependencies "openssl is not installed, so the installer cannot verify the worker signature. Install openssl (for example: sudo apt-get install -y openssl) and run the installer again."
    ok "Dependencies: python3, docker, curl, openssl"
}

check_nvidia() {
    _stage install_nvidia_driver
    command -v nvidia-smi >/dev/null 2>&1 \
        || fail_as install_nvidia_driver "nvidia-smi is not installed, so no NVIDIA driver was found. Install a supported NVIDIA driver (550 or newer), then run nvidia-smi once to confirm a GPU is listed: https://www.nvidia.com/Download/index.aspx"

    local gpu
    if ! gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits 2>/dev/null) \
        || [ -z "$gpu" ]; then
        fail_as install_nvidia_driver "nvidia-smi is installed but it did not list a usable NVIDIA GPU, so this machine cannot host yet. Seat a supported NVIDIA GPU, confirm the driver loaded (nvidia-smi prints a GPU name), and run the installer again."
    fi
    local line names=() count
    while IFS= read -r line; do
        line="$(_trim "$line")"
        if [ -n "$line" ]; then
            line="${line#NVIDIA }"
            names+=("${line#GeForce }")
        fi
    done <<< "$gpu"
    count="${#names[@]}"
    if [ "$count" -gt 1 ]; then
        ok "$count GPUs detected: $(printf '%s, ' "${names[@]}" | sed 's/, $//')"
    else
        ok "GPU detected: ${names[0]}"
    fi
}

check_docker() {
    _stage install_docker
    if docker info >/dev/null 2>&1; then
        ok "Docker is running"
    else
        fail_as install_docker 'Docker is installed but it is not running, or this user is not allowed to talk to the Docker daemon. Start Docker, then add your user to the docker group with sudo usermod -aG docker "$USER" and open a new login session.'
    fi

    local runtimes
    if ! runtimes=$(docker info --format '{{json .Runtimes}}' 2>/dev/null) \
        || ! printf '%s' "$runtimes" | grep -qi nvidia; then
        fail_as install_nvidia_runtime "Docker is running but the NVIDIA container runtime is not installed, so GPU containers cannot start. Install the NVIDIA Container Toolkit and restart Docker: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
    fi
    ok "NVIDIA Container Toolkit/runtime detected"
}

# ── Network detection (B8) ─────────────────────────────────────────────

_is_private_ip() {
    local ip="$1"
    [[ "$ip" =~ ^10\. ]] && return 0
    [[ "$ip" =~ ^192\.168\. ]] && return 0
    [[ "$ip" =~ ^172\.(1[6-9]|2[0-9]|3[0-1])\. ]] && return 0
    [[ "$ip" =~ ^100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\. ]] && return 0
    return 1
}

detect_network() {
    _stage install_network
    HOST_IP=""
    if command -v tailscale >/dev/null 2>&1; then
        if command -v tailscaled >/dev/null 2>&1 && systemctl is-active --quiet tailscaled 2>/dev/null; then
            if tailscale status --json 2>/dev/null | grep -q '"BackendState":"Running"'; then
                HOST_IP=$(tailscale ip -4 2>/dev/null || true)
                if [ -n "$HOST_IP" ]; then
                    ok "Headscale mesh network: $HOST_IP (authenticated)"
                    return
                fi
            else
                warn "tailscaled is running but not authenticated — falling back to public IP"
            fi
        else
            warn "tailscale CLI present but tailscaled not active — falling back to public IP"
        fi
    fi

    for provider in "https://api.ipify.org" "https://ifconfig.me/ip" "https://icanhazip.com"; do
        HOST_IP=$(curl -fsSL --max-time 5 "$provider" 2>/dev/null | tr -d '[:space:]' || true)
        if [ -n "$HOST_IP" ]; then
            # Enrollment (step 4) replaces it with this machine's private network address.
            if _is_private_ip "$HOST_IP"; then
                info "Network address for now: $HOST_IP (a private range, replaced once this machine joins the Xcelsior private network)"
            else
                info "Network address for now: $HOST_IP (replaced once this machine joins the Xcelsior private network)"
            fi
            return
        fi
    done
    fail_as install_network "No host IP could be detected, so renters would not know where to reach this machine. Check that this host can reach the public internet (curl https://api.ipify.org), or bring up Tailscale and run the installer again. Tailscale is optional; a public IP is enough."
}

# ── Agent signature verification (B6) ──────────────────────────────────

verify_agent_signature() {
    local file="$1"
    local sig_b64="$2"
    local pub tmp_sig tmp_pub
    pub="$(mktemp)"
    tmp_sig="$(mktemp)"
    tmp_pub="$(mktemp)"
    printf '%s\n' "$AGENT_SIGNING_PUB_EMBEDDED" > "$pub"
    echo "$sig_b64" | tr -d '[:space:]' | base64 -d > "$tmp_sig" 2>/dev/null \
        || fail_as install_signature "Invalid agent signature encoding"
    # Ed25519 requires raw input. OpenSSL before 3.5 does not infer this from
    # the key type (including Ubuntu 24.04's OpenSSL 3.0).
    if ! openssl pkeyutl -verify -rawin -pubin -inkey "$pub" -sigfile "$tmp_sig" -in "$file" >/dev/null 2>&1; then
        rm -f "$pub" "$tmp_sig" "$tmp_pub"
        fail_as install_signature "Agent signature verification failed — refusing install (supply-chain protection)"
    fi
    rm -f "$pub" "$tmp_sig" "$tmp_pub"
    ok "Agent ed25519 signature verified"
}

# Files whose bytes are ed25519-signed by the release pipeline (must match
# scripts/sign-static-agent.py::SIGNABLE and routes/static.py::_SIGNABLE).
# These are imported/executed with full worker-agent privileges, so every
# one of them — not just worker_agent.py itself — must be signature-checked.
SIGNABLE_FILES="worker_agent.py security.py nvml_telemetry.py worker_image_cache.py worker_nfs.py worker_nvme_cache.py worker_luks_volumes.py env_config.py criu_hosts.py egress_isolation.py worker_privileged.py hardware_isolation.py mining_response.py xcelsior_bench.py gpu_broker.py gpu_lease_client.py worker-requirements.txt"

# The signed release manifest: the agent version and the sha256 of every file
# above, signed as one document. A running agent upgrades only from it.
RELEASE_MANIFEST="agent-release.json"

_is_signable() {
    local name="$1" f
    [ "$name" = "$RELEASE_MANIFEST" ] && return 0
    for f in $SIGNABLE_FILES; do
        [ "$f" = "$name" ] && return 0
    done
    return 1
}

# Every downloaded file must be the one the signed manifest names, so the
# files installed are one release and not a mix of separately signed ones.
verify_release_files() {
    local stage="$1" version
    version="$(python3 - "$stage" "$RELEASE_MANIFEST" <<'PY'
import hashlib, json, os, sys

stage, manifest = sys.argv[1], sys.argv[2]
with open(os.path.join(stage, manifest), encoding="utf-8") as fh:
    release = json.load(fh)
for name, sha in release["files"].items():
    if os.path.basename(name) != name:
        sys.exit(f"{name}: not a file name")
    path = os.path.join(stage, name)
    if not os.path.isfile(path):
        path = os.path.join(stage, "lib", name)
    try:
        with open(path, "rb") as fh:
            actual = hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        sys.exit(f"{name}: in the release, not downloaded")
    if actual != sha:
        sys.exit(f"{name}: not the released file")
print(release["version"])
PY
)" || fail_as install_signature "The worker files downloaded are not one signed release — refusing install (supply-chain protection)"
    ok "Release $version: every file is the one its signed manifest names"
}

download_static_file() {
    local name="$1"
    local dest="$2"
    local headers expected_sha actual_sha sig_b64
    headers="$(mktemp)"
    curl -fsSL -D "$headers" "$XCELSIOR_API/static/$name" -o "$dest" \
        || fail_as install_network "Failed to download $name"
    expected_sha=$(awk 'tolower($1)=="x-xcelsior-agent-sha256:"{gsub(/\r/,"",$2); print tolower($2)}' "$headers" | tail -n1)
    sig_b64=$(awk 'tolower($1)=="x-xcelsior-agent-signature:"{sub(/^[^:]*:[[:space:]]*/,""); gsub(/\r/,""); print}' "$headers" | tail -n1)
    if [ -z "$expected_sha" ]; then
        rm -f "$headers" "$dest"
        fail_as install_signature "Server did not advertise X-Xcelsior-Agent-SHA256 for $name — refusing install"
    fi
    actual_sha=$(sha256sum "$dest" | awk '{print $1}')
    if [ "$actual_sha" != "$expected_sha" ]; then
        rm -f "$headers" "$dest"
        fail_as install_signature "$name hash mismatch (expected $expected_sha, got $actual_sha)"
    fi
    if _is_signable "$name"; then
        if [ -z "$sig_b64" ]; then
            rm -f "$headers" "$dest"
            fail_as install_signature "Server did not advertise X-Xcelsior-Agent-Signature for $name — refusing install"
        fi
        verify_agent_signature "$dest" "$sig_b64"
    fi
    rm -f "$headers"
    ok "Downloaded $name (sha256=$actual_sha)"
}

_make_agent_venv() {
    (cd / && sudo -H -u "$SERVICE_USER" python3 -m venv "$VENV_DIR")
    (cd / && sudo -H -u "$SERVICE_USER" "$VENV_PYTHON" -m pip install --disable-pip-version-check --upgrade pip wheel)
    (cd / && sudo -H -u "$SERVICE_USER" "$VENV_PYTHON" -m pip install --disable-pip-version-check -r "$INSTALL_DIR/worker-requirements.txt")
}

setup_agent_venv() {
    _stage install_dependencies
    run_step --sudo "Installing the worker's Python packages" _make_agent_venv
    ok "Python packages installed ($VENV_DIR)"
}

ensure_service_user() {
    if ! id -u "$SERVICE_USER" >/dev/null 2>&1; then
        info "Creating system user '$SERVICE_USER' (the worker runs as it, not as root or as you)..."
        sudo useradd --system --user-group --home-dir /var/lib/xcelsior --no-create-home \
            --shell /usr/sbin/nologin "$SERVICE_USER"
    fi
    if getent group docker >/dev/null 2>&1; then
        sudo usermod -aG docker "$SERVICE_USER"
    fi
    sudo install -d -o "$SERVICE_USER" -g "$SERVICE_USER" -m 0755 "$INSTALL_DIR" "$LIB_DIR"
    sudo install -d -o "$SERVICE_USER" -g "$SERVICE_USER" -m 0750 /var/lib/xcelsior
    # A worker that used to run as root left its state root-owned. The service
    # user must own it: an unreadable attempt journal means journaled work
    # cannot be fenced and no new records are saved, and a root-owned log
    # spool means an adopted container's log stream cannot resume.
    local state
    for state in v2_attempts.json mining_response.json docker-config tools logs; do
        if sudo test -e "/var/lib/xcelsior/$state"; then
            sudo chown -R "$SERVICE_USER:$SERVICE_USER" "/var/lib/xcelsior/$state"
        fi
    done
    # tailscale up/status without root (only when tailscale is installed)
    if command -v tailscale >/dev/null 2>&1; then
        local ts_socket
        ts_socket="$(_env_value XCELSIOR_TAILSCALE_SOCKET)"
        sudo tailscale ${ts_socket:+--socket="$ts_socket"} set --operator="$SERVICE_USER" >/dev/null 2>&1 || true
    fi
}

_env_value() {
    # Empty until install_agent writes the file. Reading a missing file is not
    # an error to swallow: under `set -euo pipefail` sed's failure ends the
    # whole installer, with no message, wherever the value is assigned.
    [ -r "$ENV_FILE" ] || return 0
    sed -n "s/^$1=//p" "$ENV_FILE" | tail -n1
}

install_privd() {
    local helper="$1" roots extra
    sudo install -d -m 0755 "$PRIVD_DIR" /etc/xcelsior
    # Root runs this copy, never the worker-owned one in $LIB_DIR.
    sudo install -o root -g root -m 0644 "$helper" "$PRIVD_DIR/worker_privileged.py"
    if ! sudo test -f "$PRIVD_CONF"; then
        roots="/exports"
        for extra in "$(_env_value XCELSIOR_NFS_PATH)" "$(_env_value XCELSIOR_NFS_EXPORT_BASE)"; do
            case "$extra" in ""|/exports|/exports/*) ;; *) roots="$roots,$extra" ;; esac
        done
        sudo tee "$PRIVD_CONF" >/dev/null <<EOF
# Root-owned settings for xcelsior-privd ($PRIVD_DIR/worker_privileged.py).
# The worker cannot change these. Edit, then nothing to restart: each request reads them.
# NFS servers allowed besides mesh addresses (100.64.0.0/10), comma-separated.
NFS_SERVERS=$(_env_value XCELSIOR_NFS_SERVER)
NFS_EXPORT_ROOTS=$roots
NFS_MOUNT_OPTS=$(_env_value XCELSIOR_NFS_MOUNT_OPTS)
VOLUME_DIR=${XCELSIOR_VOLUME_DIR:-$(_env_value XCELSIOR_VOLUME_DIR)}
VOLUME_KEY_DIR=${XCELSIOR_VOLUME_KEY_DIR:-$(_env_value XCELSIOR_VOLUME_KEY_DIR)}
EOF
        # Empty values fall back to the helper's defaults.
        sudo sed -i -E '/^(NFS_MOUNT_OPTS|VOLUME_DIR|VOLUME_KEY_DIR)=$/d' "$PRIVD_CONF"
    fi

    local unit_tmp
    unit_tmp="$(mktemp)"
    cat > "$unit_tmp" <<EOF
[Unit]
Description=Xcelsior worker privileged helper socket
# Serves the worker while the host shuts down too: with default dependencies a
# stop job is queued for this socket at shutdown and systemd closes every new
# connection, so Automatic Resume could not save a job on the way down.
DefaultDependencies=no
After=sysinit.target
Before=sockets.target

[Socket]
ListenStream=/run/xcelsior-privd.sock
SocketUser=root
SocketGroup=$SERVICE_USER
SocketMode=0660
Accept=yes
MaxConnections=16

[Install]
WantedBy=sockets.target
EOF
    sudo install -m 0644 "$unit_tmp" /etc/systemd/system/xcelsior-privd.socket
    cat > "$unit_tmp" <<EOF
[Unit]
Description=Xcelsior worker privileged helper (one request)
# Startable during shutdown (see xcelsior-privd.socket): a default-dependency
# instance conflicts with shutdown.target and its start is refused.
DefaultDependencies=no
After=sysinit.target

[Service]
Type=simple
# No mount sandboxing on purpose: mounts must land in the host namespace, where
# docker sees them. Every request is validated by the helper itself.
ExecStart=/usr/bin/python3 $PRIVD_DIR/worker_privileged.py
StandardInput=socket
StandardOutput=socket
StandardError=journal
TimeoutSec=600
EOF
    sudo install -m 0644 "$unit_tmp" /etc/systemd/system/xcelsior-privd@.service
    rm -f "$unit_tmp"
    sudo systemctl daemon-reload
    quietly sudo systemctl enable --now xcelsior-privd.socket
    ok "Root helper for mounts and encrypted volumes is ready (xcelsior-privd, settings in $PRIVD_CONF)"
}

_set_env() {
    # Replace KEY=... in worker.env, or append it.
    local key="$1" value="$2"
    if grep -q "^$key=" "$ENV_FILE" 2>/dev/null; then
        sed -i "s#^$key=.*#$key=$value#" "$ENV_FILE"
    else
        printf '%s=%s\n' "$key" "$value" >> "$ENV_FILE"
    fi
}

_api_bearer() {
    # The worker's own credential: an API key, or an OAuth client exchanged for a token.
    local token client_id client_secret
    token="$(_env_value XCELSIOR_API_TOKEN)"
    if [ -n "$token" ]; then
        printf '%s' "$token"
        return 0
    fi
    client_id="$(_env_value XCELSIOR_OAUTH_CLIENT_ID)"
    client_secret="$(_env_value XCELSIOR_OAUTH_CLIENT_SECRET)"
    [ -n "$client_id" ] && [ -n "$client_secret" ] || return 1
    curl -fsS -X POST "$XCELSIOR_API/oauth/token" \
        --data-urlencode grant_type=client_credentials \
        --data-urlencode "client_id=$client_id" --data-urlencode "client_secret=$client_secret" \
        | python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])'
}

_install_tailscale() { curl -fsSL https://tailscale.com/install.sh | sh; }

join_mesh() {
    local login_server="$1" auth_key="$2" host_id="$3"
    if ! command -v tailscaled >/dev/null 2>&1; then
        run_step --sudo "Installing Tailscale (used only for the Xcelsior private network)" _install_tailscale
        ok "Tailscale installed"
    fi
    if ! systemctl is-active --quiet tailscaled-xcelsior 2>/dev/null; then
        local unit_tmp
        unit_tmp="$(mktemp)"
        cat > "$unit_tmp" <<EOF
[Unit]
Description=Tailscale node for the Xcelsior private network (separate from any personal tailnet)
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=$(command -v tailscaled) --state=/var/lib/tailscale-xcelsior/tailscaled.state --socket=$MESH_SOCKET --port=41642 --tun=xcelsior0
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
        sudo install -m 0644 "$unit_tmp" /etc/systemd/system/tailscaled-xcelsior.service
        rm -f "$unit_tmp"
        sudo systemctl daemon-reload
        quietly sudo systemctl enable --now tailscaled-xcelsior
        sleep 2
    fi
    sudo tailscale --socket="$MESH_SOCKET" up --login-server="$login_server" \
        --authkey="$auth_key" --hostname="$host_id" --accept-dns=false >/dev/null
    sudo tailscale --socket="$MESH_SOCKET" set --operator="$SERVICE_USER" >/dev/null 2>&1 || true
    _set_env XCELSIOR_TAILSCALE_SOCKET "$MESH_SOCKET"
    ok "Joined the Xcelsior private network as $(sudo tailscale --socket="$MESH_SOCKET" ip -4 | head -n1)"
}

_download_spire() {
    curl -fsSL -o "$1" \
        "https://github.com/spiffe/spire/releases/download/v$SPIRE_VERSION/spire-$SPIRE_VERSION-linux-$2-musl.tar.gz"
}

install_spire_agent() {
    local address="$1" port="$2" trust_domain="$3" token="$4" bundle="$5"
    local arch sha tarball
    case "$(uname -m)" in
        x86_64) arch=amd64; sha="$SPIRE_SHA256_AMD64" ;;
        aarch64|arm64) arch=arm64; sha="$SPIRE_SHA256_ARM64" ;;
        *) fail_as install_platform "No SPIRE agent build for $(uname -m)" ;;
    esac
    if [ ! -x /opt/spire/bin/spire-agent ] || ! /opt/spire/bin/spire-agent --version 2>&1 | grep -q "$SPIRE_VERSION"; then
        tarball="$(mktemp)"
        run_step "Downloading the host identity agent (spire-agent $SPIRE_VERSION)" _download_spire "$tarball" "$arch"
        echo "$sha  $tarball" | sha256sum -c --quiet - || { rm -f "$tarball"; fail_as install_signature "spire-agent checksum mismatch"; }
        sudo install -d -m 0755 /opt/spire/bin
        tar -xzf "$tarball" -O "spire-$SPIRE_VERSION/bin/spire-agent" | sudo tee /opt/spire/bin/spire-agent >/dev/null
        sudo chmod 0755 /opt/spire/bin/spire-agent
        rm -f "$tarball"
    fi
    sudo install -d -m 0755 /etc/spire/agent
    sudo install -d -m 0700 /var/lib/spire/agent
    sudo install -m 0644 "$bundle" /etc/spire/agent/bootstrap.crt
    sudo tee /etc/spire/agent/agent.conf >/dev/null <<EOF
agent {
  data_dir          = "/var/lib/spire/agent"
  log_level         = "WARN"
  server_address    = "$address"
  server_port       = "$port"
  socket_path       = "$SPIRE_SOCKET"
  trust_domain      = "$trust_domain"
  trust_bundle_path = "/etc/spire/agent/bootstrap.crt"
  # Single use: after the first attestation the agent renews its own identity.
  join_token        = "$token"
}
plugins {
  NodeAttestor "join_token" { plugin_data {} }
  # On disk, so a restart renews instead of re-attesting with the used token.
  KeyManager "disk" { plugin_data { directory = "/var/lib/spire/agent" } }
  WorkloadAttestor "unix" { plugin_data {} }
}
EOF
    sudo chmod 0600 /etc/spire/agent/agent.conf
    local unit_tmp
    unit_tmp="$(mktemp)"
    cat > "$unit_tmp" <<EOF
[Unit]
Description=SPIRE agent (Xcelsior host identity)
After=network-online.target tailscaled-xcelsior.service
Wants=network-online.target

[Service]
ExecStart=/opt/spire/bin/spire-agent run -config /etc/spire/agent/agent.conf
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
    sudo install -m 0644 "$unit_tmp" /etc/systemd/system/spire-agent.service
    # Refreshes the worker's certificate well inside its 1 h lifetime.
    cat > "$unit_tmp" <<EOF
[Unit]
Description=Fetch the Xcelsior worker's X.509-SVID from the SPIRE agent
After=spire-agent.service
Requires=spire-agent.service

[Service]
Type=oneshot
User=$SERVICE_USER
Group=$SERVICE_USER
RuntimeDirectory=xcelsior-svid
RuntimeDirectoryPreserve=yes
ExecStart=/bin/sh -c 'mkdir -p $SVID_DIR/.next; for i in 1 2 3 4 5 6 7 8 9 10 11 12; do /opt/spire/bin/spire-agent api fetch x509 -socketPath $SPIRE_SOCKET -write $SVID_DIR/.next >/dev/null 2>&1 && mv -f $SVID_DIR/.next/svid.0.key $SVID_DIR/svid.0.key && mv -f $SVID_DIR/.next/svid.0.pem $SVID_DIR/svid.0.pem && exit 0; sleep 5; done; exit 1'
EOF
    sudo install -m 0644 "$unit_tmp" /etc/systemd/system/xcelsior-svid.service
    cat > "$unit_tmp" <<EOF
[Unit]
Description=Refresh the Xcelsior worker's X.509-SVID

[Timer]
OnBootSec=1min
OnUnitActiveSec=20min

[Install]
WantedBy=timers.target
EOF
    sudo install -m 0644 "$unit_tmp" /etc/systemd/system/xcelsior-svid.timer
    rm -f "$unit_tmp"
    sudo systemctl daemon-reload
    quietly sudo systemctl enable --now spire-agent
    quietly sudo systemctl enable --now xcelsior-svid.timer
    sudo systemctl start xcelsior-svid.service || fail_as install_enroll "No identity from the SPIRE agent (journalctl -u spire-agent -u xcelsior-svid)"
    ok "Host identity issued: $(openssl x509 -in "$SVID_DIR/svid.0.pem" -noout -subject 2>/dev/null)"
}

enroll_host() {
    local host_id scheduler bearer reply code
    host_id="$(_env_value XCELSIOR_HOST_ID)"
    scheduler="$(_env_value XCELSIOR_SCHEDULER_URL)"
    if [ -n "$(_env_value XCELSIOR_AGENT_CLIENT_CERT)" ] && [ "$scheduler" != "$XCELSIOR_API" ]; then
        # A hand-issued certificate, or a SPIRE identity that still renews: nothing to do.
        if [ "$(_env_value XCELSIOR_AGENT_CLIENT_CERT)" != "$SVID_DIR/svid.0.pem" ] \
            || sudo systemctl start xcelsior-svid.service >/dev/null 2>&1; then
            ok "Host already has a gateway identity ($scheduler)"
            return 0
        fi
        # Offline past the agent's 30-day identity: the join token is spent, so enroll again.
        warn "This host's identity can no longer be renewed (offline over 30 days?); enrolling again"
        sudo systemctl stop spire-agent >/dev/null 2>&1 || true
        sudo rm -rf /var/lib/spire/agent
    fi
    [ -n "$host_id" ] || fail_as install_credentials "XCELSIOR_HOST_ID is missing from $ENV_FILE"
    info "Connecting $host_id to Xcelsior (private network + host identity)..."
    bearer="$(_api_bearer)" || fail_as install_credentials "No API key or OAuth client in $ENV_FILE"
    reply="$(mktemp)"
    chmod 600 "$reply"
    code=$(curl -sS -o "$reply" -w '%{http_code}' -X POST -H "Authorization: Bearer $bearer" \
        "$XCELSIOR_API/api/hosts/$host_id/enrollment" || true)
    case "$code" in
        200) ;;
        404) rm -f "$reply"; fail_as install_enroll "Host $host_id is not registered to this account (Dashboard -> Hosts)" ;;
        429) rm -f "$reply"; fail_as install_enroll "Too many enrollment attempts for $host_id; try again in an hour" ;;
        503) rm -f "$reply"; fail_as install_enroll "Xcelsior cannot connect new hosts automatically right now; contact support" ;;
        *) rm -f "$reply"; fail_as install_enroll "Enrollment failed (HTTP ${code:-none}); retry with: bash install.sh --update" ;;
    esac
    local fields
    fields="$(mktemp -d)"
    python3 - "$reply" "$fields" <<'PY'
import json, os, sys
r = json.load(open(sys.argv[1]))
out = sys.argv[2]
values = {
    "login_server": r["mesh"]["login_server"], "auth_key": r["mesh"]["auth_key"],
    "address": r["spire"]["server_address"], "port": str(r["spire"]["server_port"]),
    "trust_domain": r["spire"]["trust_domain"], "token": r["spire"]["join_token"],
    "bundle.pem": r["spire"]["trust_bundle_pem"], "scheduler_url": r["scheduler_url"],
}
for name, value in values.items():
    fd = os.open(os.path.join(out, name), os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(value)
PY
    rm -f "$reply"
    join_mesh "$(cat "$fields/login_server")" "$(cat "$fields/auth_key")" "$host_id"
    install_spire_agent "$(cat "$fields/address")" "$(cat "$fields/port")" \
        "$(cat "$fields/trust_domain")" "$(cat "$fields/token")" "$fields/bundle.pem"
    _set_env XCELSIOR_SCHEDULER_URL "$(cat "$fields/scheduler_url")"
    _set_env XCELSIOR_AGENT_V2_PATHS 1
    _set_env XCELSIOR_AGENT_CLIENT_CERT "$SVID_DIR/svid.0.pem"
    _set_env XCELSIOR_AGENT_CLIENT_KEY "$SVID_DIR/svid.0.key"
    local mesh_ip
    mesh_ip="$(sudo tailscale --socket="$MESH_SOCKET" ip -4 2>/dev/null | head -n1 || true)"
    [ -n "$mesh_ip" ] && _set_env XCELSIOR_HOST_IP "$mesh_ip"
    rm -rf "$fields"
    ok "Enrolled: worker traffic goes to $(_env_value XCELSIOR_SCHEDULER_URL) with this host's own identity"
}

migrate_agent_tls() {
    # The worker can no longer read your home directory: move mTLS client files
    # it was pointed at into /etc/xcelsior/agent-tls (readable by root and the service group).
    local var path dest
    for var in XCELSIOR_AGENT_CLIENT_CERT XCELSIOR_AGENT_CLIENT_KEY; do
        path="$(_env_value "$var")"
        case "$path" in ""|"$AGENT_TLS_DIR"/*) continue ;; esac
        if [ ! -f "$path" ]; then
            warn "$var points at $path, which does not exist"
            continue
        fi
        dest="$AGENT_TLS_DIR/$(basename "$path")"
        sudo install -d -o root -g "$SERVICE_USER" -m 0750 "$AGENT_TLS_DIR"
        sudo install -o root -g "$SERVICE_USER" -m 0640 "$path" "$dest"
        sed -i "s#^$var=.*#$var=$dest#" "$ENV_FILE"
        ok "$var: copied to $dest"
    done
}

# ── Agent install (B1) ───────────────────────────────────────────────

download_worker_files() {
    local stage="$1"
    mkdir -p "$stage/lib"
    download_static_file "worker_agent.py" "$stage/worker_agent.py"
    download_static_file "security.py" "$stage/lib/security.py"
    download_static_file "nvml_telemetry.py" "$stage/lib/nvml_telemetry.py"
    download_static_file "worker_image_cache.py" "$stage/lib/worker_image_cache.py"
    download_static_file "worker_nfs.py" "$stage/lib/worker_nfs.py"
    download_static_file "worker_nvme_cache.py" "$stage/lib/worker_nvme_cache.py"
    download_static_file "worker_luks_volumes.py" "$stage/lib/worker_luks_volumes.py"
    download_static_file "env_config.py" "$stage/lib/env_config.py"
    download_static_file "criu_hosts.py" "$stage/lib/criu_hosts.py"
    download_static_file "egress_isolation.py" "$stage/lib/egress_isolation.py"
    download_static_file "worker_privileged.py" "$stage/lib/worker_privileged.py"
    download_static_file "hardware_isolation.py" "$stage/lib/hardware_isolation.py"
    download_static_file "mining_response.py" "$stage/lib/mining_response.py"
    download_static_file "xcelsior_bench.py" "$stage/lib/xcelsior_bench.py"
    download_static_file "gpu_broker.py" "$stage/lib/gpu_broker.py"
    download_static_file "gpu_lease_client.py" "$stage/lib/gpu_lease_client.py"
    download_static_file "worker-requirements.txt" "$stage/worker-requirements.txt"
    download_static_file "agent-release.json" "$stage/agent-release.json"
    verify_release_files "$stage"
}

# A first install asks for this host's ID and key, and which GPUs to rent out.
configure_worker() {
    local HOST_ID="" API_TOKEN="" OAUTH_CLIENT_ID="" OAUTH_CLIENT_SECRET=""
    have_terminal || fail_as install_credentials "No terminal is attached, so the installer cannot ask for this host's ID and API key. Run it in a terminal (curl -fsSL $XCELSIOR_API/install.sh | bash -s -- --agent-only works there), or write $ENV_FILE before running it."
    mkdir -p "$CONFIG_DIR"
    echo "  Your Host ID is on Dashboard → Hosts. API keys are in Settings → API & SSH ($XCELSIOR_API/dashboard/settings)."
    ask HOST_ID "  Host ID [$(hostname)]: "
    HOST_ID="$(_trim "$HOST_ID")"
    HOST_ID="${HOST_ID:-$(hostname)}"
    ask API_TOKEN "  API key (or press Enter to use an OAuth client instead): " secret
    API_TOKEN="$(_trim "$API_TOKEN")"
    if [ -z "$API_TOKEN" ]; then
        ask OAUTH_CLIENT_ID "  OAuth client ID: "
        ask OAUTH_CLIENT_SECRET "  OAuth client secret: " secret
        OAUTH_CLIENT_ID="$(_trim "$OAUTH_CLIENT_ID")"
        OAUTH_CLIENT_SECRET="$(_trim "$OAUTH_CLIENT_SECRET")"
        if [ -z "$OAUTH_CLIENT_ID" ] || [ -z "$OAUTH_CLIENT_SECRET" ]; then
            fail_as install_credentials "An API key, or an OAuth client ID and secret, is needed to connect this machine. Create one in Dashboard -> Settings -> API & SSH at $XCELSIOR_API/dashboard/settings"
        fi
    fi

    choose_rented_gpus
    detect_network

    # Private from its first byte: the key is written before any chmod could run.
    (umask 077 && : > "$ENV_FILE")
    cat > "$ENV_FILE" <<EOF
XCELSIOR_HOST_ID=$HOST_ID
XCELSIOR_SCHEDULER_URL=$XCELSIOR_API
XCELSIOR_HOST_IP=$HOST_IP
XCELSIOR_MANAGED_HARDWARE_ONLY=${XCELSIOR_MANAGED_HARDWARE_ONLY:-false}
XCELSIOR_DEDICATED_HOST_ENABLED=${XCELSIOR_DEDICATED_HOST_ENABLED:-false}
EOF
    if [ -n "$API_TOKEN" ]; then
        printf 'XCELSIOR_API_TOKEN=%s\n' "$API_TOKEN" >> "$ENV_FILE"
    fi
    if [ -n "$OAUTH_CLIENT_ID" ]; then
        printf 'XCELSIOR_OAUTH_CLIENT_ID=%s\n' "$OAUTH_CLIENT_ID" >> "$ENV_FILE"
        printf 'XCELSIOR_OAUTH_CLIENT_SECRET=%s\n' "$OAUTH_CLIENT_SECRET" >> "$ENV_FILE"
    fi
    if [ -n "$RENTED_GPU_UUIDS" ]; then
        printf 'XCELSIOR_GPU_UUIDS=%s\n' "$RENTED_GPU_UUIDS" >> "$ENV_FILE"
    fi
    chmod 600 "$ENV_FILE"
    ok "Settings saved to $ENV_FILE"
}

install_agent() {
    mkdir -p "$CONFIG_DIR"

    # The questions come first, so the rest runs without the host watching it.
    step "Connecting your account"
    _stage install_credentials
    if [ ! -f "$ENV_FILE" ]; then
        configure_worker
    else
        ok "Using the settings in $ENV_FILE"
        # shellcheck disable=SC1090
        source "$ENV_FILE"
    fi

    # Where the agent fetches a release when it upgrades itself: this origin.
    # A host enrolled on the private gateway has no other record of it.
    [ -n "$(_env_value XCELSIOR_RELEASE_URL)" ] || _set_env XCELSIOR_RELEASE_URL "$XCELSIOR_API"

    step "Downloading the worker"
    _stage install_network
    ensure_service_user
    local stage
    stage="$(mktemp -d)"
    run_step "Downloading the worker files" download_worker_files "$stage"
    ok "Worker files downloaded ($(wc -w <<< "$SIGNABLE_FILES") files, every checksum and signature verified)"
    sudo install -o "$SERVICE_USER" -g "$SERVICE_USER" -m 0755 "$stage/worker_agent.py" "$AGENT_PATH"
    sudo install -o "$SERVICE_USER" -g "$SERVICE_USER" -m 0644 "$stage"/lib/*.py "$LIB_DIR/"
    sudo install -o "$SERVICE_USER" -g "$SERVICE_USER" -m 0644 "$stage/worker-requirements.txt" "$INSTALL_DIR/"

    setup_agent_venv

    # B7 — host-tool staging disabled by default (dynamic binaries break in containers).
    if [ "${XCELSIOR_STAGE_HOST_TOOLS:-0}" = "1" ]; then
        warn "XCELSIOR_STAGE_HOST_TOOLS=1 — staging host binaries (may be incompatible inside containers)"
        TOOLS_DIR="${XCELSIOR_TOOLS_DIR:-/var/lib/xcelsior/tools}"
        if sudo mkdir -p "$TOOLS_DIR" 2>/dev/null; then
            _staged=0
            for bin in rsync git curl jq htop less ca-certificates; do
                src="$(command -v "$bin" 2>/dev/null || true)"
                if [ -n "$src" ] && [ -f "$src" ]; then
                    if sudo cp -L "$src" "$TOOLS_DIR/" 2>/dev/null; then
                        _staged=$((_staged + 1))
                    fi
                fi
            done
            [ "$_staged" -gt 0 ] && ok "Staged $_staged host tools at $TOOLS_DIR"
        fi
    fi

    step "Joining the private network"
    _stage install_enroll
    migrate_agent_tls
    install_privd "$stage/lib/worker_privileged.py"
    rm -rf "$stage"
    enroll_host
    if [ -f "$CONFIG_DIR/worker_agent.py" ]; then
        info "The agent now runs from $INSTALL_DIR; the old copy in $CONFIG_DIR (worker_agent.py, lib/, venv/) is unused and can be deleted."
    fi
}

# ── Network protection for rented containers ─────────────────────────
# Rented containers reach the internet only through an allowlisting proxy on
# this machine (egress_isolation.py). Root runs the provisioner from a
# root-owned copy; the worker only reads the status file it writes, and gets
# no rentals while that status is missing or stale.

prepare_egress_proxy_access() {
    # Existing hosts may keep credentials under a private /etc/xcelsior.
    # Give only the proxy user traversal, without making that directory public.
    sudo mkdir -p /etc/xcelsior
    if ! sudo -u proxy test -x /etc/xcelsior; then
        if ! command -v setfacl >/dev/null 2>&1; then
            sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq acl >/dev/null \
                || fail_as install_dependencies "Could not install acl for the proxy's config access"
        fi
        sudo setfacl -m u:proxy:--x /etc/xcelsior
    fi
    # Ubuntu's Squid AppArmor profile permits only the packaged config/runtime
    # paths. Keep confinement enabled and grant these three exact files.
    if [ -f /etc/apparmor.d/usr.sbin.squid ]; then
        local local_profile=/etc/apparmor.d/local/usr.sbin.squid
        sudo install -d -m 0755 /etc/apparmor.d/local
        if ! sudo grep -qF '# Xcelsior tenant proxy' "$local_profile" 2>/dev/null; then
            sudo tee -a "$local_profile" >/dev/null <<'EOF'

# Xcelsior tenant proxy
/etc/xcelsior/egress/squid.conf r,
/etc/xcelsior/egress/domains.txt r,
/run/xcelsior-egress-proxy/squid.pid rwk,
EOF
        fi
        if command -v aa-status >/dev/null 2>&1 && sudo aa-status --enabled; then
            quietly sudo apparmor_parser -r /etc/apparmor.d/usr.sbin.squid
        fi
    fi
}

_install_squid() {
    sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq squid \
        || { sudo apt-get update -qq \
            && sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq squid; }
}

install_egress_isolation() {
    info "Setting up network protection for rented containers..."
    if ! command -v squid >/dev/null 2>&1; then
        # A failure here is a missing package (an apt lock, no apt at all), not
        # a worker service that would not start.
        _stage install_dependencies
        run_step --sudo "Installing squid, which protects rented containers" _install_squid
        _stage install_service
    fi
    # The resource-abuse response reads one container's open connections
    # through the root helper, which needs the conntrack tool where the kernel
    # does not expose /proc/net/nf_conntrack (current Ubuntu does not). Without
    # it that one signal is blind; nothing else depends on it, so a failed
    # install is a warning, not a stop.
    if ! command -v conntrack >/dev/null 2>&1 && [ ! -r /proc/net/nf_conntrack ]; then
        sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq conntrack >/dev/null 2>&1 \
            || warn "Could not install conntrack; the network signal of abuse detection is off on this host"
    fi
    # The packaged service listens on every interface; ours binds only the
    # rented containers' gateway.
    sudo systemctl disable --now squid.service >/dev/null 2>&1 || true
    sudo systemctl mask squid.service >/dev/null 2>&1 || true
    prepare_egress_proxy_access

    sudo install -d -m 0755 -o root -g root /usr/local/lib/xcelsior
    sudo install -m 0644 -o root -g root "$LIB_DIR/egress_isolation.py" \
        /usr/local/lib/xcelsior/egress_isolation.py

    local unit_tmp
    unit_tmp="$(mktemp -d)"
    cat > "$unit_tmp/xcelsior-egress.service" <<'EOF'
[Unit]
Description=Xcelsior network protection for rented containers
# The proxy starts first so the check finds it listening (the check still
# waits briefly for it); on a first install it binds once this creates the network.
After=docker.service xcelsior-egress-proxy.service
Wants=xcelsior-egress-proxy.service
Requires=docker.service
PartOf=docker.service

[Service]
Type=oneshot
ExecStart=/usr/bin/python3 /usr/local/lib/xcelsior/egress_isolation.py provision

[Install]
WantedBy=multi-user.target docker.service
EOF
    cat > "$unit_tmp/xcelsior-egress.timer" <<'EOF'
[Unit]
Description=Re-check Xcelsior network protection for rented containers

[Timer]
OnBootSec=30s
OnUnitInactiveSec=2min
AccuracySec=10s

[Install]
WantedBy=timers.target
EOF
    cat > "$unit_tmp/xcelsior-egress-proxy.service" <<'EOF'
[Unit]
Description=Xcelsior proxy for rented containers (allowlisted downloads only)
After=docker.service

[Service]
User=proxy
Group=proxy
RuntimeDirectory=xcelsior-egress-proxy
ExecStart=/usr/sbin/squid -N -d 1 -f /etc/xcelsior/egress/squid.conf
ExecReload=/bin/kill -HUP $MAINPID
Restart=always
RestartSec=5
NoNewPrivileges=yes
CapabilityBoundingSet=
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectKernelTunables=yes
ProtectControlGroups=yes
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
ReadWritePaths=/var/spool/squid

[Install]
WantedBy=multi-user.target
EOF
    local unit
    for unit in xcelsior-egress.service xcelsior-egress.timer xcelsior-egress-proxy.service; do
        sudo install -m 0644 "$unit_tmp/$unit" "/etc/systemd/system/$unit"
    done
    rm -rf "$unit_tmp"
    sudo systemctl daemon-reload
    sudo systemctl enable xcelsior-egress.service xcelsior-egress.timer xcelsior-egress-proxy.service >/dev/null 2>&1

    # The first run creates the network the proxy binds to; the proxy check
    # passes once squid is listening.
    sudo systemctl start xcelsior-egress.service >/dev/null 2>&1 || true
    sudo systemctl restart xcelsior-egress-proxy.service
    sudo systemctl start xcelsior-egress.timer
    local i
    for i in 1 2 3 4 5 6 7 8 9 10; do
        if sudo systemctl start xcelsior-egress.service >/dev/null 2>&1; then
            ok "Network protection for rented containers is active"
            return 0
        fi
        sleep 2
    done
    warn "Network protection is not ready, so this machine will not receive rentals yet."
    warn "Details: sudo python3 /usr/local/lib/xcelsior/egress_isolation.py verify"
}

# The worker's modules are in $LIB_DIR, and the unit says so. A PYTHONPATH line in
# worker.env would win over the unit (systemd lets EnvironmentFile override
# Environment), and installers before 2026-12-12 wrote one pointing at
# ~/.xcelsior/lib, which the sandboxed service cannot read and which holds no
# modules: the worker then stopped at its first import on every start.
drop_stale_pythonpath() {
    if grep -q '^PYTHONPATH=' "$ENV_FILE" 2>/dev/null; then
        sed -i '/^PYTHONPATH=/d' "$ENV_FILE"
        _log "Removed PYTHONPATH from $ENV_FILE; the worker service sets it to $LIB_DIR."
    fi
}

install_systemd() {
    _stage install_service
    install_egress_isolation
    drop_stale_pythonpath

    local unit_tmp groups=""
    unit_tmp="$(mktemp)"
    if getent group docker >/dev/null 2>&1; then
        groups="SupplementaryGroups=docker"
    fi
    cat > "$unit_tmp" <<EOF
[Unit]
Description=Xcelsior Worker Agent
After=network-online.target docker.service xcelsior-privd.socket xcelsior-svid.service
Wants=network-online.target xcelsior-privd.socket xcelsior-svid.timer
Requires=docker.service

[Service]
Type=simple
User=$SERVICE_USER
Group=$SERVICE_USER
$groups
# Read by systemd itself (as root) before the sandbox below applies.
EnvironmentFile=$ENV_FILE
Environment=PYTHONPATH=$LIB_DIR
WorkingDirectory=$INSTALL_DIR
ExecStart=$VENV_PYTHON $AGENT_PATH
Restart=always
RestartSec=10
# Automatic Resume saves protected jobs when the host shuts down; the agent
# gives that 240 s (XCELSIOR_RESUME_PAUSE_BUDGET_SEC), inside this.
TimeoutStopSec=300
StandardOutput=journal
StandardError=journal
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
# systemd creates /var/lib/xcelsior (owned by the service user) and passes it to the
# worker as \$STATE_DIRECTORY. Listing a missing path in ReadWritePaths instead made
# the first start fail with 226/NAMESPACE on a fresh host.
StateDirectory=xcelsior
StateDirectoryMode=0750
# /run/xcelsior holds the GPU broker socket and the whole-machine GPU locks, kept across restarts.
RuntimeDirectory=xcelsior
RuntimeDirectoryPreserve=yes
# Self-update replaces the agent in place.
ReadWritePaths=$INSTALL_DIR
MemoryMax=4G
OOMScoreAdjust=500
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF

    sudo install -m 0644 "$unit_tmp" /etc/systemd/system/xcelsior-worker.service
    rm -f "$unit_tmp"
    sudo systemctl daemon-reload
    quietly sudo systemctl enable xcelsior-worker
    sudo systemctl restart xcelsior-worker
    ok "Worker agent installed and running as systemd service"
    info "View logs: sudo journalctl -u xcelsior-worker -f"
}

# ── Post-install verification (B9) ───────────────────────────────────

verify_host_online() {
    # The public /host/<id> surface is retired (410); ask the product API, as the owner.
    local host_id bearer started i row last_seen status admitted
    host_id="$(_env_value XCELSIOR_HOST_ID)"
    [ -z "$host_id" ] && return 0
    bearer="$(_api_bearer)" || return 0
    started=$(date +%s)
    info "Waiting for the first heartbeat from $host_id (up to 90s)..."
    for i in $(seq 1 18); do
        row=$(curl -fsS --max-time 5 -H "Authorization: Bearer $bearer" \
            "$XCELSIOR_API/hosts?active_only=false" 2>/dev/null | python3 -c '
import json, sys
host = next((h for h in json.load(sys.stdin).get("hosts", []) if h.get("host_id") == sys.argv[1]), {})
print(int(float(host.get("last_seen") or 0)), host.get("status", ""), str(host.get("admitted") is True).lower(), sep="|")
' "$host_id" 2>/dev/null || true)
        last_seen="${row%%|*}"
        status="$(printf '%s' "$row" | cut -d'|' -f2)"
        admitted="${row##*|}"
        if [ -n "$last_seen" ] && [ "$last_seen" -ge "$started" ] 2>/dev/null; then
            if [ "$admitted" = "true" ]; then
                ok "Host $host_id is connected, admitted and $status"
            else
                ok "Host $host_id is connected (heartbeat received)"
                info "It is pending admission review and not eligible for work yet; the dashboard shows its status"
            fi
            return 0
        fi
        sleep 5
    done
    warn "No heartbeat from $host_id yet. Check: sudo journalctl -u xcelsior-worker -n 50 --no-pager"
    return 1
}

# ── Beacon: a heads-up on this machine while a rental runs on its GPU ──
#
# A host that also works on this machine must not start GPU work on a card a
# customer's rental holds: a process of its own there is an SLA breach against
# the host. The beacon tells it, on the machine: one line in each new terminal,
# and a pop-up on the machine's screen when a rental starts or ends. It reads Docker's own record
# of the containers the worker started (label xcelsior.managed=true), so it is
# right even while the worker restarts, and it runs as the installing user, who
# can already reach Docker. Existing hosts add it with: install.sh --beacon

BEACON_BIN=/usr/local/bin/xcelsior-beacon
BEACON_SHELL=/usr/local/lib/xcelsior/beacon.sh
BEACON_PROFILE=/etc/profile.d/xcelsior-beacon.sh
BEACON_UNIT=xcelsior-beacon.service

_beacon_script() {
    cat <<'PY'
#!/usr/bin/env python3
"""xcelsior-beacon: is an Xcelsior rental running on this machine's GPU?

  xcelsior-beacon status         one line per rental on a GPU; nothing when none
  xcelsior-beacon watch [--once] a pop-up on this machine's screen when a rental starts or ends

Reads Docker's record of the containers the Xcelsior worker started (label
xcelsior.managed=true). Installed by install.sh --beacon; runs as you.
"""

import datetime
import json
import os
import re
import subprocess
import sys
import time

GPU_UUID = re.compile(r"GPU-[0-9A-Za-z-]+")
INTERVAL_SEC = 5


def _run(*cmd):
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def _gpu_names():
    out = _run("nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader")
    names = {}
    for line in (out or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            name = parts[2]
            for prefix in ("NVIDIA ", "GeForce "):
                name = name.removeprefix(prefix)
            names[parts[1]] = (parts[0], name)
    return names


def _which(uuids, names, every):
    known = [names[u] for u in uuids if u in names]
    if every and not uuids:
        return "Every GPU"
    if not known:
        return "A GPU"
    models = ", ".join(dict.fromkeys(name for _, name in known))
    if len(known) == 1:
        return f"GPU {known[0][0]} ({models})"
    indexes = [index for index, _ in known]
    return f"GPUs {', '.join(indexes[:-1])} and {indexes[-1]} ({models})"


def _started(container):
    stamp = str((container.get("State") or {}).get("StartedAt") or "")[:19]
    try:
        return datetime.datetime.fromisoformat(stamp + "+00:00").timestamp()
    except ValueError:
        return time.time()


def rentals():
    """{container id: (which GPU, started)}, or None when Docker cannot say."""
    ids = _run("docker", "ps", "-q", "--filter", "label=xcelsior.managed=true")
    if ids is None:
        return None
    ids = ids.split()
    if not ids:
        return {}
    try:
        containers = json.loads(_run("docker", "inspect", *ids) or "")
    except ValueError:
        return None
    names = _gpu_names()
    found = {}
    for container in containers:
        host = container.get("HostConfig") or {}
        requests = host.get("DeviceRequests") or []
        uuids = list(dict.fromkeys(GPU_UUID.findall(json.dumps([requests, host.get("Devices")]))))
        every = any((r or {}).get("Count") == -1 for r in requests)
        found[str(container.get("Id", ""))[:12]] = (_which(uuids, names, every), _started(container))
    return found


def _since(started):
    when = datetime.datetime.fromtimestamp(started)
    if when.date() == datetime.date.today():
        return when.strftime("%H:%M")
    return when.strftime("%b %d %H:%M")


def _is_are(which):
    return "are" if which.startswith(("GPUs", "Every")) else "is"


def status():
    found = rentals() or {}
    for which, started in sorted(found.values()):
        line = (
            f"Heads up: {which} {_is_are(which)} running an Xcelsior rental (since {_since(started)})."
            " Your own GPU work on it counts against this host until the rental ends."
        )
        print(f"\033[33m{line}\033[0m" if sys.stdout.isatty() else line)
    return 0


def _state_path():
    base = os.environ.get("XDG_RUNTIME_DIR") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "xcelsior-beacon.json")


def _notify(title, body, urgency):
    _run("notify-send", "--app-name=Xcelsior", f"--urgency={urgency}", title, body)


def watch_once():
    found = rentals()
    if found is None:
        return
    path = _state_path()
    try:
        with open(path) as fh:
            told = json.load(fh)
    except (OSError, ValueError):
        told = {}
    for cid, (which, started) in found.items():
        if cid not in told:
            _notify(
                f"{which} {_is_are(which)} rented now",
                f"A customer's instance started at {_since(started)}."
                " Don't start your own GPU work on it until it ends.",
                "critical",  # stays on screen until dismissed
            )
    for cid, which in told.items():
        if cid not in found:
            _notify(
                f"{which} {_is_are(which)} free again", "The rental ended. It is yours to use.", "normal"
            )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump({cid: which for cid, (which, _) in found.items()}, fh)


def main(argv):
    command = argv[1] if len(argv) > 1 else "status"
    if command == "status":
        return status()
    if command == "watch":
        while True:
            watch_once()
            if "--once" in argv:
                return 0
            time.sleep(INTERVAL_SEC)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
PY
}

_beacon_shell() {
    cat <<EOF
# Xcelsior: one line in a new terminal while a rental runs on this machine's GPU
# (install.sh --beacon). Nothing when the GPUs are free.
case \$- in *i*) ;; *) return 0 ;; esac
if [ -z "\${XCELSIOR_BEACON_SHOWN:-}" ] && command -v xcelsior-beacon >/dev/null 2>&1; then
    XCELSIOR_BEACON_SHOWN=1
    timeout 3 $BEACON_BIN status 2>/dev/null
fi
true
EOF
}

install_beacon() {
    local tmp
    tmp="$(mktemp -d)"
    _beacon_script > "$tmp/xcelsior-beacon"
    _beacon_shell > "$tmp/beacon.sh"
    printf '%s\n' "# Xcelsior: login shells (ssh) show the rental heads-up too." \
        "[ -r $BEACON_SHELL ] && . $BEACON_SHELL" > "$tmp/profile.sh"
    sudo install -d -m 0755 "$(dirname "$BEACON_SHELL")"
    sudo install -m 0755 "$tmp/xcelsior-beacon" "$BEACON_BIN"
    sudo install -m 0644 "$tmp/beacon.sh" "$BEACON_SHELL"
    sudo install -m 0644 "$tmp/profile.sh" "$BEACON_PROFILE"
    rm -rf "$tmp"
    # A terminal opened on the screen starts a non-login shell, which reads ~/.bashrc only.
    if [ -f "$HOME/.bashrc" ] && ! grep -qF "$BEACON_SHELL" "$HOME/.bashrc"; then
        printf '\n# Xcelsior: a heads-up while a rental runs on this GPU (install.sh --beacon)\n[ -r %s ] && . %s\n' \
            "$BEACON_SHELL" "$BEACON_SHELL" >> "$HOME/.bashrc"
    fi
    ok "Heads-up in each new terminal while a rental runs on this machine's GPU"
    install_beacon_popup
}

install_beacon_popup() {
    _open_log
    if ! command -v notify-send >/dev/null 2>&1 || [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
        info "No pop-ups from this terminal: it is not on the machine's own screen (an SSH session, say). For pop-ups too, run install.sh --beacon in a terminal on that screen."
        _log "No screen session here (notify-send, DISPLAY or WAYLAND_DISPLAY missing)."
        return 0
    fi
    local unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    mkdir -p "$unit_dir"
    cat > "$unit_dir/$BEACON_UNIT" <<EOF
[Unit]
Description=Xcelsior: a pop-up when a rental starts or ends on this machine's GPU

[Service]
ExecStart=$BEACON_BIN watch
Restart=on-failure
RestartSec=30

[Install]
WantedBy=default.target
EOF
    if systemctl --user daemon-reload >> "$INSTALL_LOG" 2>&1 \
        && systemctl --user enable "$BEACON_UNIT" >> "$INSTALL_LOG" 2>&1 \
        && systemctl --user restart "$BEACON_UNIT" >> "$INSTALL_LOG" 2>&1; then
        ok "Pop-up on this screen when a rental starts or ends (runs as you: systemctl --user status $BEACON_UNIT)"
    else
        warn "The pop-up did not start; details in $INSTALL_LOG"
    fi
}

uninstall_beacon() {
    systemctl --user disable --now "$BEACON_UNIT" >/dev/null 2>&1 || true
    rm -f "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$BEACON_UNIT"
    sudo rm -f "$BEACON_BIN" "$BEACON_SHELL" "$BEACON_PROFILE"
    if [ -f "$HOME/.bashrc" ]; then
        sed -i "\#xcelsior-beacon\|install.sh --beacon\|$BEACON_SHELL#d" "$HOME/.bashrc"
    fi
}

install_registry_login() {
    if ! grep -qE '^(XCELSIOR_REGISTRY_URL|XCELSIOR_REGISTRY_USERNAME)=' "$ENV_FILE" 2>/dev/null; then
        # The usual case: no private registry, nothing to warn about.
        _log "No registry credentials in $ENV_FILE; no docker login service."
        return 0
    fi

    info "Installing registry login systemd service..."

    sudo tee /usr/local/bin/xcelsior-registry-login.sh >/dev/null <<'SHELL'
#!/usr/bin/env bash
set -eu
: "${XCELSIOR_REGISTRY_URL:?missing}"
: "${XCELSIOR_REGISTRY_USERNAME:?missing}"
: "${XCELSIOR_REGISTRY_PASSWORD:?missing}"
host="${XCELSIOR_REGISTRY_URL#https://}"
host="${host#http://}"
host="${host%%/*}"
printf '%s' "$XCELSIOR_REGISTRY_PASSWORD" | docker login "$host" \
    --username "$XCELSIOR_REGISTRY_USERNAME" --password-stdin >/dev/null
SHELL
    sudo chmod 755 /usr/local/bin/xcelsior-registry-login.sh

    local unit_tmp
    unit_tmp="$(mktemp)"
    cat > "$unit_tmp" <<EOF
[Unit]
Description=Xcelsior Registry Login (docker login on boot)
After=docker.service network-online.target
Wants=network-online.target
Requires=docker.service
Before=xcelsior-worker.service

[Service]
Type=oneshot
RemainAfterExit=yes
EnvironmentFile=$ENV_FILE
ExecStart=/usr/local/bin/xcelsior-registry-login.sh
SuccessExitStatus=0 1

[Install]
WantedBy=multi-user.target
EOF
    sudo install -m 0644 "$unit_tmp" /etc/systemd/system/xcelsior-registry-login.service
    rm -f "$unit_tmp"

    sudo systemctl daemon-reload
    quietly sudo systemctl enable xcelsior-registry-login
    sudo systemctl start xcelsior-registry-login || warn "Registry login failed — see journalctl -u xcelsior-registry-login"
}

# ── Wizard mode (B5) ─────────────────────────────────────────────────

run_wizard() {
    info "Checking for Node.js..."
    if ! command -v npx >/dev/null 2>&1; then
        warn "Node.js/npx not found — using direct agent install instead"
    elif ! have_terminal; then
        warn "No terminal is attached, so the wizard cannot run — using direct agent install instead"
    else
        info "Launching interactive wizard..."
        # The wizard reads keys from the terminal. Under `curl ... | bash` its
        # stdin would otherwise be the end of this script.
        if npx --yes "$WIZARD_PACKAGE" </dev/tty; then
            return 0
        fi
        warn "Wizard failed (network, npm, or package error) — falling back to direct agent install"
    fi
    install_agent
    install_registry_login
    install_systemd
    verify_host_online || INSTALL_NO_HEARTBEAT=1
}

# ── Lifecycle subcommands (B10) ──────────────────────────────────────

show_help() {
    cat <<EOF
Xcelsior GPU Cloud Installer

Usage:
  bash install.sh [--wizard | -w]     Interactive onboarding wizard (default)
  bash install.sh [--agent-only | -a] Install worker agent only
  bash install.sh [--update | -u]     Re-download agent + restart service
  bash install.sh [--beacon]          Heads-up on this machine while a rental runs on its GPU
  bash install.sh [--uninstall]       Remove systemd units (keeps ~/.xcelsior, /opt/xcelsior)
  bash install.sh [--help | -h]       Show this help

Environment:
  XCELSIOR_API_URL   API base URL (default: https://xcelsior.ca)
  XCELSIOR_STAGE_HOST_TOOLS=1  Stage host binaries (not recommended)
  XCELSIOR_SETUP_TOKEN  Set by the command the dashboard gives you: shows this
                        install live on the dashboard's hosting page
EOF
}

do_uninstall() {
    info "Stopping and removing Xcelsior systemd units..."
    sudo systemctl stop xcelsior-worker xcelsior-registry-login xcelsior-privd.socket 2>/dev/null || true
    sudo systemctl disable xcelsior-worker xcelsior-registry-login xcelsior-privd.socket 2>/dev/null || true
    sudo rm -f /etc/systemd/system/xcelsior-worker.service \
        /etc/systemd/system/xcelsior-registry-login.service \
        /etc/systemd/system/xcelsior-privd.socket \
        /etc/systemd/system/xcelsior-privd@.service \
        /usr/local/bin/xcelsior-registry-login.sh
    sudo rm -rf "$PRIVD_DIR"
    uninstall_beacon
    sudo systemctl daemon-reload
    ok "Systemd units removed (config kept at $CONFIG_DIR, agent at $INSTALL_DIR, user '$SERVICE_USER' kept)"
}

do_update() {
    install_agent
    if systemctl list-unit-files xcelsior-worker.service >/dev/null 2>&1; then
        step "Starting the worker"
        install_systemd
        install_beacon
        verify_host_online || INSTALL_NO_HEARTBEAT=1
    fi
}

# ── Main ─────────────────────────────────────────────────────────────

main() {
    echo ""
    echo -e "${CYAN}╔══════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║     Xcelsior GPU Cloud Installer     ║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════╝${NC}"
    echo ""

    local mode="${1:---wizard}"

    case "$mode" in
        --help|-h) show_help; exit 0 ;;
        --uninstall) check_platform; do_uninstall; exit 0 ;;
        --beacon)
            _log "== install.sh --beacon, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
            install_beacon
            info "Install log: $INSTALL_LOG"
            exit 0
            ;;
    esac

    # The manual paths count their steps; the wizard shows its own.
    case "$mode" in
        --agent-only|-a|--update|-u) STEP_TOTAL=5 ;;
    esac
    _log "== install.sh $mode, $(date -u +%Y-%m-%dT%H:%M:%SZ)"

    # From here a stop says what stopped it and links the page with the fix.
    _ISSUE_FILE="$(mktemp 2>/dev/null || true)"
    trap _on_exit EXIT
    if [ -n "$SETUP_TOKEN" ] && [ "$STEP_TOTAL" -eq 0 ]; then
        _setup_send running "[$(_event_json install.step info "" \
            "The installer started the setup wizard on this machine." \
            '{"step":"Setup wizard","n":1,"of":1,"status":"running"}')]"
    fi

    step "Checking this machine"
    check_platform
    check_deps
    check_nvidia
    check_docker

    case "$mode" in
        --wizard|-w)
            run_wizard
            ;;
        --agent-only|-a)
            install_agent
            step "Starting the worker"
            install_registry_login
            install_systemd
            install_beacon
            verify_host_online || INSTALL_NO_HEARTBEAT=1
            ;;
        --update|-u)
            do_update
            ;;
        *)
            INSTALL_REPORTED=1
            show_help
            exit 1
            ;;
    esac

    local host_id
    host_id="$(_env_value XCELSIOR_HOST_ID)"
    echo ""
    ok "Local setup complete. Check the dashboard for host admission status."
    info "Dashboard: $XCELSIOR_API/dashboard/hosts"
    if [ -n "$host_id" ]; then
        info "This machine on the dashboard: $XCELSIOR_API/dashboard/hosting?host=$(_urlencode "$host_id")"
    fi
    info "Install log: $INSTALL_LOG"
    if [ -n "$INSTALL_NO_HEARTBEAT" ]; then
        _report_issue install_no_heartbeat \
            "The worker started, but it has not checked in with Xcelsior yet." warn
    else
        _install_finished
    fi
    echo ""
}

# Run main when executed (bash install.sh) or piped (curl ... | bash, where
# BASH_SOURCE[0] is empty), but not when sourced for its functions (the wizard).
if [[ "${BASH_SOURCE[0]:-$0}" == "$0" ]]; then
    main "$@"
fi
