"""One machine's health, as its owner sees it: the host panel's model.

The panel answers, for each machine, whether it can take work right now and,
when it cannot, what happened, why, how to fix it and how to start again
(``hosts/host_issues.py``). Everything here is read from what the platform
already records: the hosts row, its GPUs, the latest verification and its
history, the worker's telemetry, the agent release this deployment serves,
the agent commands and rollouts, and the machine's own log (``host_events``).

**Ready** is one rule, used by every count a host sees (the overview, the
hosting page, the sidebar): online (a report within the scheduler's freshness
window), admitted, verified and current, and taking new rentals. A machine that
is online but not ready says why, with the issue that blocks it. Before this,
"active" meant only that the machine was heartbeating, so a machine that had
lost its verification still counted as one of your active hosts.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from typing import Any, Iterable, Mapping

import host_events
from host_issues import (
    ACTION_LABELS,
    INSTALL_COMMAND,
    LAYER_NAMES,
    LAYER_PURPOSE,
    LAYERS,
    TIPS,
    UPDATE_COMMAND,
    describe,
    lang_of,
)

log = logging.getLogger("xcelsior.host_health")

#: How long a check may run before the panel stops saying "checking now".
CHECK_RUNNING_SEC = 15 * 60
#: How long the worker's word on a check that did not run (it waits for a
#: rental, a busy GPU; the GPU test could not start) stays on the panel.
CHECK_STOPPED_SHOWN_SEC = 24 * 3600
#: The lines that say where a machine's check stands, newest wins.
CHECK_KINDS = (
    "check.requested",
    "check.started",
    "check.deferred",
    "check.finished",
    "verification.result",
)
#: The lines that say why a machine went offline; ``host.online`` ends one.
OFFLINE_CAUSE_KINDS = ("credentials.refused", "agent.gpu_lost", "host.online")
#: The issues those lines name. The panel shows the cause in full and the plain
#: "offline" card beside it no more (lib/host-panel.ts OFFLINE_CAUSES; a test holds both).
OFFLINE_CAUSE_CODES = ("credentials_refused", "gpu_lost", "driver_mismatch")
#: What the worker says about the machine itself (agent 2.6.6): a
#: ``machine.warning`` line naming the condition when it starts, again every six
#: hours while it lasts, and a ``machine.ok`` line when it ends. A new run of the
#: worker (``agent.started``) says again what still holds.
MACHINE_KINDS = ("machine.warning", "machine.ok", "agent.started")
#: Conditions that last until the worker says they ended.
MACHINE_STATES = ("driver_mismatch", "docker_down", "disk_low", "clock_skew")
#: A condition the worker repeats every six hours is stale after seven.
MACHINE_STATE_FRESH_SEC = 7 * 3600
#: What the driver reported about a GPU (NVML Xid events): it lasts until the
#: machine restarts (a newer ``agent.started`` line from another boot), and is
#: shown a day at most.
MACHINE_UNTIL_RESTART = ("gpu_fell_off_bus", "gpu_memory_errors", "gpu_needs_reset")
MACHINE_UNTIL_RESTART_SEC = 24 * 3600
#: Things that happened, and how long each stays on the panel.
MACHINE_HAPPENINGS = {"host_sleeps": 24 * 3600}
#: Failures shown on the panel, newest first.
FAILURES_SHOWN = 10

_GENERIC_MINUTES = {"en": "several", "fr": "plusieurs"}

READY = "ready"
ATTENTION = "attention"
OFFLINE = "offline"
SETTING_UP = "setting_up"
PAUSED = "paused"

STATE_LABELS = {
    "en": {
        READY: "Ready for rentals",
        ATTENTION: "Needs attention",
        OFFLINE: "Offline",
        SETTING_UP: "Setting up",
        PAUSED: "Paused by you",
    },
    "fr": {
        READY: "Prête pour les locations",
        ATTENTION: "Demande votre attention",
        OFFLINE: "Hors ligne",
        SETTING_UP: "Configuration en cours",
        PAUSED: "En pause (par vous)",
    },
}

GPU_STATE_LABELS = {
    "en": {
        "renting": "Rented",
        "free": "Online, free",
        "outside_use": "In use by you",
        "paused": "Paused",
        "unhealthy": "Unhealthy",
        "offline": "Offline",
        "not_ready": "Online, not rentable",
    },
    "fr": {
        "renting": "Louée",
        "free": "En ligne, libre",
        "outside_use": "Utilisée par vous",
        "paused": "En pause",
        "unhealthy": "En mauvais état",
        "offline": "Hors ligne",
        "not_ready": "En ligne, non louable",
    },
}


def freshness_window_sec() -> int:
    """The scheduler's own rule for a machine that is still reporting."""
    from control_plane.scheduler.config import SchedulerConfig

    return int(SchedulerConfig.from_env().host_freshness_timeout_sec)


# ── Verification, in plain words ─────────────────────────────────────

_NETWORK_ACTUAL = re.compile(
    r"loss=(?P<loss>[\d.]+)%, jitter=(?P<jitter>[\d.]+)ms, throughput=(?P<tp>[\d.]+) Mbps"
)


def network_figures(checks: Iterable[Mapping[str, Any]] | None) -> dict[str, Any] | None:
    """The last network test's figures, as numbers, with the bar it was held to."""
    from verification import VERIFICATION_THRESHOLDS, check_status

    check = next(
        (c for c in checks or () if c.get("check_name") == "network_quality"),
        None,
    )
    if check is None:
        return None
    measured = dict(check.get("measured") or {})
    if not measured:
        match = _NETWORK_ACTUAL.search(str(check.get("actual") or ""))
        if not match:
            return None
        measured = {
            "packet_loss_pct": float(match["loss"]),
            "jitter_ms": float(match["jitter"]),
            "throughput_mbps": float(match["tp"]),
            "latency_avg_ms": None,
        }
    # A fixed shape, whatever the record holds: the page's HostNetwork type.
    return {
        "throughput_mbps": measured.get("throughput_mbps"),
        "packet_loss_pct": measured.get("packet_loss_pct"),
        "jitter_ms": measured.get("jitter_ms"),
        "latency_avg_ms": measured.get("latency_avg_ms"),
        "min_throughput_mbps": measured.get(
            "min_throughput_mbps", VERIFICATION_THRESHOLDS["min_network_throughput_mbps"]
        ),
        "max_packet_loss_pct": measured.get(
            "max_packet_loss_pct", VERIFICATION_THRESHOLDS["max_network_loss_pct"]
        ),
        "max_jitter_ms": measured.get(
            "max_jitter_ms", VERIFICATION_THRESHOLDS["max_network_jitter_ms"]
        ),
        # Which measurement of its check this was (a failed test is measured again).
        "attempt": int(measured.get("attempt") or 1),
        "status": check_status(dict(check)),
        "measured_at": check.get("timestamp"),
    }


def _num(value: Any, lang: str) -> str:
    if value is None:
        return "?"
    text = f"{float(value):.1f}".rstrip("0").rstrip(".")
    return text.replace(".", ",") if lang == "fr" else text


def _network_words(fig: Mapping[str, Any], lang: str) -> tuple[str, str]:
    """What the network test measured, and what it needed, in a sentence fragment."""
    tp, loss, jitter = fig.get("throughput_mbps"), fig.get("packet_loss_pct"), fig.get("jitter_ms")
    need_tp, need_loss, need_jitter = (
        fig.get("min_throughput_mbps"),
        fig.get("max_packet_loss_pct"),
        fig.get("max_jitter_ms"),
    )
    if lang == "fr":
        return (
            f"{_num(tp, lang)} Mbit/s avec {_num(loss, lang)} % de perte de paquets et "
            f"{_num(jitter, lang)} ms de gigue",
            f"au moins {_num(need_tp, lang)} Mbit/s, au plus {_num(need_loss, lang)} % de "
            f"perte et {_num(need_jitter, lang)} ms de gigue",
        )
    return (
        f"{_num(tp, lang)} Mbps with {_num(loss, lang)}% packet loss and "
        f"{_num(jitter, lang)} ms jitter",
        f"at least {_num(need_tp, lang)} Mbps, at most {_num(need_loss, lang)}% loss and "
        f"{_num(need_jitter, lang)} ms jitter",
    )


#: The worker's reasons a network reading is missing (agent 2.6.6), each to the
#: issue that says what to fix. A reason not listed is a connection problem.
_PING_CAUSES = {"missing": "network_ping_missing", "no_reply": "network_ping_blocked"}
_DOWNLOAD_REFUSED = ("rate_limited", "refused")


def network_cause(check: Mapping[str, Any]) -> str | None:
    """The issue for a network test that got no reading for a reason other than the connection.

    ``ping_error`` and ``throughput_error`` come from agent 2.6.6. An older
    agent reports a ping that got nothing back as 100% loss with no round-trip
    time at all, which no link that also carried the report could produce.
    """
    measured = check.get("measured") or {}
    ping = str(measured.get("ping_error") or "")
    if ping in _PING_CAUSES:
        return _PING_CAUSES[ping]
    download = str(measured.get("throughput_error") or "")
    if download in _DOWNLOAD_REFUSED or download.startswith("http_5"):
        return "network_download_refused"
    loss = measured.get("packet_loss_pct")
    if not ping and loss is not None and float(loss) >= 100 and not measured.get("latency_avg_ms"):
        return "network_ping_blocked"
    return None


def thermal_cause(check: Mapping[str, Any]) -> str | None:
    """The issue for a thermal check that failed for a reason other than heat.

    Read from the check's figures (``measured``, recorded since this change):
    a card whose test stopped under load, or a card slowed by its power, not
    its temperature. A record without them is the heat issue, as before.
    """
    from verification import VERIFICATION_THRESHOLDS

    measured = check.get("measured") or {}
    if measured.get("failed_under_load"):
        return "gpu_unstable_under_load"
    limit = float(VERIFICATION_THRESHOLDS["max_throttle_share_pct"]) / 100
    power = float(measured.get("power_fault_share") or 0)
    if power > limit and not measured.get("too_hot") and not measured.get("heat_fault"):
        return "thermal_power"
    return None


#: The layers whose failure can name a more exact cause than the layer.
_LAYER_CAUSES = {"network_quality": network_cause, "thermal_stability": thermal_cause}


def _check_facts(check: Mapping[str, Any], lang: str) -> dict[str, Any]:
    facts = {
        "measured": str(check.get("actual") or "?"),
        "required": str(check.get("expected") or "?"),
        "details": str(check.get("details") or ""),
    }
    if check.get("check_name") == "network_quality":
        fig = network_figures([check])
        if fig:
            facts["measured"], facts["required"] = _network_words(fig, lang)
    return facts


def layer_views(checks: Iterable[Mapping[str, Any]] | None, lang: str = "en") -> list[dict]:
    """The seven shield layers, outermost first, each with its outcome and its issue."""
    from verification import CHECK_FAIL, CHECK_PASS, check_status

    lang = lang_of(lang)
    by_name = {str(c.get("check_name")): dict(c) for c in checks or () if c.get("check_name")}
    out = []
    for code in LAYERS:
        check = by_name.get(code)
        status = check_status(check) if check else "none"
        view: dict[str, Any] = {
            "code": code,
            "name": LAYER_NAMES[lang][code],
            "purpose": LAYER_PURPOSE[lang][code],
            "status": status,
            "measured": str(check.get("actual") or "") if check else "",
            "required": str(check.get("expected") or "") if check else "",
            "checked_at": check.get("timestamp") if check else None,
            "issue": None,
        }
        if check and status == CHECK_FAIL:
            cause = _LAYER_CAUSES[code](check) if code in _LAYER_CAUSES else None
            view["issue"] = describe(cause or code, lang, **_check_facts(check, lang))
        elif check and status != CHECK_PASS:
            view["issue"] = describe(
                "not_measured",
                lang,
                layer_code=code,
                details=str(check.get("details") or check.get("actual") or ""),
            )
        out.append(view)
    return out


def verification_issues(v: Any, lang: str = "en", *, now: float | None = None) -> list[dict]:
    """What keeps a verification record from passing, most important first.

    ``v`` is a ``HostVerification`` or None (no check yet).
    """
    from verification import (
        HOLD_ADMIN_REJECTED,
        HOLD_IDENTITY_MISMATCH,
        HOLD_JOB_FAILURES,
        VERIFICATION_THRESHOLDS,
        verification_freshness,
    )

    lang = lang_of(lang)
    current = now if now is not None else time.time()
    if v is None:
        return [describe("never_verified", lang)]
    state = getattr(v.state, "value", None) or str(v.state)
    issues: list[dict] = []
    if v.hold_reason and v.hold_active(current):
        if v.hold_reason == HOLD_IDENTITY_MISMATCH:
            issues.append(describe("identity_hold", lang, details=v.deverify_reason))
        elif v.hold_reason == HOLD_ADMIN_REJECTED:
            issues.append(describe("admin_hold", lang, details=v.deverify_reason))
        elif v.hold_reason == HOLD_JOB_FAILURES:
            issues.append(
                describe(
                    "job_failure_hold",
                    lang,
                    count=v.failure_count or VERIFICATION_THRESHOLDS["job_failure_threshold"],
                )
            )
    if state == "unverified":
        issues.append(describe("never_verified", lang))
        return issues
    identity_held = bool(v.hold_reason == HOLD_IDENTITY_MISMATCH and v.hold_active(current))
    for layer in layer_views(v.checks, lang):
        # Held for review because the GPU changed: support clears it, so the
        # identity layer's own "edit the listing, check again" would contradict
        # the hold (and Check again is refused while it lasts).
        if layer["issue"] and not (identity_held and layer["code"] == "gpu_identity"):
            issues.append(layer["issue"])
    if (
        state == "deverified"
        and not issues
        and "fingerprint drift" in str(v.deverify_reason or "").lower()
    ):
        issues.append(describe("fingerprint_drift", lang))
    if state == "verified":
        freshness = verification_freshness(state, v.last_check_at, v.next_check_at, now=current)
        if freshness == "overdue" and v.last_check_at:
            issues.append(
                describe("verification_overdue", lang, age=_age(current - v.last_check_at, lang))
            )
    return issues


def _age(seconds: float, lang: str) -> str:
    hours = int(seconds // 3600)
    if hours >= 48:
        n = hours // 24
        return f"{n} jours" if lang == "fr" else f"{n} days"
    if hours >= 1:
        return f"{hours} h"
    minutes = max(1, int(seconds // 60))
    return f"{minutes} min"


def journal_summary(v: Any, issues: list[dict]) -> str:
    """The one line the worker writes to its journal after a check."""
    state = (getattr(v.state, "value", None) or str(v.state)) if v is not None else "unverified"
    if not issues:
        return f"Verification {state}: every check passed."
    names = "; ".join(f"{i['title']} ({i['code']})" for i in issues)
    return f"Verification {state}: {names}. What to do: see the host panel."


def log_summary(v: Any, issues: list[dict]) -> str:
    """The check's line in the host panel's own log, where "see the host panel" is no help.

    It names what failed in the panel's words; the fix is on the issue the line opens.
    """
    state = (getattr(v.state, "value", None) or str(v.state)) if v is not None else "unverified"
    blocking = [i for i in issues if i.get("severity") == "blocking"]
    if state == "verified" and not blocking:
        return "The check passed. Every test met what renters need."
    names = "; ".join(str(i["title"]) for i in (blocking or issues))
    return f"The check failed: {names}." if names else "The check did not pass."


# ── One machine ──────────────────────────────────────────────────────


def _epoch(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _payload(row: Mapping[str, Any]) -> dict:
    import json

    payload = row.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            payload = {}
    return payload if isinstance(payload, dict) else {}


def _agent_release() -> dict | None:
    try:
        from routes.static import served_release

        return served_release()
    except Exception:
        return None


def _rows(conn, sql: str, params: Iterable[Any]) -> list[dict]:
    cur = conn.execute(sql, tuple(params))
    names = [d.name for d in cur.description]
    return [dict(zip(names, r)) if not isinstance(r, Mapping) else dict(r) for r in cur.fetchall()]


def _read(conn, host_ids: list[str]) -> dict[str, dict]:
    """Everything the panel needs about these hosts, in a few reads."""
    hosts = {
        str(r["host_id"]): r
        for r in _rows(
            conn,
            """SELECT host_id, status, owner_user_id, admission_state, admitted_at, payload,
                      version, EXTRACT(EPOCH FROM last_observed_at) AS observed_at,
                      registered_at
                 FROM hosts WHERE host_id = ANY(%s)""",
            (host_ids,),
        )
    }
    for r in hosts.values():
        r["gpus"] = []
        r["telemetry"] = {}
        r["rollout"] = None
        r["update_pending"] = False
        r["failures"] = []
        r["renting"] = 0
    for g in _rows(
        conn,
        """SELECT d.host_id, d.gpu_device_id::text AS gpu_device_id, d.gpu_uuid,
                  d.device_index, d.model, d.total_vram_mb, d.health,
                  d.outside_processes, d.outside_vram_mb,
                  EXISTS (SELECT 1 FROM gpu_device_allocations a
                           WHERE a.gpu_device_id = d.gpu_device_id
                             AND a.released_at IS NULL) AS allocated,
                  EXISTS (SELECT 1 FROM gpu_rent_pauses p
                           WHERE p.gpu_device_id = d.gpu_device_id) AS rent_paused
             FROM host_gpu_devices d
            WHERE d.host_id = ANY(%s) AND d.retired_at IS NULL
              AND d.parent_gpu_device_id IS NULL
            ORDER BY d.host_id, d.device_index NULLS LAST, d.gpu_uuid""",
        (host_ids,),
    ):
        if g["host_id"] in hosts:
            hosts[g["host_id"]]["gpus"].append(g)
    for t in _rows(
        conn,
        """SELECT host_id, gpu_uuid, sample, EXTRACT(EPOCH FROM received_at) AS received_at
             FROM telemetry_latest WHERE host_id = ANY(%s)""",
        (host_ids,),
    ):
        if t["host_id"] in hosts:
            hosts[t["host_id"]]["telemetry"][str(t["gpu_uuid"] or "")] = t
    for r in _rows(
        conn,
        """SELECT DISTINCT ON (host_id) host_id, status, error, target_sha, enqueued_at,
                  completed_at
             FROM agent_rollouts WHERE host_id = ANY(%s)
            ORDER BY host_id, enqueued_at DESC""",
        (host_ids,),
    ):
        if r["host_id"] in hosts:
            hosts[r["host_id"]]["rollout"] = r
    for r in _rows(
        conn,
        """SELECT DISTINCT host_id FROM agent_commands
            WHERE host_id = ANY(%s) AND command = 'upgrade_agent'
              AND status IN ('pending', 'claimed')
              AND expires_at > EXTRACT(EPOCH FROM NOW())""",
        (host_ids,),
    ):
        if r["host_id"] in hosts:
            hosts[r["host_id"]]["update_pending"] = True
    return hosts


def _failures(cur_conn, host_id: str, since: float) -> list[dict]:
    return _rows(
        cur_conn,
        """SELECT job_id, failed_at, reason FROM job_failure_log
            WHERE host_id = %s AND failed_at >= %s ORDER BY failed_at DESC LIMIT %s""",
        (host_id, since, FAILURES_SHOWN),
    )


def _gpu_views(row: dict, online: bool, ready: bool, lang: str, now: float) -> list[dict]:
    from gpu_telemetry import renter_view

    out = []
    labels = GPU_STATE_LABELS[lang]
    for g in row["gpus"]:
        tele = row["telemetry"].get(str(g["gpu_uuid"]))
        sample = tele.get("sample") if tele else None
        fresh = bool(tele and (now - float(tele.get("received_at") or 0)) < 60)
        if not online:
            state = "offline"
        elif g["allocated"]:
            state = "renting"
        elif str(g["health"]) in ("unhealthy", "degraded"):
            state = "unhealthy"
        elif g["rent_paused"]:
            state = "paused"
        elif (g["outside_processes"] or 0) > 0:
            state = "outside_use"
        elif ready:
            state = "free"
        else:
            state = "not_ready"
        view = {
            "gpu_device_id": g["gpu_device_id"],
            "index": g["device_index"],
            "model": g["model"],
            "vram_gb": round(int(g["total_vram_mb"] or 0) / 1024, 1),
            "state": state,
            "state_label": labels[state],
            # Green when it is online and can take or is doing work.
            "dot": (
                "green"
                if state in ("free", "renting")
                else (
                    "red"
                    if state
                    in (
                        "offline",
                        "unhealthy",
                    )
                    else "amber"
                )
            ),
            "telemetry": renter_view(sample) if isinstance(sample, dict) and fresh else None,
        }
        out.append(view)
    return out


def _actions(
    *,
    host_id: str,
    online: bool,
    checking: bool,
    renting: int,
    v: Any,
    update_available: bool,
    update_pending: bool,
    paused: bool,
    admitted: bool,
    lang: str,
    now: float,
) -> dict[str, dict]:
    from verification import (
        HOLD_ADMIN_REJECTED,
        HOLD_IDENTITY_MISMATCH,
        HOLD_JOB_FAILURES,
        VERIFICATION_THRESHOLDS,
    )

    labels = ACTION_LABELS[lang]
    hold = v.hold_reason if v is not None and v.hold_active(now) else ""
    used = host_events.count_since(host_id, "check.requested", now - 3600, source="owner")
    allowance = int(VERIFICATION_THRESHOLDS["owner_checks_per_hour"])
    check_reason = ""
    if not online:
        check_reason = "offline"
    elif checking:
        check_reason = "checking"
    elif hold in (HOLD_IDENTITY_MISMATCH, HOLD_ADMIN_REJECTED):
        check_reason = "held"
    elif renting and not (v is not None and _network_only(v)):
        # A full check loads every GPU for minutes; it waits for the rental.
        check_reason = "renting"
    elif used >= allowance:
        check_reason = "allowance"
    confirm = hold == HOLD_JOB_FAILURES
    update_reason = ""
    if not online:
        update_reason = "offline"
    elif update_pending:
        update_reason = "updating"
    elif not update_available:
        update_reason = "current"
    return {
        "check_again": {
            "allowed": not check_reason,
            "reason": check_reason,
            "label": labels["confirm_fixed" if confirm else "check_again"],
            "confirms_fix": confirm,
            "left_this_hour": max(0, allowance - used),
        },
        "update_agent": {
            "allowed": not update_reason,
            "reason": update_reason,
            "label": labels["update_agent"],
            "command": UPDATE_COMMAND,
        },
        "pause": {
            "allowed": admitted and not paused,
            "paused": paused,
            "label": labels["resume"] if paused else "",
        },
    }


def _network_only(v: Any) -> bool:
    from verification import retest_scope

    state = getattr(v.state, "value", None) or str(v.state)
    return state == "deverified" and retest_scope(v.checks) == "network"


def _readiness(
    *,
    online: bool,
    admitted: bool,
    paused: bool,
    issues: list[dict],
    lang: str,
) -> dict:
    blocking = [i for i in issues if i["severity"] == "blocking"]
    if not online:
        state = OFFLINE
    elif paused:
        state = PAUSED
    elif not admitted:
        state = SETTING_UP
    elif blocking:
        never = all(i["code"] == "never_verified" for i in blocking)
        state = SETTING_UP if never else ATTENTION
    elif any(i["code"] == "never_verified" for i in issues):
        state = SETTING_UP
    else:
        state = READY
    return {
        "state": state,
        "label": STATE_LABELS[lang][state],
        "ready": state == READY,
        "dot": "green" if state == READY else "amber" if state in (SETTING_UP, PAUSED) else "red",
    }


def host_views(host_ids: list[str], lang: str = "en", *, now: float | None = None) -> list[dict]:
    """The panel's model of each host, in the order given."""
    from db import pg_connection
    from verification import get_verification_engine, verification_freshness

    lang = lang_of(lang)
    current = now if now is not None else time.time()
    if not host_ids:
        return []
    window = freshness_window_sec()
    release = _agent_release()
    latest_version = str(release["version"]) if release else None
    latest_sha = str(release["files"]["worker_agent.py"]) if release else None
    with pg_connection() as conn:
        rows = _read(conn, host_ids)
        for host_id, row in rows.items():
            row["failures"] = _failures(conn, host_id, current - 7 * 86400)
    store = get_verification_engine().store
    out = []
    for host_id in host_ids:
        row = rows.get(host_id)
        if row is None:
            continue
        payload = _payload(row)
        last_seen = max(
            _epoch(row.get("observed_at")) or 0.0, _epoch(payload.get("last_seen")) or 0.0
        )
        online = row["status"] != "dead" and last_seen > 0 and current - last_seen <= window
        admitted = row.get("admission_state") == "admitted" or row.get("admitted_at") is not None
        paused = row["status"] == "draining"
        v = store.get_verification(host_id)
        issues = machine_conditions(host_id, lang, last_seen=last_seen, now=current)
        issues += verification_issues(v, lang, now=current)
        last_check_event = host_events.last_event(host_id, CHECK_KINDS)
        checking = bool(
            last_check_event
            and last_check_event["kind"] in ("check.requested", "check.started")
            and current - float(last_check_event["at"]) < CHECK_RUNNING_SEC
        )
        if checking:
            issues.insert(0, describe("checking", lang))
        else:
            stopped = _check_stopped_issue(last_check_event, lang, current)
            if stopped and all(i["code"] != stopped["code"] for i in issues):
                issues.insert(0, stopped)
        if not online:
            minutes = int((current - last_seen) // 60) if last_seen else 0
            facts = {"minutes": minutes} if minutes else {"minutes": _GENERIC_MINUTES[lang]}
            issues.insert(0, describe("offline", lang, **facts))
            cause = _offline_cause(host_id, last_seen, lang)
            if cause:
                # The worker may have said it before it stopped: one card, the cause.
                issues = [i for i in issues if i["code"] != cause["code"]]
                issues.insert(0, cause)
        if paused:
            issues.insert(0, describe("paused", lang))
        if not admitted and row["status"] != "dead":
            reasons = payload.get("admission_details", {}).get("rejection_reasons") or []
            if reasons:
                issues.insert(0, describe("not_admitted", lang, details="; ".join(reasons)))
        version = str(payload.get("agent_version") or "") or None
        sha = str(payload.get("agent_sha256") or "")
        update_available = bool(latest_sha and sha and sha != latest_sha)
        rollout = row["rollout"]
        # A failed rollout stops counting once the machine runs the release it
        # was sent, or the newest one (updated by hand with the installer).
        rollout_failed = bool(
            rollout
            and rollout["status"] in ("not_applied", "rollback_requested")
            and not (sha and sha in (str(rollout.get("target_sha") or ""), latest_sha or ""))
        )
        if rollout_failed:
            issues.append(
                describe(
                    "upgrade_failed",
                    lang,
                    latest=latest_version or "",
                    version=version or "",
                    details=str(rollout.get("error") or rollout["status"]).replace("_", " "),
                )
            )
        elif update_available and not row["update_pending"]:
            issues.append(
                describe(
                    "agent_update_available", lang, version=version or "?", latest=latest_version
                )
            )
        readiness = _readiness(
            online=online, admitted=admitted, paused=paused, issues=issues, lang=lang
        )
        state = (getattr(v.state, "value", None) or str(v.state)) if v is not None else "unverified"
        network = network_figures(v.checks if v is not None else None)
        host_tele = row["telemetry"].get("")
        live = (host_tele or {}).get("sample") if host_tele else None
        if network is not None:
            fresh = host_tele and current - float(host_tele.get("received_at") or 0) < 60
            network["live_rx_mbps"] = (live or {}).get("net_rx_mbps") if fresh else None
            network["live_tx_mbps"] = (live or {}).get("net_tx_mbps") if fresh else None
        gpus = _gpu_views(row, online, readiness["ready"], lang, current)
        out.append(
            {
                "host_id": host_id,
                "name": str(payload.get("hostname") or host_id),
                "gpu_model": str(payload.get("gpu_model") or ""),
                "status": row["status"],
                "version": row.get("version"),
                "online": online,
                "last_seen_at": last_seen or None,
                "admitted": admitted,
                "paused": paused,
                "readiness": readiness,
                "issues": issues,
                "gpus": gpus,
                "gpus_online": sum(1 for g in gpus if g["state"] != "offline"),
                "gpus_renting": sum(1 for g in gpus if g["state"] == "renting"),
                "network": network,
                "agent": {
                    "version": version,
                    "latest": latest_version,
                    "update_available": update_available,
                    "update_pending": bool(row["update_pending"]),
                    "last_update": (
                        {
                            "status": rollout["status"],
                            "error": rollout.get("error"),
                            "at": _epoch(rollout.get("completed_at") or rollout.get("enqueued_at")),
                        }
                        if rollout
                        else None
                    ),
                    "update_command": UPDATE_COMMAND,
                    "install_command": INSTALL_COMMAND,
                },
                "verification": {
                    "state": state,
                    "freshness": (
                        verification_freshness(state, v.last_check_at, v.next_check_at, now=current)
                        if v is not None
                        else "unverified"
                    ),
                    "score": v.overall_score if v is not None else None,
                    "last_check_at": v.last_check_at if v is not None else None,
                    "next_check_at": v.next_check_at if v is not None else None,
                    "checking": checking,
                    "hold": (
                        {"reason": v.hold_reason, "until": v.hold_until}
                        if v is not None and v.hold_active(current)
                        else None
                    ),
                    "layers": layer_views(v.checks if v is not None else None, lang),
                },
                "failures": [
                    {
                        "job_id": f["job_id"],
                        "at": _epoch(f["failed_at"]),
                        "reason": host_events.clean_text(f["reason"], 300),
                    }
                    for f in row["failures"]
                ],
                "actions": _actions(
                    host_id=host_id,
                    online=online,
                    checking=checking,
                    renting=sum(1 for g in gpus if g["state"] == "renting"),
                    v=v,
                    update_available=update_available,
                    update_pending=bool(row["update_pending"]),
                    paused=paused,
                    admitted=admitted,
                    lang=lang,
                    now=current,
                ),
            }
        )
    return out


#: Reasons a line carries as a code rather than words (the refused key's, a
#: deferred check's): their words on the panel, or None when the issue's own
#: copy already says it. Any other reason is the worker's own words, shown as is.
_REASON_WORDS: dict[str, dict[str, str | None]] = {
    "en": {
        "unknown_key": "Xcelsior does not know this key: it was deleted, replaced or has expired.",
        "not_allowed": "The key works, but its account cannot manage this machine.",
        "renting": None,
        "outside_use": None,
        "not_reported": None,
        "refused": None,
    },
    "fr": {
        "unknown_key": "Xcelsior ne connaît pas cette clé : elle a été supprimée, remplacée ou a expiré.",
        "not_allowed": "La clé fonctionne, mais son compte ne peut pas gérer cette machine.",
        "renting": None,
        "outside_use": None,
        "not_reported": None,
        "refused": None,
    },
}


def _event_facts(event: Mapping[str, Any], lang: str = "en") -> dict[str, Any]:
    """The facts a log line carries for its issue's copy and rows."""
    data = event.get("data") or {}
    facts: dict[str, Any] = {}
    reason = data.get("reason")
    if reason:
        words = _REASON_WORDS[lang_of(lang)]
        if reason not in words:
            facts["details"] = host_events.clean_text(reason, 300)
        elif words[reason]:
            facts["details"] = words[reason]
    elif data.get("error"):
        facts["details"] = host_events.clean_text(data["error"], 300)
    return facts


def event_issue(event: Mapping[str, Any], lang: str = "en") -> dict | None:
    """A log line's issue, with the facts the line carries, so its copy has no holes."""
    from host_issues import GENERIC_FACTS
    from verification import VERIFICATION_THRESHOLDS

    code = str(event.get("issue_code") or "")
    if not code:
        return None
    lang = lang_of(lang)
    data = event.get("data") or {}
    facts: dict[str, Any] = dict(GENERIC_FACTS[lang])
    facts["count"] = data.get("threshold") or VERIFICATION_THRESHOLDS["job_failure_threshold"]
    seen, at = data.get("last_seen_at"), event.get("at")
    if isinstance(seen, (int, float)) and isinstance(at, (int, float)) and at > seen:
        facts["minutes"] = max(1, int((at - seen) // 60))
    if data.get("layer"):
        facts["layer_code"] = str(data["layer"])
    if data.get("measured"):
        facts["measured"] = host_events.clean_text(data["measured"], 300)
    facts.update(_event_facts(event, lang))
    facts.update(_machine_facts(code, data, lang))
    try:
        return describe(code, lang, **facts)
    except KeyError:
        return None


def _check_stopped_issue(event: Mapping[str, Any] | None, lang: str, now: float) -> dict | None:
    """The worker's own word on a check that did not run, while it is the newest."""
    if not event or event["kind"] not in ("check.deferred", "check.finished"):
        return None
    code = str(event.get("issue_code") or "")
    if not code or now - float(event["at"]) > CHECK_STOPPED_SHOWN_SEC:
        return None
    try:
        return describe(code, lang, **_event_facts(event, lang))
    except KeyError:
        return None


#: A machine whose key is refused tries again every few seconds; its log hears
#: about it once per this long.
REFUSED_KEY_SAY_EVERY_SEC = 3600
_REFUSED_SAID: dict[str, float] = {}
_REFUSED_SAID_MAX = 4096


def note_refused_key(host_id: str, status: int, *, now: float | None = None) -> bool:
    """Tell a known machine's owner that the server refused its key. Never raises.

    Called by the heartbeat route only for a key the machine's own account
    holds that may not manage it (a 403: a key without ``hosts:write``). A key
    Xcelsior does not know names no account, and the heartbeat's host_id is the
    caller's choice, so neither is written (security review of #172). The line
    is the server's words, and it shows only while the machine is offline (see
    :func:`_offline_cause`), where it is the likeliest reason.
    """
    host = str(host_id or "").strip()
    if not host:
        return False
    current = now if now is not None else time.time()
    if current - _REFUSED_SAID.get(host, float("-inf")) < REFUSED_KEY_SAY_EVERY_SEC:
        return False
    if len(_REFUSED_SAID) >= _REFUSED_SAID_MAX:
        _REFUSED_SAID.clear()
    _REFUSED_SAID[host] = current
    try:
        from control_plane.db import control_plane_transaction

        with control_plane_transaction() as conn:
            known = conn.execute("SELECT 1 FROM hosts WHERE host_id = %s", (host,)).fetchone()
        if known is None:
            return False
        since = current - REFUSED_KEY_SAY_EVERY_SEC
        if host_events.count_since(host, "credentials.refused", since):
            return False
    except Exception:
        log.warning("refused key for %s was not noted", host, exc_info=True)
        return False
    reason = "not_allowed" if status == 403 else "unknown_key"
    return (
        host_events.record(
            host,
            "credentials.refused",
            (
                "The server refused this machine's key"
                + (": the key cannot manage this machine" if status == 403 else "")
                + ". Until it has a working key the machine cannot report in."
            ),
            level="error",
            issue_code="credentials_refused",
            data={"status": int(status), "reason": reason},
            at=current,
        )
        is not None
    )


def _offline_cause(host_id: str, last_seen: float, lang: str) -> dict | None:
    """Why the machine is offline, when the server (a refused key) or the worker (no GPU) said."""
    event = host_events.last_event(host_id, OFFLINE_CAUSE_KINDS)
    if not event or event["kind"] == "host.online":
        return None
    # The cause belongs to this silence: written around or after the last word.
    if last_seen and float(event["at"]) < last_seen - 300:
        return None
    code = str(event.get("issue_code") or "")
    facts = {**_event_facts(event, lang), **_machine_facts(code, event.get("data") or {}, lang)}
    try:
        return describe(code, lang, **facts)
    except KeyError:
        return None


def _machine_facts(code: str, data: Mapping[str, Any], lang: str) -> dict[str, Any]:
    """A machine condition's numbers, in the reader's language."""
    fr = lang == "fr"
    facts: dict[str, Any] = {}
    if code == "host_sleeps" and isinstance(data.get("minutes"), (int, float)):
        facts["minutes"] = max(1, int(data["minutes"]))
    elif code == "disk_low" and isinstance(data.get("free_gb"), (int, float)):
        free, total = _num(data["free_gb"], lang), data.get("total_gb")
        if isinstance(total, (int, float)):
            of = _num(total, lang)
            measured = f"{free} Go libres sur {of} Go" if fr else f"{free} GB free of {of} GB"
        else:
            measured = f"{free} Go libres" if fr else f"{free} GB free"
        path = host_events.clean_text(data.get("path") or "", 200)
        facts["measured"] = f"{measured} ({path})" if path else measured
        if isinstance(data.get("floor_gb"), (int, float)):
            floor = _num(data["floor_gb"], lang)
            facts["required"] = f"{floor} Go libres" if fr else f"{floor} GB free"
    elif code == "clock_skew" and isinstance(data.get("offset_sec"), (int, float)):
        offset = float(data["offset_sec"])
        seconds = int(round(abs(offset)))
        # offset_sec is Xcelsior's time minus the machine's: positive, the machine is behind.
        if fr:
            side = "de retard sur" if offset > 0 else "d'avance sur"
            facts["measured"] = f"{seconds} s {side} Xcelsior"
        else:
            side = "behind" if offset > 0 else "ahead of"
            facts["measured"] = f"{seconds} s {side} Xcelsior"
        if isinstance(data.get("limit_sec"), (int, float)):
            limit = int(data["limit_sec"])
            facts["required"] = f"{limit} s d'écart au plus" if fr else f"Within {limit} s"
    elif code == "docker_down" and data.get("error"):
        facts["details"] = host_events.clean_text(data["error"], 300)
    elif code == "driver_mismatch" and data.get("loaded") and data.get("installed"):
        loaded = host_events.clean_text(data["loaded"], 40)
        installed = host_events.clean_text(data["installed"], 40)
        facts["measured"] = (
            f"{loaded} chargé, {installed} installé"
            if fr
            else f"{loaded} loaded, {installed} installed"
        )
        facts["required"] = "La même version" if fr else "The same version"
    elif code in MACHINE_UNTIL_RESTART and isinstance(data.get("xid"), int):
        what = host_events.clean_text(data.get("words") or "", 120)
        gpu = host_events.clean_text(data.get("gpu_uuid") or "", 80)
        measured = f"Xid {data['xid']}" + (f" ({what})" if what else "")
        facts["measured"] = measured + (f", {gpu}" if gpu else "")
    return facts


def machine_conditions(
    host_id: str, lang: str = "en", *, last_seen: float, now: float
) -> list[dict]:
    """What the worker last said is wrong with the machine itself, worst first.

    A condition counts from the worker's newest word on it: its warning, until
    it says the condition ended, the warning goes stale, or the worker starts
    again (the new run repeats what still holds). A machine that went quiet is
    read as of its last word, so a laptop asleep overnight still shows why.
    """
    lang = lang_of(lang)
    reference = min(now, last_seen) if last_seen else now
    since = reference - max(
        MACHINE_STATE_FRESH_SEC, MACHINE_UNTIL_RESTART_SEC, *MACHINE_HAPPENINGS.values()
    )
    decided: dict[str, Mapping[str, Any] | None] = {}
    restarted = False
    #: The boots the worker started on after the lines still to read.
    boots: set[str] = set()
    for line in host_events.recent_events(host_id, MACHINE_KINDS, since):
        data = line.get("data") or {}
        if line["kind"] == "agent.started":
            restarted = True
            boots.add(str(data.get("boot_id") or ""))
            continue
        code = str(data.get("condition") or line.get("issue_code") or "")
        if code in decided:
            continue
        age = reference - float(line["at"])
        warned = line["kind"] == "machine.warning"
        if code in MACHINE_HAPPENINGS:
            decided[code] = line if warned and age <= MACHINE_HAPPENINGS[code] else None
        elif code in MACHINE_UNTIL_RESTART:
            # A worker started since on another boot, or on one it did not
            # name, means the machine restarted, which resets the GPU.
            boot = str(data.get("boot_id") or "")
            rebooted = any(not b or b != boot for b in boots)
            live = warned and not rebooted and age <= MACHINE_UNTIL_RESTART_SEC
            decided[code] = line if live else None
        elif code in MACHINE_STATES:
            live = warned and not restarted
            decided[code] = line if live and age <= MACHINE_STATE_FRESH_SEC else None
    issues = []
    for code in (*MACHINE_STATES, *MACHINE_UNTIL_RESTART, *MACHINE_HAPPENINGS):
        line = decided.get(code)
        if line is None:
            continue
        try:
            issues.append(
                describe(code, lang, **_machine_facts(code, line.get("data") or {}, lang))
            )
        except KeyError:
            continue
    return issues


def summary(views: list[dict]) -> dict:
    """The sidebar's numbers: GPUs online, and the worst problem, if any."""
    problems = [
        (v, i)
        for v in views
        for i in v["issues"]
        if i["severity"] in ("blocking", "warning") and i["code"] not in ("checking", "paused")
    ]
    worst = None
    if problems:
        # A machine that is offline earns nothing and holds no rental, so its
        # problem comes before one on a machine still reporting; within a
        # machine, its own list is already in order (a stop's cause first).
        order = {"blocking": 0, "warning": 1}
        view, issue = min(
            problems,
            key=lambda p: (
                order[p[1]["severity"]],
                bool(p[0]["online"]),
                p[0]["issues"].index(p[1]),
                p[0]["name"],
            ),
        )
        worst = {
            "host_id": view["host_id"],
            "name": view["name"],
            "code": issue["code"],
            "title": issue["title"],
            "fix_on": issue["fix_on"],
            "who": issue["who"],
        }
    return {
        "machines": len(views),
        "machines_ready": sum(1 for v in views if v["readiness"]["ready"]),
        "machines_online": sum(1 for v in views if v["online"]),
        "gpus": sum(len(v["gpus"]) for v in views),
        "gpus_online": sum(v["gpus_online"] for v in views),
        "gpus_ready": sum(len(v["gpus"]) for v in views if v["readiness"]["ready"]),
        "gpus_renting": sum(v["gpus_renting"] for v in views),
        "problems": len({(p[0]["host_id"], p[1]["code"]) for p in problems}),
        "worst": worst,
        "dot": (
            "red"
            if worst and worst["code"] != "agent_update_available"
            else "green" if any(v["readiness"]["ready"] for v in views) else "amber"
        ),
    }


def tips(lang: str = "en") -> list[str]:
    return list(TIPS[lang_of(lang)])
