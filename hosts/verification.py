# Xcelsior Host Verification & Deverification Lifecycle
#
# Host states: unverified → verifying → verified → deverified → verifying (loop)
#
# Seven checks, every one of which must PASS for a host to be verified
# (`VERIFICATION_CHECKS` is the list and `verification_check_count()` the count
# that public copy reads):
#   1. gpu_identity      — measured GPU model and board VRAM against the
#                          host's listing (two-sided, within 5%), and the GPU
#                          UUIDs / serials against the baseline recorded at the
#                          host's first full pass
#   2. cuda_readiness    — CUDA, driver and compute capability present
#   3. pcie_bandwidth    — measured host<->device copy rate
#   4. thermal_stability — peak temperature under the benchmark's load and,
#                          from xcelsior-bench, whether heat cost the GPU speed
#                          or a power fault slowed it in the sustained window
#   5. network_quality   — loss, jitter and throughput to the scheduler
#   6. allocatable_vram  — the largest single allocation that succeeds, against
#                          the VRAM CUDA can address (the listing less the
#                          driver's reservation)
#   7. security_posture  — runc, NVIDIA Container Toolkit, driver and Docker
#                          versions against their CVE minimums
#
# A check reads `pass`, `fail` or `unknown`. **Unknown is not a pass**: a
# temperature of 0 or none, a missing version, a missing GPU UUID, a missing
# measurement — each makes the check `unknown`, and an unknown check blocks
# `verified` exactly as a failure does. The one reading that is recorded as
# unavailable without blocking is the board serial: consumer cards do not expose
# one through NVML, so for them the GPU UUID is the identity, and the record says
# `serial: unavailable` rather than claiming a serial was checked.
#
# Deverification triggers:
#   - a failed or unknown check at (re-)verification
#   - GPU identity differs from the recorded baseline (holds until an admin
#     clears it)
#   - hardware fingerprint drift: driver, CUDA, model or VRAM changed since the
#     last check (re-verifies on the next passing check)
#   - repeated host-fault job failures inside the window (holds until the
#     host's owner confirms the fix; the check that follows decides)
#   - admin rejection (holds until an admin clears it)
#
# Asking again. A host that failed is asked again on a schedule that grows with
# its failures in a row (`retry_backoff_sec`), sooner when only its network
# test failed (`network_retry_backoff_sec`, and a network-only re-test reuses
# the day's GPU benchmark). Its owner can ask at any time from the host panel.
# Within one check, an agent from 2.6.5 measures a failing network test again
# before the server decides (`network_retry_attempts`), so one busy minute on
# a home connection no longer costs a host its verification.
#
# Freshness: a verified stamp is current until `next_check_at` plus
# `reverify_grace_sec`. Past that it reads `overdue` everywhere it is shown, and
# the placement gate treats an overdue host as not verified.

import hashlib
import json
import logging
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional

from host_metadata import normalize_gpu_model
from xcelsior_bench import (
    ALLOCATABLE_FAULT_RATIO,
    allocatable_baseline_gb,
    MIN_SUSTAINED_CLOCK_RETENTION,
    MIN_SUSTAINED_SECONDS,
    THROTTLE_FAULT_SHARE,
    clock_retention,
    sustained_too_short,
    thermal_fault,
)

log = logging.getLogger("xcelsior")


# ── Host Verification States ─────────────────────────────────────────


class HostVerificationState(str, Enum):
    UNVERIFIED = "unverified"
    VERIFYING = "verifying"
    VERIFIED = "verified"
    DEVERIFIED = "deverified"


#: What a verified stamp reads once it is past `next_check_at` plus the grace.
#: Not a stored state: it is computed at read time by `verification_freshness`.
OVERDUE = "overdue"

# Check outcomes. `passed` on a result is True only for CHECK_PASS.
CHECK_PASS = "pass"
CHECK_FAIL = "fail"
CHECK_UNKNOWN = "unknown"

#: Why a de-verified host stays de-verified when a later benchmark passes.
HOLD_IDENTITY_MISMATCH = "identity_mismatch"
HOLD_ADMIN_REJECTED = "admin_rejected"
HOLD_JOB_FAILURES = "job_failures"

#: Prefix on fingerprints that include the GPU UUIDs. A stored fingerprint
#: without it was computed before the agent sent any identity, so comparing the
#: two would report drift on every host the first time it upgrades.
FINGERPRINT_VERSION = "v2:"


# ── Benchmark / Verification Thresholds ──────────────────────────────

VERIFICATION_THRESHOLDS = {
    # Pinned host<->GPU copies, the mean of both directions, in GB/s. The bar
    # separates a real slot from a mining riser: PCIe 3.0 x8 measures about
    # 6 GB/s (most laptops, and either card of a desktop's x8/x8 split) and
    # passes; PCIe 3.0 x1/x2 links, a mining riser's, measure under 2 GB/s and
    # fail. The measured figure is on every host's evidence for renters who
    # need more.
    "min_pcie_bandwidth_gbps": 2.0,
    "max_gpu_temp_celsius": 90,  # Max peak GPU temp during the benchmark load
    # Share of xcelsior-bench's sustained window spent hardware-thermal or
    # power-fault throttled. The benchmark's own verdict uses the same number.
    "max_throttle_share_pct": THROTTLE_FAULT_SHARE * 100,
    # Thermal throttling past that share fails only when the median clock fell
    # under this share of the run's peak (xcelsior_bench.thermal_fault).
    "min_sustained_clock_retention_pct": MIN_SUSTAINED_CLOCK_RETENTION * 100,
    "max_vram_deviation_pct": 5.0,  # |measured - advertised| / advertised
    # Largest allocation vs the VRAM CUDA addresses (xcelsior_bench.allocatable_baseline_gb)
    "min_allocatable_vram_pct": ALLOCATABLE_FAULT_RATIO * 100,
    "min_cuda_compute_capability": 7.0,  # Minimum CUDA compute capability
    "max_network_loss_pct": 2.0,  # Max acceptable packet loss
    "max_network_jitter_ms": 50.0,  # Max acceptable jitter
    "min_network_throughput_mbps": 100.0,  # Min network throughput
    "job_failure_window_sec": 3600,  # Window for counting host-fault failures
    "job_failure_threshold": 3,  # Host-fault failures in window → deverify
    "reverify_interval_sec": 86400,  # Re-verify every 24 hours
    "reverify_grace_sec": 21600,  # Overdue 6 h after next_check_at
    # A host that failed is asked again after these waits, by failures in a
    # row (the last one repeats). It was a flat 30 minutes, read by an hourly
    # sweep, so a host waited up to 90 minutes whatever had gone wrong.
    "retry_backoff_sec": (300, 900, 1800, 3600),
    # Only the network test failed: a network-only re-test, sooner.
    "network_retry_backoff_sec": (120, 300, 900, 1800),
    # Within one check, a failing network test is measured this many times in
    # all, this far apart, before the server decides (agent 2.6.5 and later).
    "network_retry_attempts": 3,
    # The download test may run four times a minute per host (agent.py), so a
    # second measurement sooner than a minute after the first would be refused.
    "network_retry_wait_sec": 60,
    # How often an owner may ask for a check from the host panel.
    "owner_checks_per_hour": 6,
}

#: Component versions the security check requires the agent to report.
REQUIRED_VERSION_KEYS = ("runc", "nvidia_toolkit", "nvidia_driver", "docker")


@dataclass
class VerificationResult:
    """Result of a host verification check.

    `status` is the outcome (`pass`, `fail`, `unknown`); `passed` is kept for
    readers that predate it and is True only when `status` is `pass`.
    """

    check_name: str
    passed: bool
    expected: str = ""
    actual: str = ""
    details: str = ""
    timestamp: float = field(default_factory=time.time)
    status: str = ""
    #: The figures behind ``actual``, as numbers, for a check that has them
    #: (the network test's speed and loss), so a panel need not parse text.
    measured: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.status:
            self.status = CHECK_PASS if self.passed else CHECK_FAIL
        self.passed = self.status == CHECK_PASS

    def to_dict(self) -> dict:
        return asdict(self)


def _unknown(check_name: str, expected: str, actual: str, details: str = "") -> VerificationResult:
    return VerificationResult(
        check_name=check_name,
        passed=False,
        expected=expected,
        actual=actual,
        details=details,
        status=CHECK_UNKNOWN,
    )


def check_status(check: dict) -> str:
    """The outcome of a stored check, reading records written before `status`."""
    status = check.get("status")
    if status in (CHECK_PASS, CHECK_FAIL, CHECK_UNKNOWN):
        return status
    return CHECK_PASS if check.get("passed") else CHECK_FAIL


@dataclass
class HostVerification:
    """Complete verification record for a host."""

    verification_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    host_id: str = ""
    state: str = HostVerificationState.UNVERIFIED
    checks: list = field(default_factory=list)
    verified_at: Optional[float] = None
    deverified_at: Optional[float] = None
    deverify_reason: str = ""
    last_check_at: Optional[float] = None
    next_check_at: Optional[float] = None
    failure_count: int = 0
    gpu_fingerprint: str = ""  # SHA256 of GPU identity for drift detection
    overall_score: float = 0.0  # 0-100 verification score
    #: GPU UUIDs and serials accepted at the first fully passing verification.
    identity_baseline: dict = field(default_factory=dict)
    #: Non-empty while a de-verified host must stay de-verified.
    hold_reason: str = ""
    #: When the hold lapses; None with a hold_reason means until it is cleared
    #: (by an admin, or for a job-failure hold by the owner confirming the fix).
    hold_until: Optional[float] = None
    #: Not stored. Set when the server asks the agent to measure the network
    #: again before it decides: ``{"check", "after_sec", "attempt", "of"}``.
    retry: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def hold_active(self, now: Optional[float] = None) -> bool:
        if not self.hold_reason:
            return False
        if self.hold_until is None:
            return True
        return (now if now is not None else time.time()) < float(self.hold_until)


# ── Freshness ────────────────────────────────────────────────────────


def verification_freshness(
    state: Any,
    last_check_at: Any = None,
    next_check_at: Any = None,
    *,
    now: Optional[float] = None,
) -> str:
    """`verified`, `overdue`, or the stored state — the one rule for a stamp's age.

    A stored `verified` means "passed when last checked". It is current until
    `next_check_at` plus `reverify_grace_sec`; after that it is `overdue`, which
    the placement gate, the trust page, the host page and the MCP tools all read
    from here. A verified row with no schedule falls back to `last_check_at` plus
    the interval, and with neither it is overdue: an unstamped host is neither
    trusted nor ignored.
    """
    s = str(getattr(state, "value", state) or "").strip().lower()
    if s != HostVerificationState.VERIFIED.value:
        return s or HostVerificationState.UNVERIFIED.value
    due: Optional[float] = None
    try:
        if next_check_at is not None:
            due = float(next_check_at)
        elif last_check_at is not None:
            due = float(last_check_at) + float(VERIFICATION_THRESHOLDS["reverify_interval_sec"])
    except (TypeError, ValueError):
        due = None
    if due is None:
        return OVERDUE
    current = now if now is not None else time.time()
    grace = float(VERIFICATION_THRESHOLDS["reverify_grace_sec"])
    return HostVerificationState.VERIFIED.value if current <= due + grace else OVERDUE


def overdue_after(last_check_at: Any = None, next_check_at: Any = None) -> Optional[float]:
    """The moment a verified stamp becomes overdue, or None when it has no schedule."""
    try:
        if next_check_at is not None:
            due = float(next_check_at)
        elif last_check_at is not None:
            due = float(last_check_at) + float(VERIFICATION_THRESHOLDS["reverify_interval_sec"])
        else:
            return None
    except (TypeError, ValueError):
        return None
    return due + float(VERIFICATION_THRESHOLDS["reverify_grace_sec"])


# ── GPU identity ──────────────────────────────────────────────────────


def reported_identity(report: dict) -> dict:
    """The GPU identity a report carries: sorted UUIDs and serials, and their status.

    The agent sends `gpu_identities` (one entry per GPU). A report from an agent
    that predates it may carry a top-level `gpu_uuid` / `serial` for GPU 0, or
    nothing. A serial equal to a UUID is not a serial: an older NVML helper fell
    back to the UUID when the board serial was unavailable.
    """
    entries = report.get("gpu_identities")
    if not isinstance(entries, list) or not entries:
        entries = [{"gpu_uuid": report.get("gpu_uuid"), "serial": report.get("serial")}]
    uuids: list[str] = []
    serials: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        gpu_uuid = str(entry.get("gpu_uuid") or entry.get("uuid") or "").strip()
        serial = str(entry.get("serial") or "").strip()
        if serial.upper() in ("[N/A]", "N/A", "NONE", "0") or serial.startswith("GPU-"):
            serial = ""
        if gpu_uuid:
            uuids.append(gpu_uuid)
        if serial:
            serials.append(serial)
    uuids.sort()
    serials.sort()
    if not serials:
        serial_status = "unavailable"
    elif len(serials) == len(uuids):
        serial_status = "ok"
    else:
        serial_status = "partial"
    return {"gpu_uuids": uuids, "serials": serials, "serial_status": serial_status}


def identity_mismatch(baseline: dict, identity: dict) -> str:
    """Why `identity` differs from `baseline`, or "" when it matches.

    UUIDs always compare. Serials compare only when both sides have them: a
    card that exposes no serial cannot be held to one, and a serial appearing
    where none was readable is not evidence of a different card when the UUIDs
    agree.
    """
    base_uuids = list(baseline.get("gpu_uuids") or [])
    if not base_uuids:
        return ""
    now_uuids = list(identity.get("gpu_uuids") or [])
    if sorted(base_uuids) != sorted(now_uuids):
        return f"GPU UUIDs changed: baseline {sorted(base_uuids)}, reported {sorted(now_uuids)}"
    base_serials = sorted(baseline.get("serials") or [])
    now_serials = sorted(identity.get("serials") or [])
    if base_serials and now_serials and base_serials != now_serials:
        return f"GPU serials changed: baseline {base_serials}, reported {now_serials}"
    return ""


# ── Verification Checks ──────────────────────────────────────────────
# Each check takes a host_report dict (the agent's measurements, plus the
# `advertised_*` fields the engine reads from the host's listing) and returns a
# VerificationResult.


def _num(report: dict, key: str) -> Optional[float]:
    raw = report.get(key)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _canonical_model(model: str) -> str:
    return normalize_gpu_model(model).lower().replace(" ", "")


#: A CPU model string as a host may publish it: letters, digits, spaces and the
#: punctuation real model names use. Anything else is not shown.
_CPU_MODEL_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -._/@(),+"
)


def system_specs(raw: Any) -> dict:
    """The machine's CPU, memory and Docker disk from a verification report, checked.

    Agent 2.5.2 reads them on the host (``worker_agent.collect_system_specs``).
    A profile shows them publicly, so only these keys, in range, are kept; a
    missing or implausible value is left out rather than repaired.
    """
    if not isinstance(raw, dict):
        return {}

    def whole(value: Any, top: int) -> Optional[int]:
        return value if type(value) is int and 0 < value <= top else None

    def size(value: Any, top: float) -> Optional[float]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return round(float(value), 1) if 0 < value <= top else None

    out: dict = {}
    model = raw.get("cpu_model")
    if isinstance(model, str):
        model = " ".join(model.split())
        if 0 < len(model) <= 96 and set(model) <= _CPU_MODEL_CHARS:
            out["cpu_model"] = model
    for key, top in (("cpu_cores", 4096), ("cpu_threads", 8192)):
        value = whole(raw.get(key), top)
        if value is not None:
            out[key] = value
    ram = size(raw.get("ram_gb"), 1 << 20)
    if ram is not None:
        out["ram_gb"] = ram
    disk = raw.get("disk")
    if isinstance(disk, dict):
        total = size(disk.get("total_gb"), 1 << 24)
        free = disk.get("free_gb")
        free = (
            round(float(free), 1)
            if total is not None
            and isinstance(free, (int, float))
            and not isinstance(free, bool)
            and 0 <= free <= total
            else None
        )
        if total is not None:
            out["disk"] = {"total_gb": total, "free_gb": free}
    return out


def check_gpu_identity(report: dict) -> VerificationResult:
    """Measured model and VRAM against the listing; the GPU UUID must be present.

    "Advertised" is what the host's listing says (`advertised_gpu_model`,
    `advertised_vram_gb`), filled in by `VerificationEngine` from the hosts table
    and the host's available offers. It is never the agent's own reading: the
    old check compared the agent's NVML name with PyTorch on the same machine,
    which proves nothing about what a renter was sold.

    VRAM is two-sided: over-reporting is as wrong as under-reporting. The
    measurement is the board's memory (``board_vram_gb``, nvidia-smi's
    ``memory.total``), the reading the listing itself is made from. CUDA's
    total (``total_vram_gb``) is that less the driver's reservation, so
    comparing it with the listing failed a genuine 6 GB card by 6.7 %; it is
    used only for an agent that does not send the board reading.

    The UUID baseline comparison happens in the engine, which has the stored
    record; here a missing UUID makes the check `unknown`.
    """
    advertised_model = str(report.get("advertised_gpu_model") or "")
    measured_model = str(report.get("gpu_model") or "")
    advertised_vram = _num(report, "advertised_vram_gb")
    cuda_vram = _num(report, "total_vram_gb")
    measured_vram = _num(report, "board_vram_gb") or cuda_vram
    identity = reported_identity(report)
    max_dev = float(VERIFICATION_THRESHOLDS["max_vram_deviation_pct"])

    expected = (
        f"{advertised_model or '?'} / {advertised_vram if advertised_vram else '?'}GB (listing)"
    )
    actual = f"{measured_model or '?'} / {measured_vram if measured_vram else '?'}GB"
    serial_detail = (
        f"serial: {identity['serial_status']}"
        if identity["serial_status"] != "ok"
        else f"serial: {', '.join(s[:16] for s in identity['serials'])}"
    )
    uuid_detail = (
        f"UUID: {', '.join(identity['gpu_uuids'])}" if identity["gpu_uuids"] else "UUID: missing"
    )

    if not advertised_model or not advertised_vram:
        return _unknown(
            "gpu_identity",
            expected,
            actual,
            f"no listing to compare against; {uuid_detail}; {serial_detail}",
        )
    if not measured_model or not measured_vram:
        return _unknown(
            "gpu_identity", expected, actual, f"measurement missing; {uuid_detail}; {serial_detail}"
        )

    model_match = _canonical_model(advertised_model) == _canonical_model(measured_model)
    deviation = abs(measured_vram - advertised_vram) / advertised_vram * 100
    vram_ok = deviation <= max_dev
    problems = []
    if not model_match:
        problems.append(f"model {measured_model!r} is not the listed {advertised_model!r}")
    if not vram_ok:
        problems.append(f"VRAM differs from the listing by {deviation:.1f}% (max {max_dev:g}%)")
    for offer in report.get("advertised_offers") or []:
        offer_model = str(offer.get("gpu_model") or "")
        offer_vram = _num(offer, "vram_gb")
        if offer_model and _canonical_model(offer_model) != _canonical_model(measured_model):
            problems.append(f"offer {offer.get('offer_id')} lists {offer_model!r}")
        if offer_vram and abs(measured_vram - offer_vram) / offer_vram * 100 > max_dev:
            problems.append(f"offer {offer.get('offer_id')} lists {offer_vram:g}GB")
    count = _num(report, "advertised_gpu_count")
    if count and report.get("gpu_identities") and len(identity["gpu_uuids"]) != int(count):
        problems.append(f"{len(identity['gpu_uuids'])} GPUs reported, {int(count)} listed")

    cuda_detail = (
        f"; CUDA addresses {cuda_vram:g}GB" if cuda_vram and cuda_vram != measured_vram else ""
    )
    details = f"VRAM deviation {deviation:.1f}%{cuda_detail}; {uuid_detail}; {serial_detail}"
    if problems:
        return VerificationResult(
            check_name="gpu_identity",
            passed=False,
            expected=expected,
            actual=actual,
            details="; ".join(problems) + f" ({details})",
            status=CHECK_FAIL,
        )
    if not identity["gpu_uuids"]:
        return _unknown(
            "gpu_identity",
            expected,
            actual,
            f"model and VRAM match the listing but the agent sent no GPU UUID; {details}",
        )
    return VerificationResult(
        check_name="gpu_identity",
        passed=True,
        expected=expected,
        actual=actual,
        details=details,
    )


def check_cuda_readiness(report: dict) -> VerificationResult:
    """Verify CUDA and driver are functional."""
    cuda_version = str(report.get("cuda_version") or "")
    driver_version = str(report.get("driver_version") or "")
    compute_capability = _num(report, "compute_capability")
    min_cc = VERIFICATION_THRESHOLDS["min_cuda_compute_capability"]
    expected = f"CUDA present, compute capability >= {min_cc}"
    actual = f"CUDA {cuda_version or '?'}, driver {driver_version or '?'}, CC {compute_capability}"

    if not cuda_version or not driver_version or compute_capability is None:
        return _unknown("cuda_readiness", expected, actual, "CUDA, driver or CC not reported")
    return VerificationResult(
        check_name="cuda_readiness",
        passed=compute_capability >= min_cc,
        expected=expected,
        actual=actual,
    )


def check_pcie_bandwidth(report: dict) -> VerificationResult:
    """Host<->GPU bandwidth at or above ``min_pcie_bandwidth_gbps``, on every card.

    The floor rules out riser links, not lane counts: an absolute 8 GB/s failed
    every PCIe 3.0 x8 card, the link most laptops and dual-GPU desktops give.
    A report that benched every card (agent 2.5.2, ``benches``) is held to its
    slowest card, and a card with no PCIe figure leaves the check unknown: a
    riser on any one card is a riser a renter can be given.
    """
    bandwidth = _num(report, "pcie_bandwidth_gbps")
    threshold = VERIFICATION_THRESHOLDS["min_pcie_bandwidth_gbps"]
    if not bandwidth:
        return _unknown(
            "pcie_bandwidth",
            f">= {threshold} GB/s",
            "not measured",
            str(report.get("pcie_error") or "no PCIe measurement in the report"),
        )
    actual = f"{bandwidth:.2f} GB/s"
    others = other_card_runs(report)
    if others:
        unmeasured = [u for u, run in others if not _num(run, "pcie_bandwidth_gbps")]
        if unmeasured:
            return _unknown(
                "pcie_bandwidth",
                f">= {threshold} GB/s on every GPU",
                f"{actual} on the first GPU; not measured on {', '.join(unmeasured)}",
                "a GPU's benchmark has no PCIe measurement",
            )
        bench = report.get("bench")
        first_uuid = str(bench.get("gpu_uuid") or "") if isinstance(bench, dict) else ""
        slowest_uuid, bandwidth = min(
            [
                (first_uuid or "the first GPU", bandwidth),
                *((u, float(_num(run, "pcie_bandwidth_gbps") or 0)) for u, run in others),
            ],
            key=lambda pair: pair[1],
        )
        actual = f"{bandwidth:.2f} GB/s on {slowest_uuid}, the slowest of {len(others) + 1} GPUs"
    return VerificationResult(
        check_name="pcie_bandwidth",
        passed=bandwidth >= threshold,
        expected=f">= {threshold} GB/s" + (" on every GPU" if others else ""),
        actual=actual,
    )


def other_card_runs(report: dict) -> list[tuple[str, dict]]:
    """``(gpu_uuid, run)`` for every card's run in ``benches`` but the one the flat fields describe.

    Agent 2.5.2 benches every card at once and sends each run; the report's flat
    fields are the first card's, as before. One run per UUID.
    """
    bench = report.get("bench")
    seen = {str(bench.get("gpu_uuid") or "")} if isinstance(bench, dict) else set()
    out: list[tuple[str, dict]] = []
    for run in report.get("benches") or []:
        gpu_uuid = str(run.get("gpu_uuid") or "") if isinstance(run, dict) else ""
        if not gpu_uuid.startswith("GPU-") or gpu_uuid in seen:
            continue
        seen.add(gpu_uuid)
        out.append((gpu_uuid, run))
    return out


def failed_under_load(report: dict) -> list[dict]:
    """The cards whose benchmark failed while every card was under load, with the reason.

    A process that died, or a sustained phase that stopped (a GPU lost under
    load, a power supply that cannot feed every card at once). The agent does
    not retry such a card or re-run it alone, so the finding stands.
    """
    out = []
    for entry in report.get("bench_failed") or []:
        gpu_uuid = str(entry.get("gpu_uuid") or "") if isinstance(entry, dict) else ""
        if gpu_uuid.startswith("GPU-"):
            reason = " ".join(str(entry.get("reason") or "no reason given").split())
            out.append({"gpu_uuid": gpu_uuid[:80], "reason": reason[:300]})
    return out


def sustained_load(report: dict) -> dict | None:
    """The xcelsior-bench sustained-load summary in a report, if the agent ran it."""
    bench = report.get("bench")
    sustained = bench.get("sustained") if isinstance(bench, dict) else None
    return sustained if isinstance(sustained, dict) else None


def check_thermal_stability(report: dict) -> VerificationResult:
    """Peak GPU temperature under load, and throttling in the sustained window, on every card.

    A reading of 0 or none is a sensor that did not answer, not a cool GPU. A
    report from xcelsior-bench also carries the sustained-load phase, judged
    with the benchmark's own rule: heat that cost the GPU speed fails
    (:func:`xcelsior_bench.thermal_fault`; a GPU holding its own temperature
    target at speed passes), as does more than ``max_throttle_share_pct`` of
    power-fault throttling. A sustained phase with no throttle samples, or
    shorter than ``MIN_SUSTAINED_SECONDS``, is unknown. A report from an agent
    older than the benchmark has no sustained phase and is judged on its peak
    temperature alone.

    Agent 2.5.2 loads every card at once and sends each card's run: each is
    judged by the same rule, a fail on any card fails the check, and a card
    whose benchmark failed under that load (:func:`failed_under_load`) fails
    it with the reason.
    """
    failed = failed_under_load(report)
    loaded = report.get("concurrent_gpus")
    together = (
        f" with {loaded} GPUs under load at once" if type(loaded) is int and loaded > 1 else ""
    )
    if failed:
        return VerificationResult(
            check_name="thermal_stability",
            passed=False,
            expected="every GPU's benchmark completes under full load",
            actual="; ".join(f"{f['gpu_uuid']}: {f['reason']}" for f in failed) + together,
            details="a GPU's benchmark failed while every GPU on the host was loaded",
            measured={"failed_under_load": len(failed)},
        )
    first = _thermal_one(report)
    others = [
        (gpu_uuid, _thermal_one(_card_report(run))) for gpu_uuid, run in other_card_runs(report)
    ]
    if not others:
        return first
    bench = report.get("bench")
    first_uuid = str(bench.get("gpu_uuid") or "") if isinstance(bench, dict) else ""
    judged = [(first_uuid or "first GPU", first), *others]
    statuses = {result.status for _, result in judged}
    status = (
        CHECK_FAIL
        if CHECK_FAIL in statuses
        else CHECK_UNKNOWN if CHECK_UNKNOWN in statuses else CHECK_PASS
    )
    figures = [result.measured for _, result in judged if result.measured]
    measured: dict = {}
    if figures:
        measured = {
            "peak_c": max(float(f.get("peak_c") or 0) for f in figures),
            "too_hot": any(f.get("too_hot") for f in figures),
            "heat_fault": any(f.get("heat_fault") for f in figures),
            "power_fault_share": max(float(f.get("power_fault_share") or 0) for f in figures),
        }
    return VerificationResult(
        check_name="thermal_stability",
        passed=status == CHECK_PASS,
        expected=first.expected,
        actual="; ".join(f"{label}: {result.actual}" for label, result in judged) + together,
        details="; ".join(
            f"{label}: {result.details}" for label, result in judged if result.details
        ),
        status=status,
        measured=measured,
    )


def _card_report(run: dict) -> dict:
    """One card's run laid out as the flat fields the thermal rule reads (see the agent)."""
    raw_sustained, raw_errors = run.get("sustained"), run.get("errors")
    sustained: dict = raw_sustained if isinstance(raw_sustained, dict) else {}
    errors: dict = raw_errors if isinstance(raw_errors, dict) else {}
    peak = sustained.get("temp_peak_c")
    return {
        "gpu_temp_celsius": peak,
        "gpu_temp_samples": sustained.get("samples", 0) if peak else 0,
        "thermal_error": errors.get("sustained"),
        "bench": run,
    }


def _thermal_one(report: dict) -> VerificationResult:
    """The thermal rule for the one card a report's flat fields describe."""
    gpu_temp = _num(report, "gpu_temp_celsius")
    max_temp = VERIFICATION_THRESHOLDS["max_gpu_temp_celsius"]
    if not gpu_temp or gpu_temp <= 0 or report.get("gpu_temp_samples") == 0:
        return _unknown(
            "thermal_stability",
            f"<= {max_temp}°C",
            "no reading",
            str(report.get("thermal_error") or "temperature sensor returned no reading"),
        )
    sustained = sustained_load(report)
    if sustained is None:
        return VerificationResult(
            check_name="thermal_stability",
            passed=gpu_temp <= max_temp,
            expected=f"<= {max_temp}°C",
            actual=f"{gpu_temp}°C",
            measured={"peak_c": gpu_temp, "too_hot": gpu_temp > max_temp},
        )
    limit = float(VERIFICATION_THRESHOLDS["max_throttle_share_pct"])
    keep = float(VERIFICATION_THRESHOLDS["min_sustained_clock_retention_pct"])
    expected = (
        f"<= {max_temp}°C; heat never costs more than {100 - keep:g}% of the peak clock, "
        f"hardware thermal or power faults <= {limit:g}% of the sustained window"
    )
    thermal = sustained.get("thermal_throttle_share")
    power = sustained.get("power_fault_share")
    if thermal is None:
        return _unknown(
            "thermal_stability",
            expected,
            f"{gpu_temp}°C peak, no throttle samples",
            "the sustained-load phase took no throttle readings",
        )
    power = float(power or 0)
    passed = gpu_temp <= max_temp and not thermal_fault(sustained) and power * 100 <= limit
    retention = clock_retention(sustained)
    kept = f", median clock {retention * 100:.0f}% of peak" if retention is not None else ""
    actual = (
        f"{gpu_temp}°C peak; thermal throttling {thermal * 100:.1f}%{kept}, "
        f"power faults {power * 100:.1f}% of {sustained.get('duration_s', '?')}s"
    )
    # What failed it, for the panel: heat, or power (hosts/host_health.thermal_cause).
    figures = {
        "peak_c": gpu_temp,
        "too_hot": gpu_temp > max_temp,
        "heat_fault": bool(thermal_fault(sustained)),
        "power_fault_share": power,  # the benchmark's own share, already rounded
    }
    # A fault seen in a short run is still a fault; a clean short run proves nothing.
    if passed and sustained_too_short(sustained):
        return _unknown(
            "thermal_stability",
            f"{expected}, over at least {MIN_SUSTAINED_SECONDS}s",
            actual,
            f"the sustained-load phase ran {sustained.get('duration_s', '?')}s with "
            f"{sustained.get('samples', 0)} samples; it needs {MIN_SUSTAINED_SECONDS}s",
        )
    return VerificationResult(
        check_name="thermal_stability",
        passed=passed,
        expected=expected,
        actual=actual,
        measured=figures,
    )


def check_network_quality(report: dict) -> VerificationResult:
    """Verify network meets quality thresholds."""
    loss = _num(report, "packet_loss_pct")
    jitter = _num(report, "jitter_ms")
    throughput = _num(report, "throughput_mbps")
    expected = (
        f"loss <= {VERIFICATION_THRESHOLDS['max_network_loss_pct']}%, "
        f"jitter <= {VERIFICATION_THRESHOLDS['max_network_jitter_ms']}ms, "
        f"throughput >= {VERIFICATION_THRESHOLDS['min_network_throughput_mbps']} Mbps"
    )
    if loss is None or jitter is None or throughput is None:
        return _unknown("network_quality", expected, "not measured", "network benchmark missing")

    loss_ok = loss <= VERIFICATION_THRESHOLDS["max_network_loss_pct"]
    jitter_ok = jitter <= VERIFICATION_THRESHOLDS["max_network_jitter_ms"]
    throughput_ok = throughput >= VERIFICATION_THRESHOLDS["min_network_throughput_mbps"]
    latency = _num(report, "latency_avg_ms")
    attempt = _network_attempt(report)

    return VerificationResult(
        check_name="network_quality",
        passed=loss_ok and jitter_ok and throughput_ok,
        expected=expected,
        actual=f"loss={loss}%, jitter={jitter}ms, throughput={throughput} Mbps",
        details=f"measurement {attempt} of this check" if attempt > 1 else "",
        measured={
            "packet_loss_pct": loss,
            "jitter_ms": jitter,
            "throughput_mbps": throughput,
            "latency_avg_ms": latency,
            "max_packet_loss_pct": VERIFICATION_THRESHOLDS["max_network_loss_pct"],
            "max_jitter_ms": VERIFICATION_THRESHOLDS["max_network_jitter_ms"],
            "min_throughput_mbps": VERIFICATION_THRESHOLDS["min_network_throughput_mbps"],
            "attempt": attempt,
            **_network_reading_errors(report),
        },
    )


#: Why a part of the network test got no reading (agent 2.6.6), as the agent
#: words it. Anything else is dropped: the panel turns these into causes.
_PING_ERRORS = frozenset({"missing", "timeout", "no_reply", "failed"})
_DOWNLOAD_ERRORS = frozenset({"rate_limited", "refused", "timeout", "incomplete", "unreachable"})


def _network_reading_errors(report: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    ping = report.get("ping_error")
    if isinstance(ping, str) and ping in _PING_ERRORS:
        out["ping_error"] = ping
    download = report.get("throughput_error")
    if isinstance(download, str) and (
        download in _DOWNLOAD_ERRORS or re.fullmatch(r"http_[1-5]\d\d", download)
    ):
        out["throughput_error"] = download
    return out


def _network_attempt(report: dict) -> int:
    """Which measurement of the network this report carries (1 for an older agent)."""
    retry = report.get("network_retry")
    attempt = retry.get("attempt") if isinstance(retry, dict) else None
    return attempt if type(attempt) is int and 1 <= attempt <= 10 else 1


def network_retry_supported(report: dict) -> bool:
    """Whether the agent can measure the network again when the server asks (2.6.5+)."""
    retry = report.get("network_retry")
    return isinstance(retry, dict) and retry.get("supported") is True


def failing_checks(checks: list) -> list[str]:
    """The names of the checks in a record that did not pass, in check order."""
    return [str(c.get("check_name")) for c in checks or () if check_status(c) != CHECK_PASS]


def retest_scope(checks: list) -> str:
    """``network`` when only the network test failed, so the re-test can skip the GPU."""
    return "network" if failing_checks(checks) == ["network_quality"] else "full"


def retry_after(failures_in_a_row: int, *, network_only: bool) -> int:
    """Seconds until a failed host is asked again, after ``failures_in_a_row`` (1 or more)."""
    key = "network_retry_backoff_sec" if network_only else "retry_backoff_sec"
    waits = VERIFICATION_THRESHOLDS[key]
    return int(waits[min(max(failures_in_a_row, 1), len(waits)) - 1])


def _less_reserved(report: dict, vram_gb: Optional[float]) -> Optional[float]:
    """A GPU shared with its host's own work is sold, and benchmarked, less the
    VRAM its host reserves for resident services (api/docs/shared-gpu-scheduler.md)."""
    reserved = _num(report, "advertised_reserved_vram_gb") or 0.0
    if not vram_gb or not reserved:
        return vram_gb
    return round(vram_gb - reserved, 3)


def check_allocatable_vram(report: dict) -> VerificationResult:
    """The largest single allocation that succeeds, against the VRAM CUDA addresses.

    Replaces the old memory_fragmentation check, which read PyTorch allocator
    fields the agent never sent and so was skipped — and counted as a pass — on
    every host. This one measures what a renter's job can actually take.

    The bar is :func:`xcelsior_bench.allocatable_baseline_gb`: the listing less
    the driver's reservation, the same bar the benchmark's own verdict uses.
    The agent (2.4.0+) does not benchmark while it can see a compute process
    it did not start on the GPU; memory held by one it cannot see still fails
    this check.
    """
    allocatable = _num(report, "allocatable_vram_gb")
    advertised = _num(report, "advertised_vram_gb")
    baseline = allocatable_baseline_gb(
        _less_reserved(report, advertised), _less_reserved(report, _num(report, "total_vram_gb"))
    )
    floor_pct = float(VERIFICATION_THRESHOLDS["min_allocatable_vram_pct"])
    expected = (
        f">= {floor_pct:g}% of the VRAM CUDA addresses (the listing less the driver's reservation)"
    )
    if not allocatable or not advertised or not baseline:
        return _unknown(
            "allocatable_vram",
            expected,
            f"{allocatable or '?'}GB allocatable / {advertised or '?'}GB listed",
            str(report.get("allocatable_vram_error") or "no allocation probe or no listing"),
        )
    pct = allocatable / baseline * 100
    return VerificationResult(
        check_name="allocatable_vram",
        passed=pct >= floor_pct,
        expected=expected,
        actual=f"{allocatable:.2f}GB of {baseline:g}GB ({pct:.1f}%; listing {advertised:g}GB)",
    )


def check_security_posture(report: dict) -> VerificationResult:
    """Component versions against their CVE minimums. A missing version is unknown."""
    from security import check_node_versions

    versions = report.get("versions") or {}
    if not isinstance(versions, dict):
        versions = {}
    admitted, reasons = check_node_versions(versions)
    missing = [k for k in REQUIRED_VERSION_KEYS if not str(versions.get(k) or "").strip()]
    expected = "runc, NVIDIA Container Toolkit, driver and Docker at or above their minimums"
    if not admitted:
        return VerificationResult(
            check_name="security_posture",
            passed=False,
            expected=expected,
            actual="; ".join(reasons),
            details=(f"not reported: {', '.join(missing)}" if missing else ""),
        )
    if missing:
        return _unknown(
            "security_posture",
            expected,
            f"not reported: {', '.join(missing)}",
            "a version the host did not report cannot be checked against its minimum",
        )
    return VerificationResult(
        check_name="security_posture",
        passed=True,
        expected=expected,
        actual=", ".join(f"{k} {versions[k]}" for k in REQUIRED_VERSION_KEYS),
    )


#: Every check, in order. Its length is the count public copy quotes
#: ("7 checks"), read through `verification_check_count()` and release facts.
VERIFICATION_CHECKS = [
    check_gpu_identity,
    check_cuda_readiness,
    check_pcie_bandwidth,
    check_thermal_stability,
    check_network_quality,
    check_allocatable_vram,
    check_security_posture,
]


def verification_check_count() -> int:
    return len(VERIFICATION_CHECKS)


# ── Verification Store ────────────────────────────────────────────────


def _jsonish(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


class VerificationStore:
    """Persistent store for host verification state and history."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path  # Legacy compat

    @contextmanager
    def _conn(self):
        from db import _get_pg_pool
        from psycopg.rows import dict_row

        pool = _get_pg_pool()
        with pool.connection() as conn:
            conn.row_factory = dict_row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    @staticmethod
    def _from_row(row: Any) -> HostVerification:
        return HostVerification(
            verification_id=row["verification_id"],
            host_id=row["host_id"],
            state=row["state"],
            verified_at=row["verified_at"],
            deverified_at=row["deverified_at"],
            deverify_reason=row["deverify_reason"],
            last_check_at=row["last_check_at"],
            next_check_at=row["next_check_at"],
            failure_count=row["failure_count"],
            gpu_fingerprint=row["gpu_fingerprint"],
            overall_score=row["overall_score"],
            checks=_jsonish(row["checks"], []),
            identity_baseline=_jsonish(row.get("identity_baseline"), {}),
            hold_reason=row.get("hold_reason") or "",
            hold_until=row.get("hold_until"),
        )

    def get_verification(self, host_id: str) -> Optional[HostVerification]:
        """Get current verification state for a host."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM host_verifications WHERE host_id = %s",
                (host_id,),
            ).fetchone()
            if not row:
                return None
            return self._from_row(row)

    def save_verification(self, v: HostVerification):
        """Upsert verification state."""
        from psycopg.types.json import Jsonb

        with self._conn() as conn:
            conn.execute(
                """INSERT INTO host_verifications
                   (host_id, verification_id, state, verified_at,
                    deverified_at, deverify_reason, last_check_at,
                    next_check_at, failure_count, gpu_fingerprint,
                    overall_score, checks, updated_at,
                    identity_baseline, hold_reason, hold_until)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                           %s, %s, %s)
                   ON CONFLICT(host_id) DO UPDATE SET
                    verification_id=excluded.verification_id,
                    state=excluded.state,
                    verified_at=excluded.verified_at,
                    deverified_at=excluded.deverified_at,
                    deverify_reason=excluded.deverify_reason,
                    last_check_at=excluded.last_check_at,
                    next_check_at=excluded.next_check_at,
                    failure_count=excluded.failure_count,
                    gpu_fingerprint=excluded.gpu_fingerprint,
                    overall_score=excluded.overall_score,
                    checks=excluded.checks,
                    updated_at=excluded.updated_at,
                    identity_baseline=excluded.identity_baseline,
                    hold_reason=excluded.hold_reason,
                    hold_until=excluded.hold_until""",
                (
                    v.host_id,
                    v.verification_id,
                    getattr(v.state, "value", v.state),
                    v.verified_at,
                    v.deverified_at,
                    v.deverify_reason,
                    v.last_check_at,
                    v.next_check_at,
                    v.failure_count,
                    v.gpu_fingerprint,
                    v.overall_score,
                    Jsonb(v.checks),
                    time.time(),
                    Jsonb(v.identity_baseline or {}),
                    v.hold_reason or "",
                    v.hold_until,
                ),
            )
            # History entry
            conn.execute(
                """INSERT INTO verification_history
                   (host_id, verification_id, state, checks, score, reason, timestamp)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (
                    v.host_id,
                    v.verification_id,
                    getattr(v.state, "value", v.state),
                    Jsonb(v.checks),
                    v.overall_score,
                    v.deverify_reason,
                    time.time(),
                ),
            )

    def record_benchmark(self, host_id: str, verification_id: str, report: dict) -> bool:
        """Keep each card's xcelsior-bench run as history in `benchmarks` (167).

        Evidence, not state: a failure to write it is logged and never fails
        the verification it came with. The verdict is judged here with the same
        ``xcelsior_bench.verdict`` a renter's own run uses.

        ``bench`` is the run the flat fields describe; it is judged against the
        VRAM the listing advertises (the agent does not know it), as before. An
        agent from 2.5.2 benches every card at once and also sends ``benches``,
        one run per card, and ``bench_failed``, the cards whose run failed under
        that load. Each other card's row is keyed by the UUID its own run
        measured, kept only when that UUID is a current GPU of this host, and
        judged against that card's own observed memory, so no card is ever
        credited with a neighbour's run. A failed card gets a ``fail`` row with
        the reason and no figures. The machine's specs (``system``, see
        :func:`system_specs`) are kept with every row of the verification.
        """
        bench = report.get("bench")
        has_bench = isinstance(bench, dict) and bool(bench.get("bench_version"))
        failed = failed_under_load(report)
        if not has_bench and not failed:
            return False
        from psycopg.types.json import Jsonb
        from xcelsior_bench import verdict as bench_verdict

        identities = report.get("gpu_identities") or []
        primary_uuid = ""
        if isinstance(bench, dict) and has_bench:
            primary_uuid = str(
                bench.get("gpu_uuid")
                or report.get("gpu_uuid")
                or (
                    identities[0].get("gpu_uuid")
                    if identities and isinstance(identities[0], dict)
                    else ""
                )
                or ""
            )
        system = system_specs(report.get("system"))
        loaded = report.get("concurrent_gpus")
        concurrent = loaded if type(loaded) is int and 0 < loaded <= 64 else None
        # (run, its GPU's UUID, the VRAM it is held to, the VRAM CUDA addressed),
        # both VRAM figures less what the host reserves on a shared GPU.
        runs: list[tuple[dict, str, Optional[float], Optional[float]]] = []
        if isinstance(bench, dict) and has_bench:
            runs.append(
                (
                    bench,
                    primary_uuid,
                    _less_reserved(report, _num(report, "advertised_vram_gb")),
                    _less_reserved(report, _num(bench, "total_vram_gb")),
                )
            )
        version = str(
            (bench or {}).get("bench_version")
            or next(
                (
                    b.get("bench_version")
                    for b in report.get("benches") or []
                    if isinstance(b, dict) and b.get("bench_version")
                ),
                "",
            )
            or ""
        )
        try:
            with self._conn() as conn:
                others = other_card_runs(report)
                devices: dict[str, Any] = {}
                if others or failed:
                    devices = {
                        str(r["gpu_uuid"]): r
                        for r in conn.execute(
                            """SELECT gpu_uuid, model, total_vram_mb, host_reserved_mb
                                 FROM host_gpu_devices
                                WHERE host_id = %s AND retired_at IS NULL
                                  AND parent_gpu_device_id IS NULL""",
                            (host_id,),
                        ).fetchall()
                    }
                seen = {primary_uuid} if primary_uuid else set()
                for gpu_uuid, other in others:
                    device = devices.get(gpu_uuid)
                    if device is None or gpu_uuid in seen or not other.get("bench_version"):
                        continue
                    seen.add(gpu_uuid)
                    board_mb = int(device["total_vram_mb"] or 0)
                    reserved_mb = int(device["host_reserved_mb"] or 0)
                    listed = round((board_mb - reserved_mb) / 1024, 3) if board_mb else None
                    cuda_total = _num(other, "total_vram_gb")
                    if cuda_total and reserved_mb:
                        cuda_total = round(cuda_total - reserved_mb / 1024, 3)
                    runs.append((other, gpu_uuid, listed, cuda_total))
                for run, gpu_uuid, advertised, cuda_total in runs:
                    judged = bench_verdict(
                        run.get("sustained") if isinstance(run.get("sustained"), dict) else None,
                        _num(run, "allocatable_vram_gb"),
                        advertised,
                        cuda_total,
                    )
                    details = {
                        **run,
                        "verdict": judged,
                        "advertised_vram_gb": (
                            report.get("advertised_vram_gb") if run is bench else advertised
                        ),
                    }
                    if system:
                        details["system"] = system
                    tflops = _num(run, "fp16_tflops")
                    conn.execute(
                        """INSERT INTO benchmarks
                           (host_id, gpu_model, score, tflops, memory_bandwidth_gbps,
                            benchmark_type, details, run_at, gpu_uuid, bench_version,
                            verification_id, verdict)
                           VALUES (%s, %s, %s, %s, %s, 'xcelsior-bench', %s, %s, %s, %s, %s, %s)""",
                        (
                            host_id,
                            str(
                                run.get("gpu_model")
                                or (report.get("gpu_model") if run is bench else "")
                                or ""
                            ),
                            (tflops or 0) / 10,
                            tflops,
                            _num(run, "memory_bandwidth_gbps"),
                            Jsonb(details),
                            float(run.get("finished_at") or time.time()),
                            gpu_uuid,
                            str(run.get("bench_version")),
                            verification_id,
                            judged["result"],
                        ),
                    )
                for entry in failed:
                    device = devices.get(entry["gpu_uuid"])
                    if device is None or entry["gpu_uuid"] in seen:
                        continue
                    seen.add(entry["gpu_uuid"])
                    details = {
                        "bench_version": version,
                        "error": entry["reason"],
                        "concurrent_gpus": concurrent,
                        "verdict": {
                            "result": "fail",
                            "faults": ["benchmark_failed_under_load"],
                            "unknown": [],
                        },
                    }
                    if system:
                        details["system"] = system
                    conn.execute(
                        """INSERT INTO benchmarks
                           (host_id, gpu_model, score, benchmark_type, details, run_at,
                            gpu_uuid, bench_version, verification_id, verdict)
                           VALUES (%s, %s, 0, 'xcelsior-bench', %s, %s, %s, %s, %s, 'fail')""",
                        (
                            host_id,
                            str(device["model"] or ""),
                            Jsonb(details),
                            time.time(),
                            entry["gpu_uuid"],
                            version,
                            verification_id,
                        ),
                    )
            return True
        except Exception as exc:
            log.warning("benchmark history write failed for %s: %s", host_id, exc)
            return False

    def get_advertised_hardware(self, host_id: str) -> Optional[dict]:
        """What the host's listing says it is: the hosts row and its available offers.

        This is the "claimed" side of the identity check. None when the host has
        no record — there is then nothing a renter was sold to compare against.
        """
        with self._conn() as conn:
            host = conn.execute(
                """SELECT payload->>'gpu_model' AS gpu_model,
                          payload->>'total_vram_gb' AS total_vram_gb,
                          payload->>'num_gpus' AS num_gpus
                     FROM hosts WHERE host_id = %s""",
                (host_id,),
            ).fetchone()
            if not host:
                return None
            offers = conn.execute(
                """SELECT offer_id, gpu_model, vram_gb, gpu_count_total
                     FROM gpu_offers WHERE host_id = %s AND available = TRUE
                    ORDER BY offer_id""",
                (host_id,),
            ).fetchall()
            # A GPU shared with its host's own work sells the card less what the
            # host reserves for resident services (176); the benchmark measures
            # with them loaded.
            shared = conn.execute(
                """SELECT COALESCE(MAX(host_reserved_mb), 0) AS reserved_mb
                     FROM host_gpu_devices WHERE host_id = %s AND retired_at IS NULL""",
                (host_id,),
            ).fetchone()

        def _f(raw: Any) -> Optional[float]:
            try:
                return float(raw) if raw not in (None, "") else None
            except (TypeError, ValueError):
                return None

        return {
            "gpu_model": host["gpu_model"] or "",
            "vram_gb": _f(host["total_vram_gb"]),
            "gpu_count": _f(host["num_gpus"]),
            "reserved_vram_gb": round(int((shared or {}).get("reserved_mb") or 0) / 1024, 3),
            "offers": [
                {
                    "offer_id": o["offer_id"],
                    "gpu_model": o["gpu_model"],
                    "vram_gb": _f(o["vram_gb"]),
                    "gpu_count_total": o["gpu_count_total"],
                }
                for o in offers
            ],
        }

    def record_job_failure(self, host_id: str, job_id: str, reason: str = ""):
        """Record a host-fault job failure for deverification tracking."""
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO job_failure_log (host_id, job_id, failed_at, reason) VALUES (%s, %s, %s, %s)",
                (host_id, job_id, time.time(), reason),
            )

    def get_recent_failures(
        self, host_id: str, window_sec: Optional[int] = None, now: Optional[float] = None
    ) -> int:
        """Count recent failures for a host within the window."""
        window = window_sec or VERIFICATION_THRESHOLDS["job_failure_window_sec"]
        cutoff = (now if now is not None else time.time()) - window
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(DISTINCT job_id) as cnt FROM job_failure_log "
                "WHERE host_id = %s AND failed_at >= %s",
                (host_id, cutoff),
            ).fetchone()
            return row["cnt"] if row else 0

    def list_verified_hosts(self) -> list[str]:
        """Get all host_ids with verified status."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT host_id FROM host_verifications WHERE state = 'verified'",
            ).fetchall()
            return [r["host_id"] for r in rows]

    def list_hosts_needing_reverification(self, now: Optional[float] = None) -> list[str]:
        """Hosts the sweep should ask to verify again.

        * **verified / verifying** — due when `next_check_at` has passed, and a
          missing schedule is due, not exempt: a host with no stamp would
          otherwise be refused by the placement gate forever and never asked.
        * **deverified** — due once its retry wait has passed (`next_check_at`
          is set from `retry_backoff_sec` when it is de-verified), so a host
          that failed a check can recover by passing one. Before this a
          de-verified host was never asked again.
        * **unverified** — asked only while its host row is active: a
          registration whose agent never produced a report should be asked,
          an abandoned one should not be asked every hour forever.

        A host under an active hold is never due: a swapped card or an admin
        rejection must not be undone by a benchmark that happens to pass.
        """
        current = now if now is not None else time.time()
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT hv.host_id FROM host_verifications hv
                    WHERE (next_check_at IS NULL OR next_check_at <= %(now)s)
                      AND NOT (COALESCE(hold_reason, '') <> ''
                               AND (hold_until IS NULL OR hold_until > %(now)s))
                      AND (state IN ('verified', 'verifying', 'deverified')
                           OR (state = 'unverified'
                               AND EXISTS (SELECT 1 FROM hosts h
                                            WHERE h.host_id = hv.host_id
                                              AND h.status = 'active')))
                    ORDER BY next_check_at NULLS FIRST, hv.host_id""",
                {"now": current},
            ).fetchall()
            return [r["host_id"] for r in rows]

    def failures_in_a_row(self, host_id: str, limit: int = 12) -> int:
        """How many of the host's latest recorded checks failed, back to its last pass."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT state FROM verification_history WHERE host_id = %s"
                " ORDER BY timestamp DESC LIMIT %s",
                (host_id, limit),
            ).fetchall()
        count = 0
        for row in rows:
            if (row["state"] if isinstance(row, dict) else row[0]) == "verified":
                break
            count += 1
        return count

    def get_verification_summary(self) -> dict:
        """Dashboard summary of verification states."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT state, COUNT(*) as cnt FROM host_verifications GROUP BY state",
            ).fetchall()
            summary = {r["state"]: r["cnt"] for r in rows}
            summary["total"] = sum(summary.values())
            return summary


# ── Verification Engine ──────────────────────────────────────────────


def _fingerprint(report: dict, identity: dict) -> str:
    """Hardware fingerprint for drift detection: model, VRAM, driver, CUDA, UUIDs."""
    raw = (
        f"{report.get('gpu_model', '')}:{report.get('total_vram_gb', '')}:"
        f"{report.get('driver_version', '')}:{report.get('cuda_version', '')}:"
        f"{','.join(identity['gpu_uuids'])}:{','.join(identity['serials'])}"
    )
    return FINGERPRINT_VERSION + hashlib.sha256(raw.encode()).hexdigest()[:16]


class VerificationEngine:
    """Runs verification checks and manages host verification lifecycle.

    - Hosts begin unverified
    - Seven checks, all passing, promote to verified
    - A failed or unknown check, identity or fingerprint drift, repeated
      host-fault failures or an admin rejection deverify
    - Deverified hosts are asked again on a growing schedule and re-qualify
      by passing, unless held
    """

    def __init__(self, store: Optional[VerificationStore] = None):
        self.store = store or VerificationStore()

    def _with_listing(self, host_id: str, report: dict) -> dict:
        """The report with `advertised_*` taken from the listing, never the agent.

        An agent could otherwise send its own `advertised_*` and certify itself.
        Its `claimed_*` fields are kept for the record and compared with nothing.
        """
        merged = {k: v for k, v in report.items() if not str(k).startswith("advertised_")}
        try:
            listing = self.store.get_advertised_hardware(host_id)
        except Exception as exc:
            log.warning("verification: listing for %s unreadable: %s", host_id, exc)
            listing = None
        if listing:
            merged["advertised_gpu_model"] = listing.get("gpu_model") or ""
            merged["advertised_vram_gb"] = listing.get("vram_gb")
            merged["advertised_gpu_count"] = listing.get("gpu_count")
            merged["advertised_offers"] = listing.get("offers") or []
            if listing.get("reserved_vram_gb"):
                merged["advertised_reserved_vram_gb"] = listing["reserved_vram_gb"]
        return merged

    def run_verification(self, host_id: str, report: dict) -> HostVerification:
        """Run all verification checks against a host telemetry report.

        Args:
            host_id: The host to verify
            report: The agent's measurements, including:
                - gpu_model, total_vram_gb, allocatable_vram_gb
                - gpu_identities: [{gpu_uuid, serial, pci_bus_id, ...}]
                - cuda_version, driver_version, compute_capability
                - pcie_bandwidth_gbps, gpu_temp_celsius
                - packet_loss_pct, jitter_ms, throughput_mbps
                - versions: {runc, nvidia_toolkit, nvidia_driver, docker}

        Returns:
            Updated HostVerification with check results
        """
        existing = self.store.get_verification(host_id)
        now = time.time()
        # Every report is judged. A flat 30-minute cooldown used to drop the
        # report of a de-verified host that the owner had just fixed; how often
        # a host is asked is decided by who asks (the sweep's backoff, the
        # owner's hourly allowance), not by ignoring the answer.

        report = self._with_listing(host_id, report)
        identity = reported_identity(report)

        results = []
        for check_fn in VERIFICATION_CHECKS:
            try:
                result = check_fn(report)
            except Exception as e:
                result = _unknown(
                    check_fn.__name__.removeprefix("check_"),
                    "",
                    "",
                    f"Check error: {e}",
                )
            results.append(result.to_dict())

        # The identity baseline is compared on every verification.
        baseline = dict(existing.identity_baseline) if existing else {}
        mismatch = identity_mismatch(baseline, identity) if baseline else ""
        if mismatch:
            for r in results:
                if r["check_name"] == "gpu_identity":
                    r.update(
                        passed=False,
                        status=CHECK_FAIL,
                        details=f"{mismatch}; {r.get('details', '')}".rstrip("; "),
                    )

        # Only the network test failed, and the agent can measure it again:
        # ask it to, a little later, before deciding anything. Nothing is
        # saved, so a host keeps the state it had while it re-measures.
        attempts = int(VERIFICATION_THRESHOLDS["network_retry_attempts"])
        attempt = _network_attempt(report)
        if (
            not mismatch
            and network_retry_supported(report)
            and attempt < attempts
            and failing_checks(results) == ["network_quality"]
            and next(r for r in results if r["check_name"] == "network_quality")["status"]
            == CHECK_FAIL
        ):
            held = existing or HostVerification(host_id=host_id)
            pending = HostVerification(**{**asdict(held), "checks": results})
            pending.retry = {
                "check": "network_quality",
                "after_sec": int(VERIFICATION_THRESHOLDS["network_retry_wait_sec"]),
                # The measurement that fell short; the agent sends the next one.
                "attempt": attempt,
                "of": attempts,
            }
            log.info(
                "VERIFY NETWORK RETRY host=%s after attempt %d of %d", host_id, attempt, attempts
            )
            return pending

        passed_count = sum(1 for r in results if check_status(r) == CHECK_PASS)
        total_count = len(results)
        score = (passed_count / total_count * 100) if total_count > 0 else 0
        all_passed = passed_count == total_count

        fingerprint = _fingerprint(report, identity)
        fingerprint_drift = bool(
            existing
            and existing.gpu_fingerprint.startswith(FINGERPRINT_VERSION)
            and existing.gpu_fingerprint != fingerprint
        )
        if fingerprint_drift and existing is not None:
            log.warning(
                "GPU DRIFT host=%s old=%s new=%s", host_id, existing.gpu_fingerprint, fingerprint
            )

        hold_reason = existing.hold_reason if existing and existing.hold_active(now) else ""
        hold_until = existing.hold_until if hold_reason and existing else None
        if mismatch:
            hold_reason, hold_until = HOLD_IDENTITY_MISMATCH, None

        if all_passed and not fingerprint_drift and not hold_reason:
            new_state = HostVerificationState.VERIFIED
        else:
            new_state = HostVerificationState.DEVERIFIED

        v = HostVerification(
            verification_id=existing.verification_id if existing else str(uuid.uuid4())[:12],
            host_id=host_id,
            state=new_state,
            checks=results,
            last_check_at=now,
            failure_count=existing.failure_count if existing else 0,
            gpu_fingerprint=fingerprint,
            overall_score=score,
            identity_baseline=baseline,
            hold_reason=hold_reason,
            hold_until=hold_until,
        )

        if new_state == HostVerificationState.VERIFIED:
            v.verified_at = now
            v.deverified_at = None
            v.deverify_reason = ""
            v.next_check_at = now + VERIFICATION_THRESHOLDS["reverify_interval_sec"]
            if not baseline.get("gpu_uuids"):
                v.identity_baseline = {
                    **identity,
                    "pci_bus_ids": sorted(
                        str(e.get("pci_bus_id") or "")
                        for e in (report.get("gpu_identities") or [])
                        if isinstance(e, dict) and e.get("pci_bus_id")
                    ),
                    "recorded_at": now,
                    "verification_id": v.verification_id,
                }
                log.info(
                    "VERIFY BASELINE host=%s uuids=%s serial=%s",
                    host_id,
                    identity["gpu_uuids"],
                    identity["serial_status"],
                )
            log.info("HOST VERIFIED host=%s score=%.0f fingerprint=%s", host_id, score, fingerprint)
        else:
            v.verified_at = existing.verified_at if existing else None
            v.deverified_at = now
            failed = [r["check_name"] for r in results if check_status(r) == CHECK_FAIL]
            unknown = [r["check_name"] for r in results if check_status(r) == CHECK_UNKNOWN]
            parts = []
            if failed:
                parts.append(f"Failed checks: {', '.join(failed)}")
            if unknown:
                parts.append(f"Unknown (not passed): {', '.join(unknown)}")
            if mismatch:
                parts.append(f"GPU identity changed ({mismatch}); held for admin review")
            elif hold_reason:
                parts.append(f"Held: {hold_reason}")
            if fingerprint_drift:
                parts.append("GPU fingerprint drift")
            v.deverify_reason = "; ".join(parts)
            # A held host is not swept. Anyone else is asked again after a wait
            # that grows with its failures in a row, sooner when only the
            # network failed, so a host that fixed the cause recovers by itself.
            if hold_reason:
                v.next_check_at = hold_until
            else:
                in_a_row = self.store.failures_in_a_row(host_id) + 1
                v.next_check_at = now + retry_after(
                    in_a_row, network_only=retest_scope(results) == "network"
                )
            log.warning(
                "HOST DEVERIFIED host=%s reason=%s score=%.0f", host_id, v.deverify_reason, score
            )

        self.store.save_verification(v)
        self.store.record_benchmark(host_id, v.verification_id, report)
        return v

    def check_failure_threshold(
        self, host_id: str, job_id: str, reason: str = "", now: Optional[float] = None
    ) -> bool:
        """Record a host-fault job failure and deverify at the threshold.

        Only host-fault failures belong here — `failure_fault.classify_failure`
        decides, and its callers pass nothing else. Distinct jobs are counted,
        so one job reported failed twice is one failure.

        Returns True if the host was deverified by this call.
        """
        import host_events

        current = now if now is not None else time.time()
        self.store.record_job_failure(host_id, job_id, reason)
        recent = self.store.get_recent_failures(host_id, now=current)
        threshold = VERIFICATION_THRESHOLDS["job_failure_threshold"]
        host_events.record(
            host_id,
            "rental.failed",
            f"A rental ({job_id}) ended because of a problem on this machine: "
            f"{reason or 'no reason reported'}. {recent} of {threshold} in the last hour.",
            level="warn",
            issue_code="rental_failed_host",
            data={"fault": "host", "job_id": job_id, "recent": recent, "threshold": threshold},
            at=current,
        )

        if recent >= threshold:
            existing = self.store.get_verification(host_id)
            if existing and existing.state in (
                HostVerificationState.VERIFIED,
                HostVerificationState.VERIFIED.value,
            ):
                # Paused until the owner confirms the fix (the definitive
                # billing rules: "pause the machine until the host confirms
                # it's fixed"). It was a fixed 24 hours that lapsed by itself,
                # whether or not anything had been fixed, and told no one.
                existing.state = HostVerificationState.DEVERIFIED
                existing.deverified_at = current
                existing.deverify_reason = (
                    f"Exceeded failure threshold: {recent} host-fault job failures in "
                    f"{VERIFICATION_THRESHOLDS['job_failure_window_sec']}s window; "
                    "paused until the owner confirms the fix"
                )
                existing.failure_count = recent
                existing.hold_reason = HOLD_JOB_FAILURES
                existing.hold_until = None
                existing.next_check_at = None
                self.store.save_verification(existing)
                log.warning("HOST AUTO-DEVERIFIED host=%s failures=%d", host_id, recent)
                import host_notices

                host_events.record(
                    host_id,
                    "hold.started",
                    f"{recent} rentals failed on this machine within an hour, so it takes no "
                    "new rentals until you press I fixed it.",
                    level="error",
                    issue_code="job_failure_hold",
                    data={"reason": HOLD_JOB_FAILURES, "count": recent},
                    at=current,
                )
                host_notices.notify_issue(
                    host_id,
                    "job_failure_hold",
                    key=f"job_failure_hold:{int(current)}",
                    facts={"count": recent},
                    now=current,
                )
                return True
        return False

    def confirm_fixed(self, host_id: str, now: Optional[float] = None) -> bool:
        """The owner says the cause of a job-failure pause is fixed: lift the hold.

        Lifting it does not verify the host. It ends the hold, so the check the
        owner asks for next decides: a pass verifies the host, a failure leaves
        it de-verified on the ordinary retry schedule. Only a job-failure hold
        is the owner's to lift; an identity or admin hold is not. Returns True
        when a hold was lifted.
        """
        current = now if now is not None else time.time()
        v = self.store.get_verification(host_id)
        if v is None or v.hold_reason != HOLD_JOB_FAILURES or not v.hold_active(current):
            return False
        v.hold_until = current
        v.next_check_at = current
        self.store.save_verification(v)
        log.info("HOST HOLD LIFTED BY OWNER host=%s", host_id)
        return True

    def get_verified_hosts(self) -> list[str]:
        """Get all currently verified host_ids."""
        return self.store.list_verified_hosts()

    def get_hosts_needing_reverification(self) -> list[str]:
        """Get hosts due for periodic re-verification."""
        return self.store.list_hosts_needing_reverification()

    def get_summary(self) -> dict:
        """Dashboard summary of verification states."""
        return self.store.get_verification_summary()


# ── Singleton ─────────────────────────────────────────────────────────

_verification_store: Optional[VerificationStore] = None
_verification_engine: Optional[VerificationEngine] = None


def get_verification_store() -> VerificationStore:
    global _verification_store
    if _verification_store is None:
        _verification_store = VerificationStore()
    return _verification_store


def get_verification_engine() -> VerificationEngine:
    global _verification_engine
    if _verification_engine is None:
        _verification_engine = VerificationEngine(get_verification_store())
    return _verification_engine
