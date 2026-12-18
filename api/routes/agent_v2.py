"""Routes: /agent/v2 — the fenced worker protocol (blueprint §11, Phase 5).

Execution authority becomes unambiguous here: work delivery is claim +
ACK (never destructive drain), the lease claim is a hard gate the worker
must pass before any container starts, and every status report carries
the full ``job/attempt/host/fence`` authority tuple. A 409 with
``code=fencing_violation`` (or a rejected renewal) is the worker's
definitive signal that authority is gone — it must stop the container.

Native execution is enabled per host: ``XCELSIOR_AGENT_V2_HOSTS`` is a csv
of host_ids (or ``*``). Disabled hosts cannot fall back to v1 execution.
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_plane.attempts import AttemptStatusRejected, report_attempt_status
from control_plane.automatic_resume import MAX_PAUSE_WINDOWS, validate_automatic_resume
from control_plane.checkpoint_keys import erase_checkpoint_key_for_host, issue_checkpoint_key
from control_plane.observations import ingest_observation
from control_plane.commands import (
    CommandProtocolError,
    ack_command,
    claim_commands,
    nack_command,
)
from control_plane.db import run_transaction
from control_plane.leases import (
    FencingViolation,
    LeaseClaimRejected,
    LeaseError,
    LeaseRenewRejected,
    claim_lease,
    release_lease,
    renew_lease,
)
from routes.agent import _require_agent_auth
from routes._deps import _get_real_client_ip, log, otel_span
from metrics_catalog import WORKER_GPU_OUTSIDE_USE_UNAVAILABLE_TOTAL

router = APIRouter()

PROTOCOL_VERSION = 2
FEATURES = (
    "commands.claim_ack",
    "leases.fenced",
    "attempts.fenced_status",
    "commands.host_claim_ack",
    "commands.session_fencing",
    "attempts.runtime_metadata",
    "leases.gpu_device_binding",
    "leases.start_authority",
    # POST /agent/v2/attempts/checkpoint-key[/erase] and the
    # ``automatic_resume`` runtime metadata key (Automatic Resume, phase 1).
    "attempts.checkpoint_key",
)


def _v2_host_allowlist() -> frozenset[str]:
    raw = os.environ.get("XCELSIOR_AGENT_V2_HOSTS") or ""
    return frozenset(p.strip().lower() for p in raw.split(",") if p.strip())


def _v2_enabled_for(host_id: str) -> bool:
    allow = _v2_host_allowlist()
    return "*" in allow or host_id.strip().lower() in allow


def _lease_conflict(exc: LeaseError) -> HTTPException:
    # Shape matches api.py's HTTPException handler contract:
    # detail={"error": {...}} is preserved verbatim in the response body.
    return HTTPException(
        status_code=409,
        detail={"error": {"code": exc.code, "message": str(exc), "details": exc.details}},
    )


# ── Protocol negotiation ─────────────────────────────────────────────


@router.get("/agent/v2/negotiate/{host_id}", tags=["AgentV2"])
def api_v2_negotiate(host_id: str, request: Request):
    """Which protocol should this host speak? (canary rollout control)"""
    _require_agent_auth(request, host_id=host_id)
    enabled = _v2_enabled_for(host_id)
    from control_plane.legacy_execution import legacy_execution_allowed

    return {
        "ok": True,
        "protocol": PROTOCOL_VERSION,
        "v2": enabled,
        "features": list(FEATURES) if enabled else [],
        "legacy_execution_allowed": legacy_execution_allowed(),
    }


# ── Command claim + ACK (§11.1 / §9.4) ───────────────────────────────


class CommandClaimRequest(BaseModel):
    host_id: str = Field(min_length=1, max_length=128)
    worker_session_id: str = Field(min_length=1, max_length=128)
    limit: int = Field(default=10, ge=1, le=50)
    host_commands: bool = False


@router.post("/agent/v2/commands/claim", tags=["AgentV2"])
def api_v2_commands_claim(req: CommandClaimRequest, request: Request):
    """Claim host and attempt commands (pending → claimed; redelivered on
    crash via claim expiry — never destructively drained)."""
    _require_agent_auth(request, host_id=req.host_id)
    claimed = run_transaction(
        lambda c: claim_commands(
            c,
            host_id=req.host_id,
            worker_session_id=req.worker_session_id,
            limit=req.limit,
            attempt_commands_only=not req.host_commands,
        ),
        what="v2_commands_claim",
    )
    return {
        "ok": True,
        "commands": [
            {
                "command_id": c.command_id,
                "command": c.command,
                "args": c.args,
                "job_id": c.job_id,
                "attempt_id": c.attempt_id,
                "fencing_token": c.fencing_token,
                "spec_hash": c.spec_hash,
                "idempotency_key": c.idempotency_key,
                "attempt_count": c.attempt_count,
                "claim_expires_at": str(c.claim_expires_at),
            }
            for c in claimed
        ],
    }


class CommandAckRequest(BaseModel):
    host_id: str = Field(min_length=1, max_length=128)
    worker_session_id: str = Field(min_length=1, max_length=128)
    claim_attempt: int = Field(ge=1, strict=True)
    result: dict[str, Any] | None = None


@router.post("/agent/v2/commands/{command_id}/ack", tags=["AgentV2"])
def api_v2_command_ack(command_id: str, req: CommandAckRequest, request: Request):
    """Once-only terminal ACK; duplicates replay the stored result."""
    _require_agent_auth(request, host_id=req.host_id)
    try:
        outcome = run_transaction(
            lambda c: ack_command(
                c,
                command_id=command_id,
                host_id=req.host_id,
                worker_session_id=req.worker_session_id,
                claim_attempt=req.claim_attempt,
                result=req.result,
            ),
            what="v2_command_ack",
        )
    except CommandProtocolError as exc:
        raise HTTPException(409, detail={"error": {"code": "ack_rejected", "message": str(exc)}})
    return {"ok": True, "duplicate": outcome.duplicate, "result": outcome.result}


class CommandNackRequest(BaseModel):
    host_id: str = Field(min_length=1, max_length=128)
    worker_session_id: str = Field(min_length=1, max_length=128)
    claim_attempt: int = Field(ge=1, strict=True)
    error_code: str = Field(min_length=1, max_length=64)
    error_details: dict[str, Any] | None = None
    retryable: bool = True


@router.post("/agent/v2/commands/{command_id}/nack", tags=["AgentV2"])
def api_v2_command_nack(command_id: str, req: CommandNackRequest, request: Request):
    """Typed failure report → bounded-backoff redelivery or dead-letter."""
    _require_agent_auth(request, host_id=req.host_id)
    try:
        status = run_transaction(
            lambda c: nack_command(
                c,
                command_id=command_id,
                host_id=req.host_id,
                worker_session_id=req.worker_session_id,
                claim_attempt=req.claim_attempt,
                error_code=req.error_code,
                error_details=req.error_details,
                retryable=req.retryable,
            ),
            what="v2_command_nack",
        )
    except CommandProtocolError as exc:
        raise HTTPException(409, detail={"error": {"code": "nack_rejected", "message": str(exc)}})
    return {"ok": True, "status": status}


# ── Fenced leases (§11.2 hard gate) ──────────────────────────────────


class LeaseAuthorityRequest(BaseModel):
    lease_id: str = Field(min_length=1, max_length=64)
    job_id: str = Field(min_length=1, max_length=128)
    attempt_id: str = Field(min_length=1, max_length=64)
    host_id: str = Field(min_length=1, max_length=128)
    fencing_token: int = Field(ge=1)
    worker_session_id: str = Field(default="", max_length=128)
    require_running_intent: bool = Field(default=False, strict=True)


@router.post("/agent/v2/leases/claim", tags=["AgentV2"])
def api_v2_lease_claim(req: LeaseAuthorityRequest, request: Request, response: Response):
    """THE hard gate: no 200 here → no container start, ever."""
    _require_agent_auth(request, host_id=req.host_id)
    try:

        def claim_with_credential(c):
            from control_plane.serverless_credentials import mint_callback_credential
            from control_plane.runtime_environment import claimed_environment

            grant = claim_lease(
                c,
                lease_id=req.lease_id,
                job_id=req.job_id,
                attempt_id=req.attempt_id,
                host_id=req.host_id,
                fencing_token=req.fencing_token,
                worker_session_id=req.worker_session_id,
            )
            token = mint_callback_credential(
                c,
                job_id=req.job_id,
                attempt_id=req.attempt_id,
                host_id=req.host_id,
                fencing_token=req.fencing_token,
            )
            if (
                token is None
                and c.execute(
                    "SELECT 1 FROM jobs j WHERE j.job_id=%s AND "
                    "(j.spec->>'job_type'='serverless_worker' OR EXISTS "
                    "(SELECT 1 FROM serverless_workers w WHERE w.scheduler_job_id=j.job_id))",
                    (req.job_id,),
                ).fetchone()
            ):
                raise LeaseClaimRejected("callback_credential_missing")
            environment = claimed_environment(c, grant)
            if token is None:
                # The disk a stopped run stored, to start this run from.
                from control_plane.disk_store import restore_grant

                restore = restore_grant(c, job_id=req.job_id, host_id=req.host_id)
                if restore is not None:
                    environment = {**environment, "restore_disk": restore}
            return grant, token, environment

        grant, callback_token, environment = run_transaction(
            claim_with_credential,
            what="v2_lease_claim",
        )
    except LeaseClaimRejected as exc:
        raise _lease_conflict(exc)
    trusted_hosts = os.environ.get("XCELSIOR_GPU_OCCUPANCY_TRUSTED_HOSTS", "")
    response.headers["Cache-Control"] = "no-store"
    return {
        "ok": True,
        "lease_id": grant.lease_id,
        "job_id": grant.job_id,
        "attempt_id": grant.attempt_id,
        "fencing_token": grant.fencing_token,
        "expires_at": str(grant.expires_at),
        "renewal_ttl_sec": grant.renewal_ttl_sec,
        "gpu_device_uuids": list(grant.gpu_device_uuids),
        "gpu_occupancy_required": req.host_id
        not in {host.strip() for host in trusted_hosts.split(",") if host.strip()},
        **({"callback_token": callback_token} if callback_token else {}),
        **environment,
    }


@router.post("/agent/v2/leases/renew", tags=["AgentV2"])
def api_v2_lease_renew(req: LeaseAuthorityRequest, request: Request):
    """CAS renewal under the exact authority tuple. A 409 means the
    fence is lost for good — stop the container (§11.5)."""
    _require_agent_auth(request, host_id=req.host_id)
    try:
        expires_at = run_transaction(
            lambda c: renew_lease(
                c,
                lease_id=req.lease_id,
                attempt_id=req.attempt_id,
                host_id=req.host_id,
                fencing_token=req.fencing_token,
                worker_session_id=req.worker_session_id,
                require_running_intent=req.require_running_intent,
            ),
            what="v2_lease_renew",
        )
    except LeaseRenewRejected as exc:
        raise _lease_conflict(exc)
    return {"ok": True, "expires_at": str(expires_at)}


@router.post("/agent/v2/leases/release", tags=["AgentV2"])
def api_v2_lease_release(req: LeaseAuthorityRequest, request: Request):
    """Voluntary release by the current authority holder; idempotent."""
    _require_agent_auth(request, host_id=req.host_id)
    released = run_transaction(
        lambda c: release_lease(
            c,
            lease_id=req.lease_id,
            attempt_id=req.attempt_id,
            host_id=req.host_id,
            fencing_token=req.fencing_token,
        ),
        what="v2_lease_release",
    )
    return {"ok": True, "released": bool(released)}


# ── Host observations (§12.2) ────────────────────────────────────────


class ObservedWorkload(BaseModel):
    job_id: str | None = Field(default=None, max_length=128)
    attempt_id: str | None = Field(default=None, max_length=64)
    fencing_token: int | None = Field(default=None, ge=1)
    container_id: str | None = Field(default=None, max_length=128)
    container_name: str | None = Field(default=None, max_length=256)
    spec_hash: str | None = Field(default=None, max_length=128)
    state: str = Field(default="unknown", max_length=32)
    details: dict[str, Any] | None = None


class ObservationReport(BaseModel):
    host_id: str = Field(min_length=1, max_length=128)
    worker_session_id: str = Field(min_length=1, max_length=128)
    observation_generation: int = Field(ge=0)
    workloads: list[ObservedWorkload] = Field(default_factory=list, max_length=256)
    agent_version: str | None = Field(default=None, max_length=64)
    worker_reported_at: float | None = None
    capabilities: dict[str, Any] | None = None
    conditions: dict[str, Any] | None = None
    gpu_inventory: list[dict[str, Any]] | None = Field(default=None, max_length=64)


@router.post("/agent/v2/observations", tags=["AgentV2"])
def api_v2_observations(report: ObservationReport, request: Request):
    """Ingest one full-state worker observation (immutable snapshot);
    enqueues the host for desired-vs-observed reconciliation."""
    _require_agent_auth(request, host_id=report.host_id)
    if report.gpu_inventory is not None:
        from control_plane.physical_inventory import validate_inventory

        try:
            validate_inventory(report.gpu_inventory)
        except ValueError as exc:
            raise HTTPException(422, "Physical GPU inventory is incomplete or ambiguous") from exc
    result = run_transaction(
        lambda c: ingest_observation(
            c,
            host_id=report.host_id,
            session_id=report.worker_session_id,
            observation_generation=report.observation_generation,
            workloads=[w.model_dump() for w in report.workloads],
            agent_version=report.agent_version,
            worker_reported_at=report.worker_reported_at,
            capabilities=report.capabilities,
            conditions=report.conditions,
            gpu_inventory=report.gpu_inventory,
        ),
        what="v2_observation_ingest",
    )
    if result.applied and (report.conditions or {}).get("gpu_outside_use") == "unavailable":
        WORKER_GPU_OUTSIDE_USE_UNAVAILABLE_TOTAL.inc()
    return {
        "ok": True,
        "duplicate": result.duplicate,
        "observation_id": result.observation_id,
        "workloads": result.workloads,
        # Additive: a superseded session ("stale") can never apply state again
        # and should rotate to a fresh worker_session_id; "pending" waits for
        # the current session to go silent.
        "stale": result.stale,
        "session_state": result.session_state,
        "applied": result.applied,
    }


# ── Fenced attempt status (§8.1 write gate) ──────────────────────────


class AutomaticResume(BaseModel):
    """Where the attempt is in the Automatic Resume cycle; renter-visible, no secret."""

    model_config = ConfigDict(extra="forbid", strict=True)
    attempt_id: str = Field(min_length=1, max_length=64)
    protected: bool
    reason: str = Field(min_length=1, max_length=32)
    state: str = Field(min_length=1, max_length=32)
    #: ``[start, end]`` epoch seconds; ``end`` is null while still paused.
    pause_windows: list[list[float | None]] = Field(max_length=MAX_PAUSE_WINDOWS)

    @model_validator(mode="after")
    def _well_formed(self) -> "AutomaticResume":
        # The control plane checks again, with the reporting attempt's id.
        validate_automatic_resume(self.model_dump(), attempt_id=None)
        return self


class RuntimeMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    container_id: str | None = Field(default=None, max_length=128)
    container_name: str | None = Field(default=None, max_length=128)
    public_ssh_port: int | None = Field(default=None, ge=10000, le=65000)
    interactive: bool | None = None
    error_message: str | None = Field(default=None, max_length=500)
    automatic_resume: AutomaticResume | None = None


class AttemptStatusRequest(BaseModel):
    job_id: str = Field(min_length=1, max_length=128)
    attempt_id: str = Field(min_length=1, max_length=64)
    host_id: str = Field(min_length=1, max_length=128)
    fencing_token: int = Field(ge=1)
    status: str = Field(min_length=1, max_length=32)
    failure_code: str | None = Field(default=None, max_length=64)
    detail: dict[str, Any] | None = None
    runtime_metadata: RuntimeMetadata | None = None


@router.post("/agent/v2/attempts/status", tags=["AgentV2"])
def api_v2_attempt_status(req: AttemptStatusRequest, request: Request):
    """Fenced worker status report. Terminal reports settle allocations,
    lease, and job projection atomically. 409 fencing_violation = the
    caller's authority is gone; it must stop its container."""
    _require_agent_auth(request, host_id=req.host_id)
    try:
        # The only job status writer a worker reaches; the span the retired
        # unfenced PATCH carried belongs here now.
        with otel_span(
            "job.status_update",
            {"job.id": req.job_id, "attempt.id": req.attempt_id, "job.status": req.status},
        ):

            def report(c):
                reported = report_attempt_status(
                    c,
                    job_id=req.job_id,
                    attempt_id=req.attempt_id,
                    host_id=req.host_id,
                    fencing_token=req.fencing_token,
                    status=req.status,
                    failure_code=req.failure_code,
                    detail=req.detail,
                    runtime_metadata=(
                        req.runtime_metadata.model_dump(exclude_none=True)
                        if req.runtime_metadata
                        else None
                    ),
                )
                if req.status == "stopped" and reported.changed:
                    # In the same transaction, so no start sees the instance
                    # stopped without seeing what became of its disk.
                    from control_plane.disk_store import after_stopped_report

                    after_stopped_report(
                        c,
                        job_id=req.job_id,
                        attempt_id=req.attempt_id,
                        host_id=req.host_id,
                        storing=(req.detail or {}).get("disk") == "storing",
                    )
                return reported

            result = run_transaction(report, what="v2_attempt_status")
    except LeaseError as exc:  # FencingViolation
        raise _lease_conflict(exc)
    except AttemptStatusRejected as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": exc.code, "message": str(exc)}},
        )
    if result.renter_log is not None:
        # Committed to job_logs with the report; this reaches open log viewers.
        # Best effort, like every lifecycle line: the report is already settled.
        try:
            from routes.instances import push_job_log

            ts, level, line = result.renter_log
            push_job_log(req.job_id, line, level, ts, persist=False)
        except Exception:
            log.debug("live resume log push skipped", exc_info=True)
    if result.fenced:
        # Committed: the run ended as this host's failure (the pause limit, or
        # a restore that failed). The worker hears what any fenced worker
        # hears, and stops it.
        raise _lease_conflict(
            FencingViolation(
                "the run ended as a host failure; stop its container",
                attempt_id=req.attempt_id,
                reason=result.failure_code,
            )
        )
    if result.changed:
        # The host's owner hears that a customer is on its GPU, or has left it
        # (core/rental_notices.py). Off this request, and it never raises.
        from rental_notices import tell_host_later

        tell_host_later(req.job_id, req.attempt_id, req.host_id, result.status)
    if result.terminal and result.changed and result.status == "failed":
        # After the commit, so the attempt is settled whatever happens here.
        # Only host-fault failures count; repeated ones de-verify the host.
        from failure_fault import record_failed_attempt

        record_failed_attempt(req.host_id, req.job_id, req.failure_code, req.detail)
    return {
        "ok": True,
        "status": result.status,
        "changed": result.changed,
        "terminal": result.terminal,
    }


# ── Checkpoint key custody (Automatic Resume, phase 1) ───────────────


class CheckpointKeyRequest(BaseModel):
    host_id: str = Field(min_length=1, max_length=128)
    job_id: str = Field(min_length=1, max_length=128)
    attempt_id: str = Field(min_length=1, max_length=64)
    fencing_token: int = Field(ge=1)


@router.post("/agent/v2/attempts/checkpoint-key", tags=["AgentV2"])
def api_v2_checkpoint_key(req: CheckpointKeyRequest, request: Request, response: Response):
    """The attempt's checkpoint key, for the host running it under a live lease.

    Issued on the first request and the same key after, until it is erased;
    then a new one. 409 ``fencing_violation`` = authority is gone; 409
    ``checkpoint_key_refused`` = the attempt is not running under a live lease.
    """
    _require_agent_auth(request, host_id=req.host_id)
    try:
        key = run_transaction(
            lambda c: issue_checkpoint_key(
                c,
                job_id=req.job_id,
                attempt_id=req.attempt_id,
                host_id=req.host_id,
                fencing_token=req.fencing_token,
            ),
            what="v2_checkpoint_key",
        )
    except LeaseError as exc:  # FencingViolation, CheckpointKeyRefused
        raise _lease_conflict(exc)
    response.headers["Cache-Control"] = "no-store"
    return {"key": key}


class CheckpointKeyEraseRequest(CheckpointKeyRequest):
    reason: str = Field(min_length=1, max_length=4096)
    blob_sha256: str | None = Field(default=None, max_length=128)


@router.post("/agent/v2/attempts/checkpoint-key/erase", tags=["AgentV2"])
def api_v2_checkpoint_key_erase(req: CheckpointKeyEraseRequest, request: Request):
    """A host attests it deleted its checkpoint image; the key is erased.

    Needs the attempt to be this host's under this fence, not a live lease: a
    host must be able to attest deletion for an attempt it already lost.
    Idempotent; the first erasure's time and reason are kept.
    """
    _require_agent_auth(request, host_id=req.host_id)
    try:
        erased_now = run_transaction(
            lambda c: erase_checkpoint_key_for_host(
                c,
                job_id=req.job_id,
                attempt_id=req.attempt_id,
                host_id=req.host_id,
                fencing_token=req.fencing_token,
                reason=req.reason,
            ),
            what="v2_checkpoint_key_erase",
        )
    except LeaseError as exc:  # FencingViolation
        raise _lease_conflict(exc)
    log.info(
        "checkpoint deletion attested job=%s attempt=%s host=%s key_erased_now=%s blob_sha256=%r",
        req.job_id,
        req.attempt_id[:8],
        req.host_id,
        erased_now,
        req.blob_sha256,
    )
    return {"erased": True}


# ── Per-host credential rotation (§19.2) ─────────────────────────────


@router.post("/agent/v2/tokens/rotate", tags=["AgentV2"])
def api_v2_token_rotate(request: Request):
    """Exchange this host's current agent token for a fresh one.

    Authenticated *by the token being rotated* — the caller proves
    possession, so no operator step is needed for routine renewal. The
    old token becomes ``superseded`` with a bounded grace window rather
    than being revoked, so a worker that crashes between receiving the
    new secret and persisting it can still authenticate with the old one
    and retry. The plaintext secret is returned exactly once.
    """
    from control_plane.agent_tokens import (
        TokenRejected,
        host_tokens_enabled,
        looks_like_host_token,
        rotate_token,
    )
    from routes.agent import _bearer_credential

    if not host_tokens_enabled():
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "code": "host_tokens_disabled",
                    "message": "Per-host agent tokens are not enabled",
                }
            },
        )

    credential = _bearer_credential(request)
    if not looks_like_host_token(credential):
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "code": "host_token_required",
                    "message": "Rotation must be authenticated with the current host token",
                }
            },
        )

    client_ip = _get_real_client_ip(request)
    try:
        issued = run_transaction(
            lambda c: rotate_token(c, str(credential), client_ip=client_ip),
            what="v2_token_rotate",
        )
    except TokenRejected as exc:
        raise HTTPException(
            status_code=401,
            detail={"error": {"code": "host_token_rejected", "message": exc.reason}},
        ) from exc

    return {
        "ok": True,
        "host_id": issued.host_id,
        "token": issued.secret,
        "token_id": issued.token_id,
        "token_prefix": issued.prefix,
        "expires_at": issued.expires_at.isoformat(),
    }


# ── A stopped run's disk (control_plane/disk_store.py) ───────────────


class DiskStoreRequest(BaseModel):
    """The host's stopped run of an instance, and what happened to its disk."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1, max_length=128)
    attempt_id: str = Field(min_length=1, max_length=64)
    host_id: str = Field(min_length=1, max_length=128)
    fencing_token: int = Field(ge=1)
    digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    detail: str = Field(default="", max_length=500)


def _disk_refused(exc) -> HTTPException:
    status = 503 if exc.code == "disk_registry_off" else 409
    return HTTPException(
        status_code=status, detail={"error": {"code": exc.code, "message": str(exc)}}
    )


@router.post("/agent/v2/disks/grant", tags=["AgentV2"])
def api_v2_disk_grant(req: DiskStoreRequest, request: Request, response: Response):
    """A token to push the disk of this host's stopped run to the disk registry."""
    from control_plane.disk_store import DiskStoreRefused, push_grant

    _require_agent_auth(request, host_id=req.host_id)
    try:
        grant = run_transaction(
            lambda c: push_grant(
                c,
                job_id=req.job_id,
                attempt_id=req.attempt_id,
                fencing_token=req.fencing_token,
                host_id=req.host_id,
            ),
            what="v2_disk_grant",
        )
    except DiskStoreRefused as exc:
        raise _disk_refused(exc)
    response.headers["Cache-Control"] = "no-store"
    return {"ok": True, **grant}


@router.post("/agent/v2/disks/stored", tags=["AgentV2"])
def api_v2_disk_stored(req: DiskStoreRequest, request: Request):
    """The host pushed its stopped run's disk; the registry's manifest says what is held."""
    from control_plane.disk_store import (
        DiskStoreRefused,
        caller_attempt_number,
        discard_unrecorded,
        prepare_stored_report,
        read_manifest,
        record_push,
        registry,
        run_repository,
    )

    _require_agent_auth(request, host_id=req.host_id)
    reg = registry()
    if reg is None or not req.digest:
        raise _disk_refused(
            DiskStoreRefused(
                "disk_registry_off" if reg is None else "digest_invalid",
                "no disk registry is configured" if reg is None else "a digest is required",
            )
        )
    digest = req.digest
    try:
        prepared = run_transaction(
            lambda c: prepare_stored_report(
                c,
                job_id=req.job_id,
                attempt_id=req.attempt_id,
                fencing_token=req.fencing_token,
                host_id=req.host_id,
                digest=digest,
            ),
            what="v2_disk_stored_prepare",
        )
    except DiskStoreRefused as exc:
        if exc.code in ("run_not_latest", "run_not_stopped"):
            # The attempt is this host's own (its host and fence matched
            # before those refusals), so what it pushed sits in its run's
            # repository and nothing holds it: remove it.
            number = run_transaction(
                lambda c: caller_attempt_number(
                    c, job_id=req.job_id, attempt_id=req.attempt_id, host_id=req.host_id
                ),
                what="v2_disk_stored_cleanup_lookup",
            )
            if number is not None:
                discard_unrecorded(reg, req.job_id, digest, attempt_number=number)
        raise _disk_refused(exc)
    if not isinstance(prepared, int):
        return {"ok": True, "disk_id": prepared.disk_id, "size_bytes": prepared.size_bytes}
    number = prepared
    try:
        size = read_manifest(reg, run_repository(req.job_id, number), digest)
    except DiskStoreRefused as exc:
        raise _disk_refused(exc)
    try:
        disk = run_transaction(
            lambda c: record_push(
                c,
                job_id=req.job_id,
                attempt_id=req.attempt_id,
                fencing_token=req.fencing_token,
                host_id=req.host_id,
                digest=digest,
                size_bytes=size,
            ),
            what="v2_disk_stored",
        )
    except DiskStoreRefused as exc:
        if exc.code in ("run_not_stopped", "run_not_latest", "disk_refused"):
            # The run was this host's, and nothing holds what it pushed: remove
            # it, so no image outlives its record.
            discard_unrecorded(reg, req.job_id, digest, attempt_number=number)
        raise _disk_refused(exc)
    return {"ok": True, "disk_id": disk.disk_id, "size_bytes": disk.size_bytes}


@router.post("/agent/v2/disks/progress", tags=["AgentV2"])
def api_v2_disk_progress(req: DiskStoreRequest, request: Request):
    """The host is still storing (or queued to store) its stopped run's disk."""
    from control_plane.disk_store import DiskStoreRefused, renew_store

    _require_agent_auth(request, host_id=req.host_id)
    try:
        run_transaction(
            lambda c: renew_store(
                c,
                job_id=req.job_id,
                attempt_id=req.attempt_id,
                fencing_token=req.fencing_token,
                host_id=req.host_id,
            ),
            what="v2_disk_progress",
        )
    except DiskStoreRefused as exc:
        raise _disk_refused(exc)
    return {"ok": True}


@router.post("/agent/v2/disks/failed", tags=["AgentV2"])
def api_v2_disk_failed(req: DiskStoreRequest, request: Request):
    """The host could not store its stopped run's disk and keeps the container."""
    from control_plane.disk_store import DiskStoreRefused, record_failure

    _require_agent_auth(request, host_id=req.host_id)
    try:
        run_transaction(
            lambda c: record_failure(
                c,
                job_id=req.job_id,
                attempt_id=req.attempt_id,
                fencing_token=req.fencing_token,
                host_id=req.host_id,
                detail=req.detail,
            ),
            what="v2_disk_failed",
        )
    except DiskStoreRefused as exc:
        raise _disk_refused(exc)
    return {"ok": True}
