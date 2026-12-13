"""Routes: serverless inference endpoints."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
import hashlib
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from routes._deps import (
    _effective_billing_customer_id,
    _canonical_owner_id,
    _get_current_user,
    _launch_plan_required,
    _require_auth,
    _require_scope,
    _require_serverless_endpoint_access,
    _require_serverless_endpoint_write,
    _require_serverless_feature,
    _require_team_instance_write,
    _resolve_serverless_endpoint_auth,
    _serverless_owner_ids_readable,
    _serverless_scope_owner_id,
    _user_has_serverless_feature,
    _user_team_id,
    broadcast_sse,
    otel_span,
)
from serverless.observability import resolve_correlation_id
from serverless import job_plans
from serverless.keys import create_endpoint_key, validate_key
from serverless.limits import (
    QueueFullError,
    RateLimitExceeded,
    check_key_rate_limit,
    check_queue_capacity,
    rate_limit_headers,
)
from serverless.webhooks import validate_webhook_url
from serverless.openai_proxy import (
    OpenAIProxyError,
    accrue_proxy_token_usage,
    async_proxy_stream_lines,
    content_events_in_line,
    extract_usage_from_response,
    extract_usage_from_stream_line,
    async_proxy_chat_completions,
    stream_line_for_client,
    upstream_stream_body,
    proxy_request,
    worker_base_url,
)
from serverless.env_secrets import encrypt_env_for_storage, payload_byte_size, redact_env_for_api
from serverless.repo import (
    EndpointCreate,
    ServerlessRepo,
    WORKER_STATE_BOOTING,
    WORKER_STATE_DRAINING,
    WORKER_STATE_ERROR,
    WORKER_STATE_IDLE,
    WORKER_STATE_READY,
)
from money import CURRENCY, round_to_micro
from serverless.batch_api import create_batch, enqueue_batch_requests, get_batch
from serverless.metering import pricing_for_endpoint, token_pricing_quote
from serverless.service import ServerlessService, WalletPreflightError, get_serverless_service
from serverless.slo import enrich_usage_with_slo
from serverless.streams import (
    SSE_RESPONSE_HEADERS,
    async_live_job_stream,
    format_error_chunk,
    iter_job_stream,
)

router = APIRouter()


def _svc() -> ServerlessService:
    return get_serverless_service()


def _repo() -> ServerlessRepo:
    return ServerlessRepo()


def _serialize_endpoint(ep: dict) -> dict:
    eid = str(ep.get("endpoint_id") or "")
    from serverless.vanity import (
        clean_endpoint_display_name,
        endpoint_vanity_slug,
        vanity_invoke_path,
    )

    clean_name = clean_endpoint_display_name(str(ep.get("name") or ""))
    slug = endpoint_vanity_slug(clean_name, eid)
    invoke_path = vanity_invoke_path(eid, slug)
    return {
        "endpoint_id": eid,
        "owner_id": ep.get("owner_id"),
        "name": clean_name,
        "mode": ep.get("mode"),
        "managed_engine": ep.get("managed_engine") or "vllm",
        "vanity_slug": slug,
        "invoke_path": invoke_path,
        "model_id": ep.get("model_ref"),
        "model_name": ep.get("model_ref"),
        "model_ref": ep.get("model_ref"),
        "model_revision": ep.get("model_revision"),
        "gpu_type": ep.get("gpu_tier"),
        "gpu_tier": ep.get("gpu_tier"),
        "gpu_count": ep.get("gpu_count"),
        "region": ep.get("region"),
        "docker_image": ep.get("image_ref"),
        "image_ref": ep.get("image_ref"),
        "startup_command": ep.get("startup_command"),
        "lora_adapters": ep.get("lora_adapters") or [],
        "http_port": ep.get("http_port"),
        "health_check_path": ep.get("health_check_path"),
        "health_endpoint": ep.get("health_check_path"),
        "status": ep.get("status"),
        "min_workers": ep.get("min_workers"),
        "max_workers": ep.get("max_workers"),
        "max_concurrency": ep.get("max_concurrency"),
        "idle_timeout_sec": ep.get("idle_timeout_sec"),
        "scaling_policy_type": ep.get("scaling_policy_type"),
        "scaling_policy_value": ep.get("scaling_policy_value"),
        "execution_mode": ep.get("execution_mode") or "sync",
        "queue_timeout_sec": ep.get("queue_timeout_sec") or 120,
        "total_requests": int(ep.get("total_requests") or 0),
        "total_gpu_seconds": int(ep.get("total_gpu_seconds") or 0),
        "total_cost_cad": float(ep.get("total_cost_cad") or 0),
        "created_at": ep.get("created_at"),
        "updated_at": ep.get("updated_at"),
        "openai_base_url": f"{invoke_path}/openai/v1" if eid else "",
        "pricing": pricing_for_endpoint(ep),
    }


# ── Management models ────────────────────────────────────────────────


class ServerlessEndpointCreate(BaseModel):
    name: str = ""
    mode: str = "preset"
    managed_engine: str = "vllm"
    model_name: str = ""
    model_ref: str = ""
    model_revision: str = Field(default="main", pattern=r"^(main|[0-9a-f]{40})$")
    image_ref: str = ""
    docker_image: str = ""
    source_type: str = ""
    source_ref: str = ""
    source_ref_branch: str = "main"
    gpu_type: str = ""
    gpu_tier: str = ""
    gpu_count: int = Field(1, ge=1, le=8)
    region: str = ""
    min_workers: int = Field(1, ge=0, le=32)
    max_workers: int = Field(3, ge=1, le=32)
    max_concurrency: int = Field(1, ge=1, le=256)
    idle_timeout_sec: int = Field(60, ge=60, le=86400)
    scaledown_window_sec: int | None = None
    scaling_policy_type: str = "queue_request_count"
    scaling_policy_value: int = Field(1, ge=1)
    execution_mode: str = "sync"
    queue_timeout_sec: int = Field(120, ge=1, le=3600)
    startup_command: str = ""
    http_port: int = Field(8080, ge=1, le=65535)
    health_check_path: str = "/health"
    health_endpoint: str = ""
    cuda_version: str = "12.4"
    request_timeout_sec: int = Field(120, ge=10, le=3600)
    max_request_bytes: int = Field(10_485_760, ge=1024, le=52_428_800)
    env: dict[str, str] = Field(default_factory=dict)
    lora_adapters: list[dict[str, str]] = Field(default_factory=list)


class ServerlessEndpointPatch(BaseModel):
    name: str | None = None
    min_workers: int | None = Field(None, ge=0, le=32)
    max_workers: int | None = Field(None, ge=1, le=32)
    max_concurrency: int | None = Field(None, ge=1, le=256)
    idle_timeout_sec: int | None = Field(None, ge=60, le=86400)
    scaling_policy_type: str | None = None
    scaling_policy_value: int | None = Field(None, ge=1)
    execution_mode: str | None = None
    queue_timeout_sec: int | None = Field(None, ge=1, le=3600)
    request_timeout_sec: int | None = Field(None, ge=10, le=3600)
    max_queue_size: int | None = Field(None, ge=1, le=10_000)
    keep_warm: bool | None = None


class RunJobRequest(BaseModel):
    input: dict[str, Any] = Field(default_factory=dict)
    webhook: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    max_tokens: int = Field(512, ge=1, le=32768)
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    top_p: float | None = Field(None, ge=0.0, le=1.0)
    response_format: dict[str, Any] | None = None
    # Standard OpenAI chat fields the worker accepts as written. Clients and
    # frameworks send these routinely; refusing them broke ordinary calls.
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    seed: int | None = None
    presence_penalty: float | None = Field(None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(None, ge=-2.0, le=2.0)
    logprobs: bool | None = None
    top_logprobs: int | None = Field(None, ge=0, le=20)
    logit_bias: dict[str, float] | None = None
    # One answer per request: the limit and the token reservation count one.
    n: int | None = Field(None, ge=1, le=1)
    # Accepted and never forwarded. An end-user id is the caller's, not the
    # host's.
    user: str | None = None
    # OpenAI's newer name for max_tokens. It becomes max_tokens, so the limit
    # and the reservation read one number.
    max_completion_tokens: int | None = Field(None, ge=1, le=32768)

    @model_validator(mode="after")
    def _one_token_limit(self) -> "ChatCompletionRequest":
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        return self

    def upstream_payload(self) -> dict[str, Any]:
        """The body the worker receives: no unset fields, no caller identity."""
        return self.model_dump(exclude_none=True, exclude={"user", "max_completion_tokens"})


def _reject_unsupported_chat_fields(body: ChatCompletionRequest) -> None:
    """Fields the worker is given are kept. Anything else is a 400, not a drop."""
    unknown = sorted((body.model_extra or {}).keys())
    if not unknown:
        return
    raise HTTPException(
        400,
        detail={
            "error": {
                "code": "unsupported_field",
                "message": "Unsupported chat fields: " + ", ".join(unknown),
                "fields": unknown,
            }
        },
    )


class ApiKeyCreateRequest(BaseModel):
    name: str = "default"
    scopes: str = "inference:write"
    rate_limit_rpm: int = Field(60, ge=1, le=10_000)


def _body_to_endpoint_create(
    body: ServerlessEndpointCreate,
    owner_id: str,
    *,
    env_already_encrypted: bool = False,
    action_plan_id: str | None = None,
) -> EndpointCreate:
    from host_metadata import normalize_region
    from serverless.vanity import clean_endpoint_display_name

    model_ref = (body.model_ref or body.model_name or "").strip()
    image_ref = (body.image_ref or body.docker_image or "").strip()
    gpu_tier = (body.gpu_tier or body.gpu_type or "").strip()
    health = (body.health_check_path or body.health_endpoint or "/health").strip()
    if health and not health.startswith("/"):
        health = f"/{health}"
    idle = body.idle_timeout_sec
    if body.scaledown_window_sec is not None:
        idle = body.scaledown_window_sec
    managed = (body.managed_engine or "vllm").strip().lower() or "vllm"
    execution_mode = (body.execution_mode or "sync").strip().lower()
    if execution_mode not in {"sync", "async"}:
        execution_mode = "sync"
    return EndpointCreate(
        owner_id=owner_id,
        name=clean_endpoint_display_name(body.name),
        mode=body.mode,
        managed_engine=managed,
        model_ref=model_ref,
        model_revision=body.model_revision,
        image_ref=image_ref,
        source_type=(body.source_type or "").strip(),
        source_ref=(body.source_ref or "").strip(),
        source_ref_branch=(body.source_ref_branch or "main").strip() or "main",
        gpu_tier=gpu_tier,
        gpu_count=body.gpu_count,
        region=normalize_region(body.region),
        min_workers=body.min_workers,
        max_workers=body.max_workers,
        max_concurrency=body.max_concurrency,
        idle_timeout_sec=idle,
        scaling_policy_type=body.scaling_policy_type,
        scaling_policy_value=body.scaling_policy_value,
        execution_mode=execution_mode,
        queue_timeout_sec=body.queue_timeout_sec,
        startup_command=body.startup_command,
        http_port=body.http_port,
        health_check_path=health,
        cuda_version=body.cuda_version,
        request_timeout_sec=body.request_timeout_sec,
        max_request_bytes=body.max_request_bytes,
        env=body.env if env_already_encrypted else encrypt_env_for_storage(body.env),
        lora_adapters=body.lora_adapters,
        action_plan_id=action_plan_id,
    )


def _get_endpoint_for_user(endpoint_id: str, user: dict) -> dict:
    ep = _repo().get_endpoint(endpoint_id)
    if not ep:
        raise HTTPException(404, "Endpoint not found")
    _require_serverless_feature(user=user, owner_id=str(ep["owner_id"]))
    _require_serverless_endpoint_access(user, ep)
    return ep


def _run_rate_limit(key_row: dict | None) -> dict[str, str]:
    if not key_row:
        return {}
    info = check_key_rate_limit(
        str(key_row["key_id"]),
        int(key_row.get("rate_limit_rpm") or 60),
    )
    return rate_limit_headers(info)


def _check_dashboard_test_rate_limit(owner_id: str) -> dict[str, str]:
    """Bound free dashboard test traffic per billing owner."""
    rpm = max(1, int(os.environ.get("XCELSIOR_SERVERLESS_DASHBOARD_TEST_RPM", "10")))
    info = check_key_rate_limit(f"dashboard-test:{owner_id}", rpm)
    return rate_limit_headers(info)


def _preflight_dashboard_test(ep: dict) -> dict[str, str]:
    owner_id = str(ep["owner_id"])
    try:
        ServerlessService.wallet_preflight(owner_id)
        return _check_dashboard_test_rate_limit(owner_id)
    except WalletPreflightError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc
    except RateLimitExceeded as exc:
        raise HTTPException(
            429,
            detail={
                "error": {"code": "rate_limited", "message": "Dashboard test rate limit exceeded"}
            },
            headers=rate_limit_headers(exc.info),
        ) from exc


def _check_payload_size(payload: dict[str, Any], ep: dict) -> None:
    limit = int(ep.get("max_request_bytes") or 10_485_760)
    size = payload_byte_size(payload)
    if size > limit:
        raise HTTPException(
            413,
            detail={
                "error": {
                    "code": "payload_too_large",
                    "message": f"Request payload {size} bytes exceeds limit {limit}",
                }
            },
        )


def _require_reusable_endpoint(ep: dict) -> None:
    if ep.get("single_run"):
        raise HTTPException(409, "This endpoint is reserved for its approved inference job.")


def _check_endpoint_budget(ep: dict) -> None:
    """Server-side spend ceiling (§4.2/§15.3, B3.2) — no per-request approval.

    When the endpoint's accrued cost (settled + unbilled) reaches its
    ``spend_limit_cad``, invocations are denied with a typed problem instead of
    a human approval click or an unbounded bill. NULL limit = uncapped.
    """
    limit = ep.get("spend_limit_cad")
    if limit is None:
        return
    try:
        limit_f = float(limit)
    except (TypeError, ValueError):
        return
    accrued = float(ep.get("total_cost_cad") or 0.0) + float(
        ep.get("unbilled_token_cost_cad") or 0.0
    )
    if accrued >= limit_f:
        raise HTTPException(
            402,
            detail={
                "error": {
                    "code": "budget_exhausted",
                    "message": (
                        f"Endpoint spend limit reached: accrued ${accrued:.2f} of "
                        f"${limit_f:.2f} CAD. Raise the endpoint budget to resume."
                    ),
                    "accrued_cad": round_to_micro(accrued),
                    "spend_limit_cad": round_to_micro(limit_f),
                }
            },
        )


def _enqueue_serverless_job(
    *,
    endpoint_id: str,
    owner_id: str,
    payload: dict[str, Any],
    ep: dict,
    idempotency_key: str | None,
    webhook_url: str | None,
    billing_exempt: bool = False,
) -> tuple[dict, dict[str, str]]:
    _require_reusable_endpoint(ep)
    _check_payload_size(payload, ep)
    _check_endpoint_budget(ep)
    check_queue_capacity(_repo(), endpoint_id, ep)
    job = _repo().enqueue_job(
        endpoint_id,
        owner_id,
        payload,
        idempotency_key=idempotency_key,
        webhook_url=webhook_url,
        billing_exempt=billing_exempt,
    )
    return job, {}


def _warm_worker_row(endpoint_id: str) -> dict | None:
    """Return a ready worker row for OpenAI proxy routing.

    When ``XCELSIOR_TEST_FAKE_VLLM_PORT`` is set (test env only), skip DB lookup
    and route to the in-process fake vLLM upstream on that port.
    """
    fake_port = os.environ.get("XCELSIOR_TEST_FAKE_VLLM_PORT", "").strip()
    if fake_port and os.environ.get("XCELSIOR_ENV") == "test":
        try:
            port = int(fake_port)
        except ValueError:
            port = 0
        if port > 0:
            return {
                "worker_id": "swk-fake-vllm",
                "host_ip": "127.0.0.1",
                "job_payload": {"http_ports": {"8080": port}},
            }
    live_port = os.environ.get("XCELSIOR_LIVE_VLLM_PORT", "").strip()
    if live_port and os.environ.get("XCELSIOR_ENV") == "test":
        try:
            port = int(live_port)
        except ValueError:
            port = 0
        if port > 0:
            return {
                "worker_id": "swk-live-vllm",
                "host_ip": "127.0.0.1",
                "job_payload": {"http_ports": {"8080": port}},
            }
    repo = _repo()
    ep = repo.get_endpoint(endpoint_id)
    if not ep:
        return None
    worker = repo.find_ready_worker_with_capacity(endpoint_id, int(ep.get("max_concurrency") or 1))
    if not worker:
        return None
    row = repo.get_worker_job_row(str(worker["worker_id"]))
    candidate = row if row else worker
    if worker_base_url(candidate, int(ep.get("http_port") or 8080)):
        return candidate
    return None


def _warm_summary(endpoint_id: str, *, ensure: bool = False, billable: bool = True) -> dict:
    if _warm_worker_row(endpoint_id):
        workers = _repo().list_workers(endpoint_id) if _repo().get_endpoint(endpoint_id) else []
        return {
            "endpoint_id": endpoint_id,
            "state": "ready",
            "ready_count": max(
                1,
                sum(
                    1
                    for w in workers
                    if str(w.get("state") or "") in (WORKER_STATE_READY, WORKER_STATE_IDLE)
                ),
            ),
            "booting_count": sum(
                1 for w in workers if str(w.get("state") or "") == WORKER_STATE_BOOTING
            ),
            "active_count": sum(
                1
                for w in workers
                if str(w.get("state") or "")
                in (
                    WORKER_STATE_BOOTING,
                    WORKER_STATE_READY,
                    WORKER_STATE_IDLE,
                    WORKER_STATE_DRAINING,
                )
            ),
            "workers": workers,
        }
    if ensure:
        return _svc().warm_endpoint(endpoint_id, billable=billable)
    workers = _repo().list_workers(endpoint_id) if _repo().get_endpoint(endpoint_id) else []
    ready_count = sum(
        1 for w in workers if str(w.get("state") or "") in (WORKER_STATE_READY, WORKER_STATE_IDLE)
    )
    booting_count = sum(1 for w in workers if str(w.get("state") or "") == WORKER_STATE_BOOTING)
    active_count = sum(
        1
        for w in workers
        if str(w.get("state") or "")
        in (WORKER_STATE_BOOTING, WORKER_STATE_READY, WORKER_STATE_IDLE, WORKER_STATE_DRAINING)
    )
    error_count = sum(1 for w in workers if str(w.get("state") or "") == WORKER_STATE_ERROR)
    state = (
        "ready"
        if ready_count
        else "booting" if booting_count else "failed" if error_count else "scaled_down"
    )
    return {
        "endpoint_id": endpoint_id,
        "state": state,
        "ready_count": ready_count,
        "booting_count": booting_count,
        "active_count": active_count,
        "workers": workers,
    }


def _wait_for_warm_worker(
    endpoint_id: str,
    ep: dict,
    *,
    ensure: bool = True,
    billable: bool = True,
) -> tuple[dict | None, dict]:
    timeout = min(
        float(ep.get("queue_timeout_sec") or ep.get("request_timeout_sec") or 120),
        float(ep.get("request_timeout_sec") or 120),
        45.0,
    )
    deadline = time.time() + max(1.0, timeout)
    summary = _warm_summary(endpoint_id, ensure=ensure, billable=billable)
    worker_row = _warm_worker_row(endpoint_id)
    while not worker_row and time.time() < deadline:
        try:
            _svc().reconcile_endpoint(endpoint_id)
        except Exception:
            pass
        worker_row = _warm_worker_row(endpoint_id)
        if worker_row:
            summary = _warm_summary(endpoint_id, ensure=False)
            break
        summary = _warm_summary(endpoint_id, ensure=False)
        time.sleep(0.5)
    return worker_row, summary


async def _wait_for_warm_worker_async(
    endpoint_id: str,
    ep: dict,
    *,
    ensure: bool = True,
    billable: bool = True,
) -> tuple[dict | None, dict]:
    """The warm wait used by async routes. Sleeps without holding the loop."""
    timeout = min(
        float(ep.get("queue_timeout_sec") or ep.get("request_timeout_sec") or 120),
        float(ep.get("request_timeout_sec") or 120),
        45.0,
    )
    deadline = time.time() + max(1.0, timeout)
    summary = _warm_summary(endpoint_id, ensure=ensure, billable=billable)
    worker_row = _warm_worker_row(endpoint_id)
    while not worker_row and time.time() < deadline:
        try:
            _svc().reconcile_endpoint(endpoint_id)
        except Exception:
            pass
        worker_row = _warm_worker_row(endpoint_id)
        if worker_row:
            summary = _warm_summary(endpoint_id, ensure=False)
            break
        summary = _warm_summary(endpoint_id, ensure=False)
        await asyncio.sleep(0.5)
    return worker_row, summary


# ── Management API ───────────────────────────────────────────────────


@router.get("/api/v2/serverless/enabled", tags=["Serverless"])
def api_serverless_enabled(request: Request):
    """Feature-flag probe for dashboard rollout (session optional)."""
    from serverless.feature import serverless_feature_status

    user = _get_current_user(request)
    owner_id = _serverless_scope_owner_id(user) if user else None
    return {"ok": True, **serverless_feature_status(owner_id=owner_id)}


class GitHubResolveRequest(BaseModel):
    source_ref: str
    source_ref_branch: str = "main"


@router.post("/api/v2/serverless/github/resolve", tags=["Serverless"])
def api_serverless_github_resolve(body: GitHubResolveRequest, request: Request):
    """Resolve a GitHub repo URL to the default GHCR image reference."""
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    from serverless.github_deploy import GitHubSourceError, resolve_github_image

    try:
        image = resolve_github_image(body.source_ref, ref=body.source_ref_branch)
    except GitHubSourceError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True, "image_ref": image, "source_type": "github"}


@router.post("/api/v2/serverless/endpoints", tags=["Serverless"])
def api_serverless_create_endpoint(body: ServerlessEndpointCreate, request: Request):
    user = _require_auth(request)
    _require_serverless_feature(user=user)
    _require_scope(user, "inference:write")
    _require_team_instance_write(user)
    if _launch_plan_required(user):
        # The rule `POST /instance` already holds, on the other route that
        # starts billed compute. An endpoint bills worker-seconds, so an agent
        # key, or any credential under a spend envelope, that created one here
        # skipped the plan its owner would otherwise have approved.
        from routes.problem import ProblemException

        raise ProblemException(
            status=409,
            code="launch_plan_required",
            detail=(
                "This credential creates serverless endpoints through an approved plan: "
                "POST /api/v1/serverless/endpoint-plans, have it approved, then POST "
                "/api/v1/serverless/endpoint-plans/{plan_id}/execute."
            ),
            extra={"endpoint_plans": "/api/v1/serverless/endpoint-plans"},
        )
    try:
        ep = _svc().create_endpoint(
            _body_to_endpoint_create(body, _serverless_scope_owner_id(user))
        )
        return {"ok": True, "endpoint": _serialize_endpoint(ep)}
    except WalletPreflightError as e:
        raise HTTPException(e.status_code, e.message)
    except ValueError as e:
        raise HTTPException(400, str(e))


def _serverless_plan_principal(user: dict):
    from control_plane.launch.service import Principal

    return Principal(
        principal_id=_canonical_owner_id(user),
        tenant_id=_effective_billing_customer_id(user),
        client_id=user.get("client_id"),
        team_id=_user_team_id(user),
        scopes=tuple(user.get("scopes") or ()),
    )


class ServerlessJobPlanCreate(RunJobRequest):
    endpoint_id: str = Field(min_length=1, max_length=160)
    max_cost_micros: int | None = Field(default=None, strict=True, ge=1, le=(1 << 53) - 1)


@router.post("/api/v1/serverless/job-plans", tags=["Serverless"])
def api_prepare_serverless_job(body: ServerlessJobPlanCreate, request: Request):
    """Prepare one inference request and its wallet spending cap for approval."""
    user = _require_auth(request)
    _require_scope(user, *job_plans.REQUIRED_SCOPES)
    ep = _get_endpoint_for_user(body.endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    _require_reusable_endpoint(ep)
    _check_payload_size(body.input, ep)
    key = request.headers.get("Idempotency-Key")
    if key:
        try:
            key = str(uuid.UUID(key))
        except ValueError as exc:
            raise HTTPException(422, "The request key must be a UUID") from exc
    return job_plans.prepare(
        _serverless_plan_principal(user),
        ep,
        payload=body.input,
        webhook_url=validate_webhook_url(body.webhook or ""),
        max_cost_micros=body.max_cost_micros,
        request_key=key,
    )


@router.post("/api/v1/serverless/job-plans/{plan_id}/execute", tags=["Serverless"])
def api_execute_serverless_job(plan_id: uuid.UUID, request: Request):
    """Enqueue the approved request once and return its job and run endpoint IDs."""
    user = _require_auth(request)
    _require_scope(user, *job_plans.REQUIRED_SCOPES)
    _require_serverless_feature(user=user)
    _require_team_instance_write(user)
    return job_plans.execute(_serverless_plan_principal(user), str(plan_id), _repo())


@router.post("/api/v1/serverless/endpoint-plans", tags=["Serverless"])
def api_v1_serverless_endpoint_plan(body: ServerlessEndpointCreate, request: Request):
    """Persist an encrypted, server-bound approval plan for endpoint spend."""
    from control_plane.db import control_plane_transaction
    from control_plane.launch import action_plans as plans_repo
    from control_plane.launch.service import (
        DEFAULT_TOLERANCE_BPS,
        decide_approval,
        plan_ttl_sec,
    )
    from serverless.cache import estimate_model_cache_storage, needs_nfs_model_cache
    from serverless.metering import pricing_for_endpoint

    user = _require_auth(request)
    _require_serverless_feature(user=user)
    _require_scope(user, "inference:write")
    _require_team_instance_write(user)
    principal = _serverless_plan_principal(user)
    try:
        # A plan for a GPU that cannot hold the model would be approved, then
        # fail every worker boot; refuse it while the user is still deciding.
        spec = _body_to_endpoint_create(body, principal.principal_id, env_already_encrypted=True)
        ServerlessService.validate_endpoint_spec(spec)
        ServerlessService.check_gpu_fits(spec)
    except ValueError as e:
        raise HTTPException(400, str(e))

    canonical = body.model_dump()
    canonical["env"] = encrypt_env_for_storage(body.env)
    # Only an endpoint that will get an NFS cache volume is quoted its storage;
    # a managed vLLM engine keeps its cache on the host, at no charge.
    cache_storage = (
        estimate_model_cache_storage(spec.region)
        if needs_nfs_model_cache(
            mode=spec.mode, managed_engine=spec.managed_engine, model_ref=spec.model_ref
        )
        else None
    )
    if cache_storage is not None:
        canonical["model_cache_storage"] = cache_storage
    canonical_json = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    canonical_hash = hashlib.sha256(canonical_json.encode()).hexdigest()
    pricing = pricing_for_endpoint(canonical)
    hourly = float(pricing.get("rate_per_hour_cad") or 0) * max(1, int(body.gpu_count))
    # The approved maximum is one hour at max workers; actual metering remains
    # worker-seconds and durable wallet enforcement remains PostgreSQL-owned.
    estimate_micros = int(round(hourly * max(1, int(body.max_workers)) * 1_000_000))
    policy_spec = {
        "gpu_model": body.gpu_tier or body.gpu_type,
        "region": body.region,
        "runtime_seconds": 3600,
        "security_mode": "serverless",
    }
    with control_plane_transaction() as conn:
        policy = plans_repo.load_client_policy(
            conn, client_id=principal.client_id, tenant_id=principal.tenant_id
        )
        # Same decision the instance preview makes, rolling ceilings included,
        # so an endpoint cannot self-approve past a daily ceiling an instance
        # launch would have been stopped at.
        decision = decide_approval(
            policy,
            policy_spec,
            estimate_micros=estimate_micros,
            client_id=principal.client_id,
            tenant_id=principal.tenant_id,
        )
        plan = plans_repo.create_quoted_plan(
            conn,
            action_type="create_serverless_endpoint",
            principal_id=principal.principal_id,
            client_id=principal.client_id,
            tenant_id=principal.tenant_id,
            team_id=principal.team_id,
            canonical_args=canonical,
            canonical_args_hash=canonical_hash,
            spec_hash=canonical_hash,
            quote_id=f"serverless:{canonical_hash[:20]}",
            pricing_version=str(pricing.get("pricing_version") or "serverless-v1"),
            estimate_micros=estimate_micros,
            currency=CURRENCY,
            price_tolerance_bps=DEFAULT_TOLERANCE_BPS,
            required_scopes=["inference:write"],
            approval_mode=decision.approval_mode,
            ttl_sec=plan_ttl_sec(),
        )
    from control_plane.launch.approval_notice import ask_owner

    ask_owner(plan)
    plan_id = str(plan["plan_id"])
    public_spec = dict(canonical)
    public_spec.pop("model_cache_storage", None)
    public_spec["env"] = redact_env_for_api(canonical["env"])
    return {
        "ok": True,
        "preview": True,
        "plan_id": plan_id,
        "approval_state": plan["status"],
        # Who approves it, and why, as the instance preview reports: a caller
        # under a spend envelope learns here whether the plan approves itself
        # or waits for a person, instead of finding out from a refused approve.
        "approval_mode": decision.approval_mode,
        "policy": decision.as_dict(),
        "canonical_spec": public_spec,
        "estimate": {
            **pricing,
            "approved_max_micros": estimate_micros,
            "currency": CURRENCY,
            "model_cache_storage": cache_storage,
        },
        "availability": {"policy_valid": True},
        "approval_url": f"/dashboard/launch-plans/{plan_id}",
        "expires_at": plan["expires_at"].isoformat(),
    }


@router.post("/api/v1/serverless/endpoint-plans/{plan_id}/execute", tags=["Serverless"])
def api_v1_execute_serverless_endpoint_plan(plan_id: str, request: Request):
    """Idempotently create one endpoint for one approved plan."""
    from control_plane.db import control_plane_transaction
    from control_plane.launch import action_plans as plans_repo, spend_counters
    from control_plane.launch.service import LaunchPlanError, PlanConflict, PlanNotFound
    from host_metadata import normalize_region
    from serverless.cache import estimate_model_cache_storage

    user = _require_auth(request)
    _require_serverless_feature(user=user)
    _require_scope(user, "inference:write")
    principal = _serverless_plan_principal(user)
    reservation = None
    with control_plane_transaction() as conn:
        plan = plans_repo.get_plan_for_update(conn, plan_id)
        if not plan or str(plan["tenant_id"]) != principal.tenant_id:
            raise PlanNotFound()
        if plan["action_type"] != "create_serverless_endpoint":
            raise PlanConflict("wrong_action_type", "the plan is not for a serverless endpoint")
        if plan["status"] == "succeeded":
            return {**dict(plan["idempotent_response"]), "idempotent": True}
        if plan["status"] != "approved":
            raise PlanConflict("approval_required", "approve the endpoint plan before execution")
        canonical = dict(plan["canonical_args"])
        digest = hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()
        if digest != plan["canonical_args_hash"]:
            raise PlanConflict("argument_hash_mismatch", "the approved endpoint plan was altered")
        # A plan quoted before managed vLLM caches moved to the host still
        # carries this quote; it still matches, and no volume is made for it.
        quoted_cache = canonical.get("model_cache_storage")
        if quoted_cache is not None and quoted_cache != estimate_model_cache_storage(
            normalize_region(canonical.get("region"))
        ):
            raise PlanConflict("quote_changed", "Model cache pricing changed. Create a fresh plan")
        # A plan its envelope approved spends from that envelope's windows,
        # reserved atomically here exactly as an instance plan's execute does.
        # Endpoint plans were approved against the policy and then never
        # counted, so the hourly and daily ceilings held for instances only.
        if plan.get("approval_method") == "standing_policy":
            policy = plans_repo.load_client_policy(
                conn, client_id=plan.get("client_id"), tenant_id=str(plan["tenant_id"])
            )
            if policy:
                try:
                    reservation = spend_counters.reserve(
                        plan_id=plan_id,
                        client_id=str(plan.get("client_id") or principal.principal_id),
                        tenant_id=str(plan["tenant_id"]),
                        amount_micros=int(plan["estimate_micros"] or 0),
                        hourly_limit_micros=policy.get("hourly_spend_max_micros"),
                        daily_limit_micros=policy.get("daily_spend_max_micros"),
                    )
                except spend_counters.SpendLimitExceeded as exc:
                    raise PlanConflict(f"{exc.window}_spend_limit_exceeded", str(exc)) from exc
                except spend_counters.SpendCounterUnavailable as exc:
                    raise LaunchPlanError(
                        "spend_counter_unavailable",
                        "distributed spend policy is unavailable; refusing execution",
                        status=503,
                    ) from exc

    body = ServerlessEndpointCreate.model_validate(canonical)
    spec = _body_to_endpoint_create(
        body,
        _serverless_scope_owner_id(user),
        env_already_encrypted=True,
        action_plan_id=plan_id,
    )
    try:
        ep = _svc().create_endpoint(spec)
    except WalletPreflightError as e:
        spend_counters.release(reservation)
        raise HTTPException(e.status_code, e.message)
    except ValueError as e:
        spend_counters.release(reservation)
        raise HTTPException(400, str(e))
    except Exception:
        spend_counters.release(reservation)
        raise
    response = {"ok": True, "endpoint": _serialize_endpoint(ep), "plan_id": plan_id}
    with control_plane_transaction() as conn:
        locked = plans_repo.get_plan_for_update(conn, plan_id)
        if locked and locked["status"] == "succeeded":
            return {**dict(locked["idempotent_response"]), "idempotent": True}
        plans_repo.mark_consumed(
            conn,
            plan_id,
            job_id=str(ep["endpoint_id"]),
            wallet_hold_id=None,
            idempotent_response=response,
            idempotency_key=f"serverless-plan:{plan_id}",
        )
    return response


@router.get("/api/v2/serverless/endpoints", tags=["Serverless"])
def api_serverless_list_endpoints(request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    if not _user_has_serverless_feature(user):
        return {"ok": True, "endpoints": []}
    endpoints: list[dict] = []
    seen: set[str] = set()
    for owner_id in sorted(_serverless_owner_ids_readable(user)):
        for ep in _svc().list_endpoints(owner_id):
            eid = str(ep.get("endpoint_id") or "")
            if eid and eid not in seen and not ep.get("single_run"):
                seen.add(eid)
                endpoints.append(_serialize_endpoint(ep))
    return {"ok": True, "endpoints": endpoints}


@router.get("/api/v2/serverless/endpoints/{endpoint_id}", tags=["Serverless"])
def api_serverless_get_endpoint(endpoint_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    ep = _get_endpoint_for_user(endpoint_id, user)
    return {"ok": True, "endpoint": _serialize_endpoint(ep)}


@router.patch("/api/v2/serverless/endpoints/{endpoint_id}", tags=["Serverless"])
def api_serverless_patch_endpoint(
    endpoint_id: str, body: ServerlessEndpointPatch, request: Request
):
    user = _require_auth(request)
    _require_scope(user, "inference:write")
    ep = _get_endpoint_for_user(endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    _require_reusable_endpoint(ep)
    fields = body.model_dump(exclude_none=True)
    raised = _raised_spend_fields(ep, fields)
    if raised and _launch_plan_required(user):
        # The credentials that create an endpoint only through an approved
        # plan could otherwise create a one-worker endpoint that way and then
        # raise its workers here, which bills worker-seconds nobody approved.
        from routes.problem import ProblemException

        raise ProblemException(
            status=403,
            code="human_required",
            detail=(
                f"Raising {', '.join(raised)} bills more worker time, so it needs a person "
                "signed in to the dashboard. This credential may lower them, rename the "
                "endpoint or change its other settings."
            ),
            extra={"fields": raised},
        )
    updated = _svc().patch_endpoint(endpoint_id, str(ep["owner_id"]), fields)
    if not updated:
        raise HTTPException(404, "Endpoint not found")
    return {"ok": True, "endpoint": _serialize_endpoint(updated)}


def _raised_spend_fields(ep: dict, fields: dict[str, Any]) -> list[str]:
    """The patch fields that let an endpoint bill more worker time than now.

    More always-on workers, a higher ceiling, keeping a worker warm, and a
    longer idle timeout before a worker is let go each add worker-seconds.
    Lowering any of them, or changing anything else, does not.
    """
    raised: list[str] = []
    for name in ("min_workers", "max_workers", "idle_timeout_sec"):
        if name in fields and int(fields[name]) > int(ep.get(name) or 0):
            raised.append(name)
    if fields.get("keep_warm") and not ep.get("keep_warm"):
        raised.append("keep_warm")
    return raised


@router.post("/api/v2/serverless/endpoints/{endpoint_id}/warm", tags=["Serverless"])
def api_serverless_warm_endpoint(endpoint_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:write")
    ep = _get_endpoint_for_user(endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    _require_reusable_endpoint(ep)
    try:
        warm = _svc().warm_endpoint(endpoint_id)
    except WalletPreflightError as e:
        raise HTTPException(e.status_code, e.message)
    return {"ok": True, "warm": warm}


@router.delete("/api/v2/serverless/endpoints/{endpoint_id}", tags=["Serverless"])
def api_serverless_delete_endpoint(endpoint_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:write")
    ep = _get_endpoint_for_user(endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    if not _svc().delete_endpoint(endpoint_id, str(ep["owner_id"])):
        raise HTTPException(404, "Endpoint not found")
    return {"ok": True}


@router.get("/api/v2/serverless/endpoints/{endpoint_id}/health", tags=["Serverless"])
def api_serverless_endpoint_health(endpoint_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    _get_endpoint_for_user(endpoint_id, user)
    health = _svc().get_endpoint_health(endpoint_id)
    return {"ok": True, "health": health}


@router.get("/api/v2/serverless/endpoints/{endpoint_id}/metrics", tags=["Serverless"])
def api_serverless_endpoint_metrics(endpoint_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    _get_endpoint_for_user(endpoint_id, user)
    since_hours = float(request.query_params.get("since_hours") or 24)
    since_ts = time.time() - max(1.0, since_hours) * 3600.0
    metrics = _svc().get_endpoint_metrics(endpoint_id, since=since_ts)
    return {"ok": True, "metrics": metrics}


# F5.0 preset SKUs — mirrored from serverless.registry_models.DOC_PRESET_MODELS.
from serverless.registry_models import DOC_PRESET_MODELS as _PRESET_TOKEN_MODEL_REFS


class BatchCreateRequest(BaseModel):
    requests: list[dict[str, Any]] = Field(min_length=1, max_length=500)
    completion_window: str = Field(default="24h", max_length=16)


@router.post("/api/v2/serverless/endpoints/{endpoint_id}/batches", tags=["Serverless"])
def api_serverless_create_batch(endpoint_id: str, body: BatchCreateRequest, request: Request):
    """OpenAI-style async batch — discounted token/GPU billing for bulk inference."""
    user, _key, ep = _resolve_serverless_endpoint_auth(request, endpoint_id, write=True)
    # `user` is None when the caller authenticated with an endpoint API key —
    # that branch of the resolver already enforced `inference:write` via
    # `key_has_scope`. This adds the same requirement for the OAuth path, which
    # the resolver does not check.
    if user:
        _require_scope(user, "inference:write")
    if ep is None:
        raise HTTPException(404, "Endpoint not found")
    _require_reusable_endpoint(ep)
    if str(ep.get("mode")) != "preset":
        raise HTTPException(400, "Batch API requires a preset endpoint")
    batch = create_batch(
        _repo(),
        endpoint_id=endpoint_id,
        owner_id=str(ep.get("owner_id") or (user or {}).get("user_id") or ""),
        requests=body.requests,
        completion_window=body.completion_window,
    )
    enqueued = enqueue_batch_requests(_repo(), batch, ep)
    batch["enqueued"] = enqueued
    return {"ok": True, "batch": batch}


@router.get("/api/v2/serverless/batches/{batch_id}", tags=["Serverless"])
def api_serverless_get_batch(batch_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:write")
    _require_scope(user, "inference:read")
    owner = str(user.get("user_id") or user.get("id") or "")
    batch = get_batch(_repo(), batch_id, owner_id=owner)
    if not batch:
        raise HTTPException(404, "Batch not found")
    return {"ok": True, "batch": batch}


@router.get("/api/v2/serverless/preset-token-pricing", tags=["Serverless"])
def api_preset_token_pricing(request: Request):
    """Per-million token rates for preset models (single source: metering.py)."""
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    quotes: dict[str, dict] = {}
    for ref in _PRESET_TOKEN_MODEL_REFS:
        q = token_pricing_quote(ref)
        q["token_billing"] = True
        quotes[ref] = q
    return {"ok": True, "quotes": quotes}


@router.get("/api/v2/serverless/endpoints/{endpoint_id}/usage", tags=["Serverless"])
def api_serverless_endpoint_usage(endpoint_id: str, request: Request):
    """Alias for metrics — dashboard compatibility."""
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    _get_endpoint_for_user(endpoint_id, user)
    metrics = _svc().get_endpoint_metrics(endpoint_id)
    ep = _repo().get_endpoint(endpoint_id) or {}
    pricing = pricing_for_endpoint(ep) if ep else {}
    last_24h = enrich_usage_with_slo(
        {
            "jobs_completed": metrics.get("jobs_completed", 0),
            "jobs_failed": metrics.get("jobs_failed", 0),
            "avg_gpu_seconds": metrics.get("avg_gpu_seconds", 0),
            "success_rate": metrics.get("success_rate", 0),
            "error_rate": metrics.get("error_rate", 0),
            "avg_queue_ms": metrics.get("avg_queue_ms", 0),
            "avg_execution_ms": metrics.get("avg_execution_ms", 0),
            "tokens_per_sec": metrics.get("tokens_per_sec", 0),
            "ttft_p95_ms": metrics.get("ttft_p95_ms", 0),
            "kv_cache_hit_rate": metrics.get("kv_cache_hit_rate", 0),
            "total_input_tokens": metrics.get("total_input_tokens", 0),
            "total_cached_tokens": metrics.get("total_cached_tokens", 0),
            "cold_start_p50_sec": metrics.get("cold_start_p50_sec", 0),
            "cold_start_p95_sec": metrics.get("cold_start_p95_sec", 0),
        }
    )
    usage = {
        "endpoint_id": endpoint_id,
        "total_requests": metrics.get("total_requests", 0),
        "total_gpu_seconds": metrics.get("total_gpu_seconds", 0),
        "total_cost_cad": metrics.get("total_cost_cad", 0),
        "billed_cost_cad": metrics.get("billed_cost_cad", 0),
        "unbilled_token_cost_cad": metrics.get("unbilled_token_cost_cad", 0),
        "recorded_token_cost_cad": metrics.get("recorded_token_cost_cad", 0),
        "pricing": pricing,
        "last_24h": last_24h,
    }
    return {"ok": True, "usage": usage}


@router.get("/api/v2/serverless/endpoints/{endpoint_id}/workers", tags=["Serverless"])
def api_serverless_list_workers(endpoint_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    _get_endpoint_for_user(endpoint_id, user)
    workers = _repo().list_workers(endpoint_id)
    return {"ok": True, "workers": workers}


def _get_worker_for_endpoint(endpoint_id: str, worker_id: str, user: dict) -> dict:
    _get_endpoint_for_user(endpoint_id, user)
    worker = _repo().get_worker(worker_id)
    if not worker or str(worker.get("endpoint_id") or "") != endpoint_id:
        raise HTTPException(404, "Worker not found")
    return worker


@router.get(
    "/api/v2/serverless/endpoints/{endpoint_id}/workers/{worker_id}/logs", tags=["Serverless"]
)
def api_serverless_worker_logs(
    endpoint_id: str, worker_id: str, request: Request, limit: int = Query(100, ge=1, le=1000)
):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    worker = _get_worker_for_endpoint(endpoint_id, worker_id, user)
    scheduler_job_id = str(worker.get("scheduler_job_id") or "")
    if not scheduler_job_id:
        return {"ok": True, "worker_id": worker_id, "job_id": None, "logs": []}
    from routes.instances import _load_pg_logs

    return {
        "ok": True,
        "worker_id": worker_id,
        "job_id": scheduler_job_id,
        "logs": _load_pg_logs(scheduler_job_id, limit=max(1, min(int(limit or 100), 500))),
    }


@router.get(
    "/api/v2/serverless/endpoints/{endpoint_id}/workers/{worker_id}/logs/stream",
    tags=["Serverless"],
)
async def api_serverless_worker_logs_stream(endpoint_id: str, worker_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    worker = _get_worker_for_endpoint(endpoint_id, worker_id, user)
    scheduler_job_id = str(worker.get("scheduler_job_id") or "")
    if not scheduler_job_id:
        raise HTTPException(404, "Worker has no scheduler job")
    from routes.instances import _job_log_generator

    return StreamingResponse(
        _job_log_generator(request, scheduler_job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _pct(value: Any) -> float:
    try:
        return max(0.0, min(100.0, float(value or 0)))
    except (TypeError, ValueError):
        return 0.0


@router.get(
    "/api/v2/serverless/endpoints/{endpoint_id}/workers/{worker_id}/telemetry", tags=["Serverless"]
)
def api_serverless_worker_telemetry(endpoint_id: str, worker_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    worker = _get_worker_for_endpoint(endpoint_id, worker_id, user)
    host_id = str(worker.get("host_id") or "")
    if not host_id:
        row = _repo().get_worker_job_row(worker_id)
        host_id = str((row or {}).get("host_id") or (row or {}).get("scheduler_host_id") or "")
    if not host_id:
        return {
            "ok": True,
            "worker_id": worker_id,
            "host_id": None,
            "telemetry": None,
            "stale": False,
            "state": "waiting",
            "reason": "waiting_for_host",
        }
    from routes.agent import _host_telemetry

    data = _host_telemetry.get(host_id)
    if not data:
        return {
            "ok": True,
            "worker_id": worker_id,
            "host_id": host_id,
            "telemetry": None,
            "stale": False,
            "state": "waiting",
            "reason": "waiting_for_telemetry",
        }
    metrics = dict(data.get("metrics") or {})
    received_at = float(data.get("received_at") or data.get("timestamp") or 0)
    stale = (time.time() - received_at) > 90 if received_at else False
    mem_total = float(metrics.get("memory_total_gb") or 0)
    mem_used = float(metrics.get("memory_used_gb") or 0)
    gpu_memory_pct = _pct(metrics.get("memory_util"))
    if not gpu_memory_pct and mem_total > 0:
        gpu_memory_pct = _pct((mem_used / mem_total) * 100)
    telemetry = {
        "gpu_util_pct": _pct(metrics.get("utilization")),
        "gpu_memory_pct": gpu_memory_pct,
        "gpu_memory_used_gb": mem_used,
        "gpu_memory_total_gb": mem_total,
        "cpu_util_pct": _pct(metrics.get("cpu_util_pct") or metrics.get("cpu_percent")),
        "system_memory_pct": _pct(metrics.get("system_memory_pct") or metrics.get("ram_util_pct")),
        "stale": stale,
        "received_at": received_at,
    }
    return {
        "ok": True,
        "worker_id": worker_id,
        "host_id": host_id,
        "telemetry": telemetry,
        "stale": stale,
        "state": "stale" if stale else "ready",
        "reason": "telemetry_stale" if stale else "telemetry_ready",
    }


@router.get("/api/v2/serverless/endpoints/{endpoint_id}/jobs", tags=["Serverless"])
def api_serverless_list_jobs(endpoint_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    _get_endpoint_for_user(endpoint_id, user)
    jobs = _repo().list_jobs(endpoint_id, limit=100)
    return {"ok": True, "jobs": jobs}


@router.get("/api/v2/serverless/endpoints/{endpoint_id}/jobs/{job_id}", tags=["Serverless"])
def api_serverless_dashboard_job_status(endpoint_id: str, job_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    _get_endpoint_for_user(endpoint_id, user)
    job = _repo().get_job(job_id, endpoint_id=endpoint_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return {
        "id": job_id,
        "status": job.get("status"),
        "output": job.get("output") if job.get("output") is not None else None,
        "error": job.get("error"),
        "queued_at": job.get("queued_at"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "gpu_seconds": job.get("gpu_seconds"),
        "cold_start_seconds": job.get("cold_start_seconds"),
        "cost_cad": job.get("cost_cad"),
    }


@router.get("/api/v2/serverless/endpoints/{endpoint_id}/jobs/{job_id}/stream", tags=["Serverless"])
async def api_serverless_dashboard_job_stream(endpoint_id: str, job_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    _get_endpoint_for_user(endpoint_id, user)
    job = _repo().get_job(job_id, endpoint_id=endpoint_id)
    if not job:
        raise HTTPException(404, "Job not found")
    after = int(request.query_params.get("after_seq") or 0)
    svc = _svc()
    repo = _repo()

    def _on_disconnect() -> None:
        svc.cancel_inflight_job(job_id, endpoint_id, reason="client disconnected")

    async def _gen():
        try:
            async for chunk in async_live_job_stream(
                repo,
                job_id,
                after_seq=after,
                request=request,
                on_disconnect=_on_disconnect,
            ):
                yield chunk
        except Exception as e:
            yield format_error_chunk("stream_error", str(e))

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=SSE_RESPONSE_HEADERS)


@router.post("/api/v2/serverless/endpoints/{endpoint_id}/jobs/{job_id}/cancel", tags=["Serverless"])
def api_serverless_dashboard_cancel_job(endpoint_id: str, job_id: str, request: Request):
    """Cancel an in-flight job. **Write access, not read access.**

    This called `_get_endpoint_for_user` and stopped — read-level access — while
    every sibling mutation on this surface (delete, patch, warm, keys, test/run)
    calls `_require_serverless_endpoint_write`, and the `/v1` twin below cancels
    the *same job* through the *same* `cancel_inflight_job` behind
    `_resolve_serverless_endpoint_auth(write=True)`.

    So a team viewer — the role whose definition is "cannot modify instances" —
    could cancel other people's inference jobs here, and only here. That gap
    became reachable from an agent the moment `cancel_serverless_job` shipped as
    a tool pointing at this route rather than the v1 one.
    """
    user = _require_auth(request)
    _require_scope(user, "inference:write")
    ep = _get_endpoint_for_user(endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    job = _svc().cancel_inflight_job(job_id, endpoint_id, reason="cancelled by dashboard")
    if not job:
        raise HTTPException(404, "Job not found")
    return {"id": job_id, "status": job.get("status")}


@router.post("/api/v2/serverless/endpoints/{endpoint_id}/test/run", tags=["Serverless"])
def api_serverless_test_run(endpoint_id: str, body: RunJobRequest, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:write")
    ep = _get_endpoint_for_user(endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    rl_headers = _preflight_dashboard_test(ep)
    webhook_url = validate_webhook_url(body.webhook or "")
    try:
        job, _ = _enqueue_serverless_job(
            endpoint_id=endpoint_id,
            owner_id=str(ep["owner_id"]),
            payload=body.input,
            ep=ep,
            idempotency_key=f"dashboard-test:{uuid.uuid4().hex}",
            webhook_url=webhook_url,
            billing_exempt=True,
        )
    except QueueFullError as e:
        raise HTTPException(
            429,
            detail={
                "error": {"code": "queue_full", "message": f"Queue full ({e.depth}/{e.limit})"}
            },
        )
    _svc().log_job_enqueued(job, correlation_id=str(job["job_id"]))
    warm = _svc().warm_endpoint(endpoint_id, billable=False)
    _svc().dispatcher.dispatch_for_endpoint(ep)
    return JSONResponse(
        content={"id": job["job_id"], "status": "IN_QUEUE", "warm": warm, "billing_exempt": True},
        headers=rl_headers,
    )


@router.post("/api/v2/serverless/endpoints/{endpoint_id}/test/runsync", tags=["Serverless"])
def api_serverless_test_runsync(endpoint_id: str, body: RunJobRequest, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:write")
    ep = _get_endpoint_for_user(endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    _preflight_dashboard_test(ep)
    timeout = min(int(ep.get("queue_timeout_sec") or ep.get("request_timeout_sec") or 120), 120)
    try:
        job, _ = _enqueue_serverless_job(
            endpoint_id=endpoint_id,
            owner_id=str(ep["owner_id"]),
            payload=body.input,
            ep=ep,
            idempotency_key=f"dashboard-test:{uuid.uuid4().hex}",
            webhook_url=None,
            billing_exempt=True,
        )
    except QueueFullError as e:
        raise HTTPException(
            429,
            detail={
                "error": {"code": "queue_full", "message": f"Queue full ({e.depth}/{e.limit})"}
            },
        )
    warm = _svc().warm_endpoint(endpoint_id, billable=False)
    _svc().dispatcher.dispatch_for_endpoint(ep)
    deadline = time.time() + max(1, timeout)
    while time.time() < deadline:
        worker_row, warm = _wait_for_warm_worker(endpoint_id, ep, ensure=True, billable=False)
        if worker_row:
            _svc().dispatcher.dispatch_for_endpoint(ep)
        current = _repo().get_job(str(job["job_id"]), endpoint_id=endpoint_id)
        status = str((current or {}).get("status") or "")
        if status == "COMPLETED":
            result = ServerlessService.normalize_runsync_output(current or {})
            result["billing_exempt"] = True
            return result
        if status in ("FAILED", "CANCELLED"):
            raise HTTPException(
                500,
                detail={
                    "error": {
                        "code": "job_failed",
                        "message": str((current or {}).get("error") or status),
                    }
                },
            )
        time.sleep(0.25)
    raise HTTPException(
        202,
        detail={
            "status": "IN_QUEUE",
            "job_id": job["job_id"],
            "warm": warm,
            "billing_exempt": True,
        },
    )


@router.post(
    "/api/v2/serverless/endpoints/{endpoint_id}/test/openai/v1/chat/completions",
    tags=["Serverless"],
)
async def api_serverless_test_openai_chat(
    endpoint_id: str, body: ChatCompletionRequest, request: Request
):
    user = _require_auth(request)
    _require_scope(user, "inference:write")
    ep = _get_endpoint_for_user(endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    _require_reusable_endpoint(ep)
    _preflight_dashboard_test(ep)
    _reject_unsupported_chat_fields(body)
    if str(ep.get("mode")) != "preset":
        raise HTTPException(400, "OpenAI proxy requires a preset (managed model) endpoint")
    _svc().warm_endpoint(endpoint_id, billable=False)
    worker_row, warm = await _wait_for_warm_worker_async(
        endpoint_id, ep, ensure=True, billable=False
    )
    if not worker_row:
        raise HTTPException(
            503,
            detail={
                "error": {
                    "code": "worker_warming_timeout",
                    "message": f"Worker is still warming for endpoint {endpoint_id}",
                    "warm": warm,
                    "billing_exempt": True,
                }
            },
        )
    payload = body.upstream_payload()
    try:
        if body.stream:
            timeout = float(ep.get("request_timeout_sec") or 120)

            async def _stream():
                try:
                    async for line in async_proxy_stream_lines(
                        worker_row,
                        ep,
                        "chat/completions",
                        json_body={**payload, "stream": True},
                        timeout_sec=timeout,
                    ):
                        if await request.is_disconnected():
                            return
                        if not line:
                            continue
                        if line.strip() in {"data: [DONE]", "data:[DONE]"}:
                            continue
                        yield (line.rstrip("\r\n") + "\n\n").encode("utf-8")
                    yield b"data: [DONE]\n\n"
                except OpenAIProxyError as e:
                    yield format_error_chunk(e.code, e.message).encode("utf-8")
                except Exception as e:
                    yield format_error_chunk("stream_error", str(e)).encode("utf-8")

            return StreamingResponse(
                _stream(), media_type="text/event-stream", headers=SSE_RESPONSE_HEADERS
            )
        return await async_proxy_chat_completions(worker_row, ep, payload)
    except OpenAIProxyError as e:
        raise HTTPException(e.status_code, detail={"error": {"code": e.code, "message": e.message}})


@router.post("/api/v2/serverless/endpoints/{endpoint_id}/keys", tags=["Serverless"])
def api_serverless_create_key(endpoint_id: str, body: ApiKeyCreateRequest, request: Request):
    user = _require_auth(request)
    ep = _get_endpoint_for_user(endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    _require_reusable_endpoint(ep)
    raw, row = create_endpoint_key(
        _repo(),
        str(ep["owner_id"]),
        endpoint_id=endpoint_id,
        name=body.name,
        scopes=body.scopes,
        rate_limit_rpm=body.rate_limit_rpm,
    )
    return {
        "ok": True,
        "key": {
            "key_id": row.get("key_id"),
            "name": row.get("name"),
            "key_prefix": row.get("key_prefix"),
            "api_key": raw,
            "scopes": row.get("scopes"),
        },
    }


@router.get("/api/v2/serverless/endpoints/{endpoint_id}/keys", tags=["Serverless"])
def api_serverless_list_keys(endpoint_id: str, request: Request):
    user = _require_auth(request)
    _require_scope(user, "inference:read")
    ep = _get_endpoint_for_user(endpoint_id, user)
    keys = _repo().list_api_keys(str(ep["owner_id"]), endpoint_id=endpoint_id)
    safe = [
        {
            "key_id": k["key_id"],
            "name": k.get("name"),
            "key_prefix": k.get("key_prefix"),
            "scopes": k.get("scopes"),
            "created_at": k.get("created_at"),
            "last_used_at": k.get("last_used_at"),
        }
        for k in keys
    ]
    return {"ok": True, "keys": safe}


@router.delete("/api/v2/serverless/endpoints/{endpoint_id}/keys/{key_id}", tags=["Serverless"])
def api_serverless_revoke_key(endpoint_id: str, key_id: str, request: Request):
    """Revoke an endpoint API key.

    Scoped `inference:write` while *minting* one is left unscoped pending a
    decision, and the asymmetry is deliberate: safety must never be harder to
    reach than the risk it undoes. A credential that can create a key and not
    destroy it is worse than one that can do neither.
    """
    user = _require_auth(request)
    _require_scope(user, "inference:write")
    ep = _get_endpoint_for_user(endpoint_id, user)
    _require_serverless_endpoint_write(user, ep)
    if not _repo().revoke_api_key(key_id, str(ep["owner_id"])):
        raise HTTPException(404, "Key not found")
    return {"ok": True}


# ── Queue job API ────────────────────────────────────────────────────


@router.post("/v1/serverless/{endpoint_id}/run", tags=["Serverless"])
@router.post("/v1/serverless/{endpoint_id}/{endpoint_slug}/run", tags=["Serverless"])
def api_serverless_run(
    endpoint_id: str, body: RunJobRequest, request: Request, endpoint_slug: str = ""
):
    _, key_row, ep = _resolve_serverless_endpoint_auth(request, endpoint_id, write=True)
    _require_reusable_endpoint(ep)
    owner_id = str(ep["owner_id"])
    try:
        rl_headers = _run_rate_limit(key_row)
    except RateLimitExceeded as e:
        raise HTTPException(
            429,
            detail={"error": {"code": "rate_limited", "message": "Rate limit exceeded"}},
            headers=rate_limit_headers(e.info),
        )

    # A retry can recover the accepted job even if the wallet or queue can
    # no longer admit new work. The endpoint was authorized above.
    idem = request.headers.get("Idempotency-Key")
    if idem:
        existing = _repo().find_job_by_idempotency(endpoint_id, idem)
        if existing:
            return JSONResponse(
                content={"id": existing["job_id"], "status": existing["status"]},
                headers=rl_headers,
            )

    try:
        ServerlessService.wallet_preflight(owner_id)
    except WalletPreflightError as e:
        raise HTTPException(e.status_code, e.message)

    webhook_url = validate_webhook_url(body.webhook or "")
    try:
        job, _ = _enqueue_serverless_job(
            endpoint_id=endpoint_id,
            owner_id=owner_id,
            payload=body.input,
            ep=ep,
            idempotency_key=idem,
            webhook_url=webhook_url,
        )
    except QueueFullError as e:
        raise HTTPException(
            429,
            detail={
                "error": {
                    "code": "queue_full",
                    "message": f"Queue full ({e.depth}/{e.limit})",
                }
            },
            headers=rl_headers,
        )

    correlation_id = resolve_correlation_id(
        {k.lower(): v for k, v in request.headers.items()},
        job_id=str(job["job_id"]),
    )
    with otel_span(
        "serverless.job.enqueue",
        {"endpoint_id": endpoint_id, "job_id": job["job_id"]},
    ):
        _svc().log_job_enqueued(job, correlation_id=correlation_id)
        warm = _svc().warm_endpoint(endpoint_id)
        _svc().reconcile_endpoint(endpoint_id)
    broadcast_sse(
        "serverless_job.queued",
        {
            "endpoint_id": endpoint_id,
            "job_id": job["job_id"],
            "correlation_id": correlation_id,
        },
    )
    return JSONResponse(
        content={"id": job["job_id"], "status": "IN_QUEUE", "warm": warm},
        headers=rl_headers,
    )


@router.post("/v1/serverless/{endpoint_id}/runsync", tags=["Serverless"])
@router.post("/v1/serverless/{endpoint_id}/{endpoint_slug}/runsync", tags=["Serverless"])
def api_serverless_runsync(
    endpoint_id: str, body: RunJobRequest, request: Request, endpoint_slug: str = ""
):
    user, key_row, ep = _resolve_serverless_endpoint_auth(request, endpoint_id, write=True)
    owner_id = str(ep["owner_id"])
    try:
        ServerlessService.wallet_preflight(owner_id)
    except WalletPreflightError as e:
        raise HTTPException(e.status_code, e.message)

    try:
        rl_headers = _run_rate_limit(key_row)
    except RateLimitExceeded as e:
        raise HTTPException(
            429,
            detail={"error": {"code": "rate_limited", "message": "Rate limit exceeded"}},
            headers=rate_limit_headers(e.info),
        )

    timeout = int(ep.get("request_timeout_sec") or 120)
    webhook_url = validate_webhook_url(body.webhook or "")
    try:
        job, _ = _enqueue_serverless_job(
            endpoint_id=endpoint_id,
            owner_id=owner_id,
            payload=body.input,
            ep=ep,
            idempotency_key=None,
            webhook_url=webhook_url,
        )
    except QueueFullError as e:
        raise HTTPException(
            429,
            detail={
                "error": {
                    "code": "queue_full",
                    "message": f"Queue full ({e.depth}/{e.limit})",
                }
            },
            headers=rl_headers,
        )
    warm = _svc().warm_endpoint(endpoint_id)
    _svc().reconcile_endpoint(endpoint_id)
    _svc().dispatcher.dispatch_for_endpoint(ep)

    deadline = time.time() + timeout
    last_reconcile = 0.0
    while time.time() < deadline:
        now = time.time()
        if now - last_reconcile >= 1.0:
            last_reconcile = now
            try:
                warm = _warm_summary(endpoint_id, ensure=True)
                _svc().reconcile_endpoint(endpoint_id)
                _svc().dispatcher.dispatch_for_endpoint(ep)
            except Exception:
                pass
        current = _repo().get_job(str(job["job_id"]), endpoint_id=endpoint_id)
        if not current:
            break
        status = str(current.get("status") or "")
        if status == "COMPLETED":
            return ServerlessService.normalize_runsync_output(current)
        if status in ("FAILED", "CANCELLED"):
            err = current.get("error") or status
            raise HTTPException(
                500,
                detail={
                    "error": {
                        "code": "job_failed" if status == "FAILED" else "job_cancelled",
                        "message": str(err),
                        "job_id": job["job_id"],
                    }
                },
            )
        time.sleep(0.25)

    from serverless.vanity import endpoint_vanity_slug, vanity_invoke_path

    poll_base = vanity_invoke_path(
        endpoint_id,
        endpoint_vanity_slug(str(ep.get("name") or ""), endpoint_id),
    )
    raise HTTPException(
        202,
        detail={
            "status": "IN_QUEUE",
            "job_id": job["job_id"],
            "poll": f"{poll_base}/status/{job['job_id']}",
            "warm": warm,
        },
    )


@router.get("/v1/serverless/{endpoint_id}/status/{job_id}", tags=["Serverless"])
@router.get("/v1/serverless/{endpoint_id}/{endpoint_slug}/status/{job_id}", tags=["Serverless"])
def api_serverless_job_status(
    endpoint_id: str, job_id: str, request: Request, endpoint_slug: str = ""
):
    _, _, ep = _resolve_serverless_endpoint_auth(request, endpoint_id, write=False)
    job = _repo().get_job(job_id, endpoint_id=endpoint_id)
    if not job:
        raise HTTPException(404, "Job not found")
    response = {
        "id": job_id,
        "status": job.get("status"),
        "output": job.get("output") if job.get("output") is not None else None,
        "error": job.get("error"),
        "queued_at": job.get("queued_at"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "gpu_seconds": job.get("gpu_seconds"),
        "cold_start_seconds": job.get("cold_start_seconds"),
        "cost_cad": job.get("cost_cad"),
    }
    if ep.get("single_run"):
        from money import micros_to_cad

        billing = _repo().single_run_billing(endpoint_id)
        if billing is not None:
            response["billing"] = {
                **billing,
                "settlement_pending": billing["settlement_pending"]
                or job.get("finished_at") is None,
            }
            response["cost_cad"] = micros_to_cad(billing["charged_micros"])
    return response


@router.get("/v1/serverless/{endpoint_id}/stream/{job_id}", tags=["Serverless"])
@router.get("/v1/serverless/{endpoint_id}/{endpoint_slug}/stream/{job_id}", tags=["Serverless"])
async def api_serverless_job_stream(
    endpoint_id: str, job_id: str, request: Request, endpoint_slug: str = ""
):
    _resolve_serverless_endpoint_auth(request, endpoint_id, write=False)
    job = _repo().get_job(job_id, endpoint_id=endpoint_id)
    if not job:
        raise HTTPException(404, "Job not found")
    after = int(request.query_params.get("after_seq") or 0)
    svc = _svc()
    repo = _repo()

    def _on_disconnect() -> None:
        svc.cancel_inflight_job(
            job_id,
            endpoint_id,
            reason="client disconnected",
        )

    async def _gen():
        try:
            async for chunk in async_live_job_stream(
                repo,
                job_id,
                after_seq=after,
                request=request,
                on_disconnect=_on_disconnect,
            ):
                yield chunk
        except Exception as e:
            yield format_error_chunk("stream_error", str(e))

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers=SSE_RESPONSE_HEADERS,
    )


@router.post("/v1/serverless/{endpoint_id}/cancel/{job_id}", tags=["Serverless"])
@router.post("/v1/serverless/{endpoint_id}/{endpoint_slug}/cancel/{job_id}", tags=["Serverless"])
def api_serverless_cancel_job(
    endpoint_id: str, job_id: str, request: Request, endpoint_slug: str = ""
):
    _resolve_serverless_endpoint_auth(request, endpoint_id, write=True)
    job = _svc().cancel_inflight_job(job_id, endpoint_id, reason="cancelled by client")
    if not job:
        raise HTTPException(404, "Job not found")
    return {"id": job_id, "status": job.get("status")}


# ── OpenAI-compatible surface ────────────────────────────────────────


@router.post("/v1/serverless/{endpoint_id}/openai/v1/chat/completions", tags=["Serverless"])
@router.post(
    "/v1/serverless/{endpoint_id}/{endpoint_slug}/openai/v1/chat/completions", tags=["Serverless"]
)
async def api_serverless_openai_chat(
    endpoint_id: str, body: ChatCompletionRequest, request: Request, endpoint_slug: str = ""
):
    _reject_unsupported_chat_fields(body)
    _user, key_row, _ep = _resolve_serverless_endpoint_auth(request, endpoint_id, write=True)
    _require_reusable_endpoint(_ep)
    try:
        _run_rate_limit(key_row)
    except RateLimitExceeded as e:
        raise HTTPException(
            429,
            detail={"error": {"code": "rate_limited", "message": "Rate limit exceeded"}},
            headers=rate_limit_headers(e.info),
        )
    ep = _repo().get_endpoint(endpoint_id)
    if not ep:
        raise HTTPException(404, "Endpoint not found")
    try:
        ServerlessService.wallet_preflight(str(ep["owner_id"]))
    except WalletPreflightError as e:
        raise HTTPException(e.status_code, e.message)

    if str(ep.get("mode")) != "preset":
        raise HTTPException(400, "OpenAI proxy requires a preset (managed model) endpoint")
    _check_endpoint_budget(ep)

    worker_row = _warm_worker_row(endpoint_id)
    warm = {"state": "ready"} if worker_row else {}
    if not worker_row:
        worker_row, warm = await _wait_for_warm_worker_async(endpoint_id, ep, ensure=True)
    if not worker_row:
        raise HTTPException(
            503,
            detail={
                "error": {
                    "code": "worker_warming_timeout",
                    "message": f"Worker is still warming for endpoint {endpoint_id}",
                    "warm": warm,
                }
            },
        )

    payload = body.upstream_payload()
    idem = (request.headers.get("idempotency-key") or "").strip() or None
    # DA§7.6: legacy prompt-only rows cannot establish full execution context,
    # even for an exact prompt match. Infer and meter normally until cache v2
    # provides tenant/policy/model revisions, expiry and an approved reuse policy.

    with otel_span("serverless.openai.chat", {"endpoint_id": endpoint_id, "model": body.model}):
        try:
            if body.stream:
                timeout = float(ep.get("request_timeout_sec") or 120)

                stream_idem = (request.headers.get("idempotency-key") or "").strip() or None

                async def _stream():
                    last_usage: dict[str, int] | None = None
                    content_events = 0
                    t0 = time.perf_counter()
                    ttft_ms = 0
                    upstream, client_wants_usage = upstream_stream_body(payload)

                    async def _lines_until_disconnect():
                        """Stop when the client leaves, even mid-read of the next chunk."""
                        agen = async_proxy_stream_lines(
                            worker_row,
                            ep,
                            "chat/completions",
                            json_body=upstream,
                            timeout_sec=timeout,
                        ).__aiter__()

                        async def _next_line() -> str:
                            return await agen.__anext__()

                        while True:
                            if await request.is_disconnected():
                                return
                            nxt = asyncio.create_task(_next_line())
                            while not nxt.done():
                                if await request.is_disconnected():
                                    nxt.cancel()
                                    return
                                await asyncio.wait({nxt}, timeout=0.05)
                            try:
                                yield nxt.result()
                            except StopAsyncIteration:
                                return

                    try:
                        async for line in _lines_until_disconnect():
                            if not line:
                                continue
                            if (
                                ttft_ms == 0
                                and line.strip().startswith("data:")
                                and "[DONE]" not in line
                            ):
                                ttft_ms = int((time.perf_counter() - t0) * 1000)
                            parsed = extract_usage_from_stream_line(line)
                            if parsed:
                                last_usage = parsed
                            content_events += content_events_in_line(line)
                            forwarded = stream_line_for_client(
                                line, include_usage=client_wants_usage
                            )
                            if forwarded:
                                yield (forwarded.rstrip("\r\n") + "\n\n").encode("utf-8")
                        yield b"data: [DONE]\n\n"
                    except OpenAIProxyError as e:
                        err = format_error_chunk(e.code, e.message)
                        yield err.encode("utf-8")
                    except Exception as e:
                        err = format_error_chunk("stream_error", str(e))
                        yield err.encode("utf-8")
                    finally:
                        # A client that leaves mid-stream never delivers the
                        # usage chunk. Charge the content events already sent,
                        # and say the count was estimated.
                        usage = last_usage
                        estimated = False
                        if not usage and content_events:
                            usage = {
                                "input_tokens": 0,
                                "output_tokens": content_events,
                                "cached_tokens": 0,
                            }
                            estimated = True
                        if usage:
                            latency_ms = int((time.perf_counter() - t0) * 1000)
                            accrue_proxy_token_usage(
                                _repo(),
                                ep,
                                usage,
                                idempotency_key=stream_idem,
                                ttft_ms=ttft_ms or latency_ms,
                                latency_ms=latency_ms,
                                usage_estimated=estimated,
                            )

                return StreamingResponse(
                    _stream(),
                    media_type="text/event-stream",
                    headers=SSE_RESPONSE_HEADERS,
                )

            t0 = time.perf_counter()
            result = await async_proxy_chat_completions(worker_row, ep, payload)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            usage = extract_usage_from_response(result)
            accrue_proxy_token_usage(
                _repo(),
                ep,
                usage,
                idempotency_key=idem,
                ttft_ms=latency_ms,
                latency_ms=latency_ms,
            )
            return result
        except OpenAIProxyError as e:
            raise HTTPException(
                e.status_code, detail={"error": {"code": e.code, "message": e.message}}
            )


class EmbeddingRequest(BaseModel):
    model: str = ""
    input: str | list[str] = ""
    encoding_format: str = "float"


@router.post("/v1/serverless/{endpoint_id}/openai/v1/embeddings", tags=["Serverless"])
@router.post(
    "/v1/serverless/{endpoint_id}/{endpoint_slug}/openai/v1/embeddings", tags=["Serverless"]
)
def api_serverless_openai_embeddings(
    endpoint_id: str, body: EmbeddingRequest, request: Request, endpoint_slug: str = ""
):
    _user, key_row, _ep = _resolve_serverless_endpoint_auth(request, endpoint_id, write=True)
    _require_reusable_endpoint(_ep)
    try:
        _run_rate_limit(key_row)
    except RateLimitExceeded as e:
        raise HTTPException(
            429,
            detail={"error": {"code": "rate_limited", "message": "Rate limit exceeded"}},
            headers=rate_limit_headers(e.info),
        )
    ep = _repo().get_endpoint(endpoint_id)
    if not ep:
        raise HTTPException(404, "Endpoint not found")
    if str(ep.get("mode")) != "preset":
        raise HTTPException(400, "OpenAI proxy requires a preset (managed) endpoint")
    _check_endpoint_budget(ep)
    try:
        ServerlessService.wallet_preflight(str(ep["owner_id"]))
    except WalletPreflightError as e:
        raise HTTPException(e.status_code, e.message)
    worker_row = _warm_worker_row(endpoint_id)
    warm = {"state": "ready"} if worker_row else {}
    if not worker_row:
        worker_row, warm = _wait_for_warm_worker(endpoint_id, ep, ensure=True)
    if not worker_row:
        raise HTTPException(
            503,
            detail={
                "error": {
                    "code": "worker_warming_timeout",
                    "message": f"Worker is still warming for endpoint {endpoint_id}",
                    "warm": warm,
                }
            },
        )
    payload = body.model_dump()
    with otel_span("serverless.openai.embeddings", {"endpoint_id": endpoint_id}):
        try:
            t0 = time.perf_counter()
            resp = proxy_request(
                worker_row,
                ep,
                "embeddings",
                json_body=payload,
                timeout_sec=float(ep.get("request_timeout_sec") or 120),
            )
            if resp.status_code >= 400:
                raise OpenAIProxyError(
                    resp.status_code,
                    "upstream_http_error",
                    resp.text[:500] or f"Upstream returned {resp.status_code}",
                )
            result = resp.json()
            latency_ms = int((time.perf_counter() - t0) * 1000)
            idem = (request.headers.get("idempotency-key") or "").strip() or None
            accrue_proxy_token_usage(
                _repo(),
                ep,
                extract_usage_from_response(result),
                idempotency_key=idem,
                ttft_ms=latency_ms,
                latency_ms=latency_ms,
            )
            return result
        except OpenAIProxyError as e:
            raise HTTPException(
                e.status_code, detail={"error": {"code": e.code, "message": e.message}}
            )


@router.get("/v1/serverless/{endpoint_id}/openai/v1/models", tags=["Serverless"])
@router.get("/v1/serverless/{endpoint_id}/{endpoint_slug}/openai/v1/models", tags=["Serverless"])
def api_serverless_openai_models(endpoint_id: str, request: Request, endpoint_slug: str = ""):
    _resolve_serverless_endpoint_auth(request, endpoint_id, write=False)
    ep = _repo().get_endpoint(endpoint_id)
    if not ep:
        raise HTTPException(404, "Endpoint not found")
    model_id = str(ep.get("model_ref") or "unknown")
    created = int(ep.get("created_at") or time.time())
    data = [
        {
            "id": model_id,
            "object": "model",
            "created": created,
            "owned_by": "xcelsior",
        }
    ]
    for adapter in ep.get("lora_adapters") or []:
        name = str(adapter.get("name") or "").strip()
        if not name:
            continue
        data.append(
            {
                "id": name,
                "object": "model",
                "created": created,
                "owned_by": "xcelsior",
                "parent": model_id,
            }
        )
    return {"object": "list", "data": data}


# ── Worker callbacks (agent / scheduler) ─────────────────────────────


class WorkerReadyBody(BaseModel):
    host_id: str = ""


def _require_worker_callback(request: Request, worker_id: str | None = None) -> None:
    if worker_id is not None:
        from control_plane.serverless_credentials import authenticate_callback

        header = request.headers.get("authorization", "")
        token = header[7:] if header.startswith("Bearer ") else ""
        with _repo()._conn() as conn:
            valid = authenticate_callback(conn, token, worker_id)
        if not valid:
            raise HTTPException(401, "Current attempt callback credential required")
        return
    from routes.instances import _require_worker_status_update

    _require_worker_status_update(request)


@router.post("/api/v2/serverless/workers/{worker_id}/ready", tags=["Serverless"])
def api_serverless_worker_ready(
    worker_id: str, request: Request, body: WorkerReadyBody | None = None
):
    _require_worker_callback(request)
    raise HTTPException(410, "Readiness is reported through the fenced native attempt protocol")


class JobCompleteBody(BaseModel):
    output: dict[str, Any] | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    ttft_ms: int = 0


class JobEventBody(BaseModel):
    event_type: str = "progress"
    payload: dict[str, Any] = Field(default_factory=dict)


@router.post("/api/v2/serverless/workers/{worker_id}/heartbeat", tags=["Serverless"])
def api_serverless_worker_heartbeat(worker_id: str, request: Request):
    _require_worker_callback(request, worker_id)
    w = _svc().worker_heartbeat(worker_id)
    if not w:
        raise HTTPException(404, "Worker not found")
    return {"ok": True, "worker": w}


class WorkerExitedBody(BaseModel):
    exit_code: int = 0
    error_message: str = ""


@router.post("/api/v2/serverless/workers/{worker_id}/exited", tags=["Serverless"])
def api_serverless_worker_exited(
    worker_id: str,
    request: Request,
    body: WorkerExitedBody | None = None,
):
    _require_worker_callback(request)
    raise HTTPException(410, "Exit is reported through the fenced native attempt protocol")


@router.post("/api/v2/serverless/workers/{worker_id}/jobs/claim", tags=["Serverless"])
def api_serverless_worker_claim_job(worker_id: str, request: Request):
    _require_worker_callback(request, worker_id)
    job = _svc().worker_claim_job(worker_id)
    return {"ok": True, "job": job}


@router.get("/api/v2/serverless/workers/{worker_id}/jobs/{job_id}", tags=["Serverless"])
def api_serverless_worker_get_job(worker_id: str, job_id: str, request: Request):
    _require_worker_callback(request, worker_id)
    job = _svc().worker_get_job(worker_id, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return {"ok": True, "job": job}


@router.post("/api/v2/serverless/workers/{worker_id}/jobs/{job_id}/complete", tags=["Serverless"])
def api_serverless_worker_complete_job(
    worker_id: str,
    job_id: str,
    request: Request,
    body: JobCompleteBody,
):
    _require_worker_callback(request, worker_id)
    job = _svc().worker_complete_job(
        worker_id,
        job_id,
        output=body.output,
        error=body.error,
        input_tokens=body.input_tokens,
        output_tokens=body.output_tokens,
        cached_tokens=body.cached_tokens,
        ttft_ms=body.ttft_ms,
    )
    if not job:
        raise HTTPException(404, "Job not found")
    return {"ok": True, "job": job}


@router.post("/api/v2/serverless/workers/{worker_id}/jobs/{job_id}/events", tags=["Serverless"])
def api_serverless_worker_job_event(
    worker_id: str,
    job_id: str,
    request: Request,
    body: JobEventBody,
):
    _require_worker_callback(request, worker_id)
    ev = _svc().worker_append_event(worker_id, job_id, body.event_type, body.payload)
    if not ev:
        raise HTTPException(404, "Job not found")
    return {"ok": True, "event": ev}


# ── Deprecated /api/v2/inference/* aliases (managed endpoints → serverless) ──


@router.get("/api/v2/inference/endpoints", tags=["Serverless (compat)"])
def api_inference_compat_list_endpoints(request: Request):
    return api_serverless_list_endpoints(request)


@router.post("/api/v2/inference/endpoints", tags=["Serverless (compat)"])
def api_inference_compat_create_endpoint(body: ServerlessEndpointCreate, request: Request):
    return api_serverless_create_endpoint(body, request)


@router.get("/api/v2/inference/endpoints/{endpoint_id}", tags=["Serverless (compat)"])
def api_inference_compat_get_endpoint(endpoint_id: str, request: Request):
    return api_serverless_get_endpoint(endpoint_id, request)


@router.delete("/api/v2/inference/endpoints/{endpoint_id}", tags=["Serverless (compat)"])
def api_inference_compat_delete_endpoint(endpoint_id: str, request: Request):
    return api_serverless_delete_endpoint(endpoint_id, request)


@router.get("/api/v2/inference/endpoints/{endpoint_id}/health", tags=["Serverless (compat)"])
def api_inference_compat_endpoint_health(endpoint_id: str, request: Request):
    return api_serverless_endpoint_health(endpoint_id, request)


@router.get("/api/v2/inference/endpoints/{endpoint_id}/usage", tags=["Serverless (compat)"])
def api_inference_compat_endpoint_usage(endpoint_id: str, request: Request):
    return api_serverless_endpoint_usage(endpoint_id, request)
