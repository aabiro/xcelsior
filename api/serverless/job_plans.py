"""Human-approved serverless requests with isolated worker billing."""

import hashlib
import json
from dataclasses import asdict, fields
from typing import Any

from psycopg.rows import dict_row

from control_plane.db import control_plane_transaction
from control_plane.launch import action_plans
from control_plane.launch.service import (
    ACTION_REQUIRED_SCOPES,
    LaunchPlanError,
    PlanConflict,
    PlanNotFound,
    Principal,
    plan_ttl_sec,
)
from serverless.billing_authority import capture_quote
from serverless.openai_proxy import OpenAIProxyError, capability_gate, model_task
from serverless.repo import EndpointCreate, ServerlessRepo
from security import decrypt_secret, encrypt_secret
from money import CURRENCY

ACTION_TYPE = "run_serverless_job"
REQUIRED_SCOPES = ACTION_REQUIRED_SCOPES[ACTION_TYPE]
_IDLE_TIMEOUT_SECONDS = 60


def managed_request(endpoint: dict, payload: dict) -> tuple[str, dict]:
    """Translate the supported queue input into its fixed OpenAI upstream route."""
    task = model_task(endpoint["model_ref"])
    body = dict(payload)
    if body.pop("stream", False):
        raise LaunchPlanError(
            "invalid_input", "queued inference returns a complete response", status=422
        )
    body.pop("stream_options", None)
    if task == "chat":
        route = "chat/completions"
        prompt = body.pop("prompt", None)
        if prompt is not None:
            if not isinstance(prompt, str) or not prompt.strip() or "messages" in body:
                raise LaunchPlanError(
                    "invalid_input", "provide one text prompt or messages", status=422
                )
            body["messages"] = [{"role": "user", "content": prompt}]
        messages = body.get("messages")
        if (
            not isinstance(messages, list)
            or not messages
            or not all(
                isinstance(message, dict) and isinstance(message.get("role"), str)
                for message in messages
            )
        ):
            raise LaunchPlanError("invalid_input", "provide a prompt or messages", status=422)
    else:
        route = "embeddings" if task == "embed" else "rerank"
        required = ("input",) if task == "embed" else ("query", "documents")
        if any(not body.get(field) for field in required):
            raise LaunchPlanError("invalid_input", f"provide {' and '.join(required)}", status=422)
    body.setdefault("model", endpoint["model_ref"])
    try:
        capability_gate(route, endpoint, body)
    except OpenAIProxyError as exc:
        raise LaunchPlanError(exc.code, exc.message, status=exc.status_code) from exc
    adapters = {adapter["name"] for adapter in endpoint.get("lora_adapters") or []}
    if not isinstance(body["model"], str) or body["model"] not in {
        endpoint["model_ref"],
        *adapters,
    }:
        raise LaunchPlanError("invalid_input", "select a model served by this endpoint", status=422)
    if body["model"] == endpoint["model_ref"] and endpoint.get("model_revision", "main") == "main":
        body["model"] = (endpoint.get("env") or {}).get("XCELSIOR_MODEL_LOCAL_PATH") or body[
            "model"
        ]
    return route, body


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _run_spec(endpoint: dict) -> EndpointCreate:
    allowed = {field.name for field in fields(EndpointCreate)}
    settings = {key: val for key, val in endpoint.items() if key in allowed}
    settings.update(
        name=f"Run · {endpoint['name']}",
        min_workers=0,
        max_workers=1,
        max_concurrency=1,
        idle_timeout_sec=_IDLE_TIMEOUT_SECONDS,
        keep_warm=False,
        max_queue_size=1,
        scaling_policy_type="queue_request_count",
        scaling_policy_value=1,
        spend_limit_micros=None,
        action_plan_id=None,
        single_run=True,
        single_run_rate_micros=None,
    )
    return EndpointCreate(**settings)


def _preview_response(plan: dict, canonical: dict) -> dict:
    plan_id = str(plan["plan_id"])
    return {
        "ok": True,
        "preview": True,
        "plan_id": plan_id,
        "approval_required": True,
        "approval_state": str(plan["status"]),
        "approval_url": f"/dashboard/launch-plans/{plan_id}",
        "expires_at": plan["expires_at"].isoformat(),
        "endpoint_id": canonical["endpoint_id"],
        "model_ref": canonical["model_ref"],
        "estimate": {
            "currency": CURRENCY,
            "billing_basis": "gpu_seconds",
            "rate_per_gpu_micros_per_hour": canonical["rate_per_gpu_micros"],
            "approved_max_micros": int(plan["estimate_micros"]),
            "base_gpu_cost_estimate_micros": canonical["base_gpu_cost_estimate_micros"],
        },
    }


def prepare(
    principal: Principal,
    endpoint: dict,
    *,
    payload: dict,
    webhook_url: str | None,
    max_cost_micros: int | None,
    request_key: str | None,
) -> dict:
    """Bind exact inputs and the resolved endpoint execution configuration."""
    if str(endpoint["owner_id"]) != principal.tenant_id:
        raise PlanNotFound()
    request = {"input": payload, "webhook_url": webhook_url}
    try:
        input_fingerprint = _digest(request)
    except ValueError as exc:
        raise LaunchPlanError(
            "invalid_input", "input must contain valid JSON values", status=422
        ) from exc
    request_spec = {
        "endpoint_id": endpoint["endpoint_id"],
        "input_fingerprint": input_fingerprint,
        "requested_max_cost_micros": max_cost_micros,
    }
    with control_plane_transaction() as conn:
        if request_key:
            # Namespaced by principal and client so another tenant or app never
            # receives a plan ID when it independently uses the same UUID.
            lookup = _digest(
                [principal.tenant_id, principal.principal_id, principal.client_id, request_key]
            )
            quote_id = f"serverless-run:{lookup}"
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (quote_id,))
            with conn.cursor(row_factory=dict_row) as cursor:
                previous = cursor.execute(
                    "SELECT * FROM action_plans WHERE action_type=%s AND quote_id=%s "
                    "ORDER BY created_at DESC LIMIT 1",
                    (ACTION_TYPE, quote_id),
                ).fetchone()
            if previous:
                prior = previous["canonical_args"]
                if any(prior[key] != value for key, value in request_spec.items()):
                    raise PlanConflict(
                        "idempotency_conflict", "the key already names another invocation"
                    )
                return _preview_response(previous, prior)
        spec = _run_spec(endpoint)
        if spec.mode == "preset":
            managed_request(endpoint, payload)
        try:
            quote = capture_quote(endpoint, conn=conn)
        except ValueError as exc:
            raise LaunchPlanError("price_unavailable", str(exc), status=503) from exc
        rate = quote["rate_per_gpu_micros"] * quote["gpu_count"]
        seconds = spec.queue_timeout_sec + spec.request_timeout_sec + spec.idle_timeout_sec
        estimate_micros = (rate * seconds + 3599) // 3600
        max_cost = max_cost_micros if max_cost_micros is not None else estimate_micros
        canonical = {
            **request_spec,
            "endpoint_name": endpoint["name"],
            "owner_id": endpoint["owner_id"],
            "model_ref": spec.model_ref,
            "model_revision": spec.model_revision,
            "gpu_model": spec.gpu_tier,
            "gpu_count": spec.gpu_count,
            "region": spec.region,
            "execution_fingerprint": _digest(asdict(spec)),
            "base_gpu_cost_estimate_micros": estimate_micros,
            "approved_max_micros": max_cost,
            "rate_per_gpu_micros": quote["rate_per_gpu_micros"],
            "env": encrypt_secret(json.dumps(request, allow_nan=False)),
        }
        if not request_key:
            quote_id = f"serverless-run:{_digest(canonical)}"
        digest = _digest(canonical)
        plan = action_plans.create_quoted_plan(
            conn,
            action_type=ACTION_TYPE,
            principal_id=principal.principal_id,
            client_id=principal.client_id,
            tenant_id=principal.tenant_id,
            team_id=principal.team_id,
            canonical_args=canonical,
            canonical_args_hash=digest,
            spec_hash=digest,
            quote_id=quote_id,
            pricing_version=quote["version"],
            estimate_micros=max_cost,
            currency=CURRENCY,
            price_tolerance_bps=0,
            required_scopes=REQUIRED_SCOPES,
            approval_mode="human",
            ttl_sec=plan_ttl_sec(),
        )
    from control_plane.launch.approval_notice import ask_owner

    ask_owner(plan)
    return _preview_response(plan, canonical)


def read_request(plan: dict) -> dict:
    canonical = plan["canonical_args"]
    if _digest(canonical) != plan["canonical_args_hash"]:
        raise PlanConflict("argument_hash_mismatch", "the approved invocation was altered")
    return json.loads(decrypt_secret(canonical["env"]))


def execute(principal: Principal, plan_id: str, repo: ServerlessRepo) -> dict:
    """Atomically consume approval, create isolated capacity, and enqueue once."""
    with control_plane_transaction() as conn:
        plan = action_plans.get_plan_for_update(conn, plan_id)
        if not plan or (
            str(plan["tenant_id"]) != principal.tenant_id
            or str(plan["principal_id"]) != principal.principal_id
            or plan.get("client_id") != principal.client_id
        ):
            raise PlanNotFound()
        if plan["action_type"] != ACTION_TYPE:
            raise PlanConflict("wrong_action_type", "the plan does not authorize an invocation")
        if plan["status"] == "succeeded":
            return {**plan["idempotent_response"], "idempotent": True}
        if plan["status"] != "approved":
            raise PlanConflict("approval_required", "approve the invocation before execution")
        if action_plans.is_expired(plan):
            raise PlanConflict("plan_expired", "the invocation quote has expired")
        canonical = plan["canonical_args"]
        request = read_request(plan)

        with conn.cursor(row_factory=dict_row) as cursor:
            endpoint = cursor.execute(
                "SELECT * FROM serverless_endpoints WHERE endpoint_id=%s AND owner_id=%s "
                "AND deleted_at=0 AND NOT single_run FOR SHARE",
                (canonical["endpoint_id"], principal.tenant_id),
            ).fetchone()
        if (
            endpoint is None
            or _digest(asdict(_run_spec(endpoint))) != canonical["execution_fingerprint"]
        ):
            raise PlanConflict(
                "endpoint_changed", "the source endpoint changed. Create a fresh preview"
            )
        try:
            quote = capture_quote(endpoint, conn=conn)
        except ValueError as exc:
            raise LaunchPlanError("price_unavailable", str(exc), status=503) from exc
        if quote["rate_per_gpu_micros"] > canonical["rate_per_gpu_micros"]:
            raise PlanConflict("quote_changed", "GPU rates increased. Create a fresh preview")

        from billing import get_billing_engine

        max_cost = int(plan["estimate_micros"])
        wallet = get_billing_engine().get_wallet(principal.tenant_id, conn=conn)
        if wallet.get("status") == "suspended":
            raise LaunchPlanError("wallet_suspended", "the wallet is suspended", status=402)
        if wallet["available_micros"] < max_cost:
            raise LaunchPlanError(
                "insufficient_funds",
                "available wallet balance is below the approved maximum",
                status=402,
            )
        spec = _run_spec(endpoint)
        spec.spend_limit_micros = max_cost
        spec.action_plan_id = plan_id
        spec.single_run_rate_micros = canonical["rate_per_gpu_micros"]
        run = repo.create_endpoint(spec, conn=conn)
        job = repo.enqueue_job(
            str(run["endpoint_id"]),
            str(run["owner_id"]),
            request["input"],
            idempotency_key=f"invocation:{plan_id}",
            webhook_url=request["webhook_url"],
            conn=conn,
        )
        response = {
            "ok": True,
            "plan_id": plan_id,
            "id": job["job_id"],
            "endpoint_id": run["endpoint_id"],
            "status": job["status"],
            "approved_max_micros": max_cost,
        }
        action_plans.mark_consumed(
            conn,
            plan_id,
            job_id=str(job["job_id"]),
            wallet_hold_id=None,
            idempotent_response=response,
            idempotency_key=f"invocation:{plan_id}",
        )
    return response
