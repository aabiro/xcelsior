"""Opt-in product analytics for the API. Never forward request or response bodies."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, NamedTuple
from uuid import UUID, uuid4

if TYPE_CHECKING:
    from opentelemetry.sdk._logs import LoggerProvider
    from posthog import Posthog

log = logging.getLogger("xcelsior.analytics")
_client: Posthog | None = None
_logs: LoggerProvider | None = None


class _Visitor(NamedTuple):
    uid: str
    session: str | None
    trace: str


# Starlette copies this context to the handler, including its sync worker or SSE task.
_visitor: ContextVar[_Visitor | None] = ContextVar("visitor", default=None)
SLOW_API_MS = 1000


def start() -> None:
    """Start one bounded, asynchronous client per API process, after fork."""
    global _client, _logs
    import env_config

    if _client is not None or env_config.resolve_env() == "test":
        return
    token = os.getenv("NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN", "").strip()
    host = os.getenv("NEXT_PUBLIC_POSTHOG_HOST", "").strip().rstrip("/")
    if not token or host not in {"https://us.i.posthog.com", "https://eu.i.posthog.com"}:
        if not env_config.is_production():
            key = "NEXT_PUBLIC_POSTHOG_PROJECT_TOKEN" if not token else "NEXT_PUBLIC_POSTHOG_HOST"
            log.warning(
                "%s variable required by PostHog is missing or un-configured, this causes "
                "events to be silently missed. This error stops appearing once %s is configured",
                key,
                key,
            )
        return
    try:
        from posthog import Posthog

        _client = Posthog(
            token,
            host=host,
            privacy_mode=True,
            disable_geoip=True,
            max_queue_size=500,
            capture_ai_max_queue_size=100,
            timeout=2,
            capture_ai_timeout=2,
            max_retries=0,
        )
    except Exception as exc:
        log.warning("PostHog analytics unavailable (%s)", type(exc).__name__)
        return

    # An isolated provider. Never export existing loggers, trace attributes, or exceptions.
    try:
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
        from opentelemetry.sdk.resources import Resource

        exporter = OTLPLogExporter(
            endpoint=f"{host}/i/v1/logs", headers={"Authorization": f"Bearer {token}"}, timeout=2
        )
        _logs = LoggerProvider(resource=Resource({"service.name": "xcelsior-api"}))
        _logs.add_log_record_processor(BatchLogRecordProcessor(exporter))
    except Exception as exc:
        log.warning("PostHog logs unavailable (%s)", type(exc).__name__)


def stop() -> None:
    global _client, _logs
    for service in (_client, _logs):
        if service is not None:
            try:
                service.shutdown()
            except Exception as exc:
                log.warning("PostHog shutdown failed (%s)", type(exc).__name__)
    _client = _logs = None


def _identity(user: dict | None, request=None, *, consent: bool = False):
    if _client is None or not user:
        return None
    from meta_capi import request_consent
    from synthetic_accounts import is_monitor_account, is_synthetic_user

    if request is not None:
        consent = request_consent(request) is True
    if not consent or is_monitor_account(user) or is_synthetic_user(user):
        return None
    uid = user.get("user_id")
    if not isinstance(uid, str) or not uid or "@" in uid:
        return None
    # Browser headers can join a session, never establish the account identity.
    session = None
    if request is not None and request.headers.get("x-posthog-distinct-id") == uid:
        raw = request.headers.get("x-posthog-session-id", "")
        if len(raw) == 36:
            try:
                session = str(UUID(raw))
            except ValueError:
                pass
    return _Visitor(uid, session, uuid4().hex)


def _send(visitor: _Visitor | None, event: str, properties: dict[str, Any]) -> None:
    if _client is None or visitor is None:
        return
    if visitor.session:
        properties["$session_id"] = visitor.session
    _client.capture(event, distinct_id=visitor.uid, properties=properties)


def capture(event: str, **properties: Any) -> None:
    """Only call with fixed event names and explicitly selected, non-sensitive properties."""
    try:
        _send(_visitor.get(), event, properties)
    except Exception as exc:
        log.warning("PostHog capture failed (%s)", type(exc).__name__)


async def observe(request, user: dict, call_next):
    """Measure the authenticated handler through response headers, not a stream's lifetime."""
    try:
        visitor = _identity(user, request)
    except Exception as exc:
        log.warning("PostHog consent check failed (%s)", type(exc).__name__)
        visitor = None
    if visitor is None:
        return await call_next(request)

    token = _visitor.set(visitor)
    start_time = time.perf_counter()
    status: int | None = None
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    except Exception:
        # An unhandled handler error becomes a 500. Task cancellation has no HTTP status.
        status = 500
        raise
    finally:
        elapsed = (time.perf_counter() - start_time) * 1000
        try:
            route = getattr(request.scope.get("route"), "path_format", None)
            if route and status is not None and (elapsed >= SLOW_API_MS or status >= 500):
                fields = dict(
                    route=route, method=request.method, status=status, duration_ms=round(elapsed)
                )
                if elapsed >= SLOW_API_MS:
                    capture("api_request_slow", **fields)
                if status >= 500:
                    capture("api_request_failed", **fields)
                if _logs is not None:
                    from opentelemetry._logs import SeverityNumber
                    from opentelemetry.context import Context

                    level = SeverityNumber.ERROR if status >= 500 else SeverityNumber.WARN
                    _logs.get_logger("xcelsior.api.performance").emit(
                        body="API request failed" if status >= 500 else "Slow API request",
                        attributes=fields,
                        context=Context(),
                        severity_number=level,
                        severity_text=level.name,
                    )
        except Exception as exc:
            log.warning("PostHog request reporting failed (%s)", type(exc).__name__)
        finally:
            _visitor.reset(token)


def email_verified(user: dict, request) -> None:
    # Public auth routes are outside the authenticated middleware.
    try:
        _send(_identity(user, request), "user_email_verified", {})
    except Exception as exc:
        log.warning("PostHog verification capture failed (%s)", type(exc).__name__)


def deposit_completed(user: dict | None, credit: dict, method: str, consent: bool) -> None:
    # A webhook has no browser session. A retried payment can return the original credit.
    try:
        if credit.get("dedup") is False:
            _send(
                _identity(user, consent=consent),
                "credits_deposit_completed",
                {"payment_method": method},
            )
    except Exception as exc:
        log.warning("PostHog deposit capture failed (%s)", type(exc).__name__)


@contextmanager
def generation(provider: str, model: str):
    """Time one real provider stream. Never include prompts, tool arguments or outputs."""
    usage: dict[str, Any] = {}
    visitor = _visitor.get()
    if visitor is None:
        yield usage
        return
    fields: dict[str, Any] = {
        "$ai_provider": provider,
        "$ai_model": model,
        "$ai_stream": True,
        "$ai_trace_id": visitor.trace,
        "$ai_session_id": visitor.session,
    }
    started = time.perf_counter()
    try:
        yield usage
    except (GeneratorExit, asyncio.CancelledError):
        # The visitor closed the stream or the request was cancelled: the
        # provider did not fail, so this is not counted as an error.
        fields["cancelled"] = True
        raise
    except BaseException as exc:
        fields["$ai_is_error"] = True
        fields["$ai_error"] = type(exc).__name__
        raise
    finally:
        fields["$ai_latency"] = time.perf_counter() - started
        for key, prop in (
            ("prompt_tokens", "$ai_input_tokens"),
            ("completion_tokens", "$ai_output_tokens"),
        ):
            count = usage.get(key)
            if isinstance(count, int) and count >= 0:
                fields[prop] = count
        capture("$ai_generation", **fields)


def job_submitted(job: dict) -> None:
    _job_event(job, "gpu_job_submitted")


def job_exit(job: dict, outcome: str) -> None:
    """Distinguish a queued cancellation, an accepted stop request and termination."""
    _job_event(job, "gpu_job_exit_requested", outcome)


def _job_event(job: dict, event: str, outcome: str | None = None) -> None:
    if _visitor.get() is None:
        return
    try:
        from host_metadata import CANONICAL_GPU_MODELS, normalize_gpu_model

        model = normalize_gpu_model(job.get("gpu_model") or job.get("host_gpu_model") or "")
        fields: dict[str, Any] = {"gpu_model": model if model in CANONICAL_GPU_MODELS else None}
        # Job IDs are short. An unkeyed hash would expose them to enumeration.
        secret = os.getenv("XCELSIOR_PRIVACY_REFERENCE_SECRET", "").strip()
        job_id = job.get("job_id")
        if secret and job_id:
            message = f"posthog:gpu-job:v1:{job_id}".encode()
            fields["job_ref"] = hmac.digest(secret.encode(), message, "sha256").hex()
        if outcome is not None:
            submitted = float(job.get("submitted_at") or 0)
            fields.update(
                previous_status=job.get("status"),
                outcome=outcome,
                age_seconds=round(time.time() - submitted) if submitted > 0 else None,
                started=bool(job.get("started_at")),
            )
        capture(event, **fields)
    except Exception as exc:
        log.warning("PostHog job capture failed (%s)", type(exc).__name__)
