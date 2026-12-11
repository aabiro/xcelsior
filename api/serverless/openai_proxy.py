# Xcelsior — OpenAI-compatible proxy to warm vLLM workers (preset mode)

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

log = logging.getLogger("xcelsior.serverless.openai_proxy")

SUPPORTED_ROUTES = frozenset(
    {
        "chat/completions",
        "completions",
        "embeddings",
        "rerank",
        "score",
        "models",
    }
)

# Preset model-task classification by model id. Embedding/reranker presets launch
# vLLM with --task embed / --task score and expose /v1/embeddings or /v1/rerank.
_RERANK_MARKERS = ("rerank", "reranker", "cross-encoder", "cohere-rerank")
_EMBED_MARKERS = (
    "bge-m3",
    "bge-large",
    "bge-base",
    "bge-small",
    "nomic-embed",
    "gte-",
    "e5-large",
    "e5-base",
    "e5-small",
    "stella",
    "snowflake-arctic-embed",
    "embed",
    "voyage",
)


def model_task(model_ref: str | None) -> str:
    """Classify a preset model as 'embed', 'rerank', or 'chat' (default)."""
    if not model_ref:
        return "chat"
    s = model_ref.lower()
    if any(m in s for m in _RERANK_MARKERS):
        return "rerank"
    if any(m in s for m in _EMBED_MARKERS):
        return "embed"
    return "chat"


CAPABILITY_REQUIREMENTS: dict[str, set[str]] = {
    "embeddings": {"embeddings"},
    "chat/completions": {"chat"},
    "completions": {"completions"},
    "models": {"models"},
}


class OpenAIProxyError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(message)


def normalize_route(path: str) -> str:
    """Strip /openai/v1/ prefix → chat/completions, models, etc."""
    p = path.strip("/")
    for prefix in ("openai/v1/", "v1/"):
        if p.startswith(prefix):
            p = p[len(prefix) :]
    return p


def capability_gate(route: str, endpoint: dict, body: dict | None = None) -> None:
    """
    Reject unsupported routes/features with explicit 4xx (§11.2).

    The OpenAI route must match the endpoint's model task: chat models serve
    /v1/chat/completions, embedding models serve /v1/embeddings, reranker models
    serve /v1/rerank|/v1/score.
    """
    norm = normalize_route(route)
    if norm not in SUPPORTED_ROUTES:
        raise OpenAIProxyError(
            404,
            "route_not_supported",
            f"OpenAI route '/{norm}' is not supported on this endpoint",
        )
    if endpoint.get("mode") == "custom" and norm != "models":
        # Custom images use queue API; OpenAI proxy is preset-only in v1.
        raise OpenAIProxyError(
            400,
            "preset_only",
            "OpenAI proxy is only available for preset (managed) endpoints",
        )

    # Route ↔ model-task must agree (skip 'models', which works for any task).
    task = model_task(endpoint.get("model_ref"))
    if norm == "embeddings" and task != "embed":
        raise OpenAIProxyError(
            400,
            "wrong_model_task",
            f"/v1/embeddings requires an embeddings model; this endpoint serves a {task} model.",
        )
    if norm in ("rerank", "score") and task != "rerank":
        raise OpenAIProxyError(
            400,
            "wrong_model_task",
            f"/v1/{norm} requires a reranker model; this endpoint serves a {task} model.",
        )
    if norm in ("chat/completions", "completions") and task in ("embed", "rerank"):
        alt = "embeddings" if task == "embed" else "rerank"
        raise OpenAIProxyError(
            400,
            "wrong_model_task",
            f"This endpoint serves a {task} model — use /v1/{alt} instead.",
        )

    if body and _body_requests_vision(body) and norm == "chat/completions":
        raise OpenAIProxyError(
            400,
            "vision_not_supported",
            "Vision inputs are not supported on this worker",
        )

    if body and norm in ("chat/completions", "completions", "embeddings"):
        requested_model = str(body.get("model") or "").strip()
        adapters = endpoint.get("lora_adapters") or []
        if requested_model and adapters:
            allowed = {str(endpoint.get("model_ref") or "")} | {
                str(a.get("name") or "") for a in adapters
            }
            if requested_model not in allowed:
                raise OpenAIProxyError(
                    400,
                    "model_not_found",
                    f"Unknown model '{requested_model}'. This endpoint serves: "
                    f"{', '.join(sorted(n for n in allowed if n))}.",
                )


def _body_requests_vision(body: dict) -> bool:
    messages = body.get("messages") or []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


def _job_payload_dict(worker_row: dict) -> dict:
    payload = worker_row.get("job_payload") or {}
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        try:
            import json

            parsed = json.loads(payload)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def worker_base_url(worker_row: dict, http_port: int) -> str | None:
    """Build http://host:port from joined worker/job/host row."""
    payload = _job_payload_dict(worker_row)
    ip = str(worker_row.get("host_ip") or "").strip()
    if not ip:
        ip = str(payload.get("host_ip") or payload.get("ip") or "").strip()
    if not ip:
        return None
    host_port = http_port
    http_ports = payload.get("http_ports") or {}
    if isinstance(http_ports, dict):
        mapped = http_ports.get(str(http_port)) or http_ports.get(http_port)
        if mapped is not None:
            host_port = int(mapped)
    return f"http://{ip}:{host_port}"


def build_upstream_url(worker_row: dict, endpoint: dict, route: str) -> str:
    base = worker_base_url(worker_row, int(endpoint.get("http_port") or 8080))
    if not base:
        raise OpenAIProxyError(503, "worker_unreachable", "Worker is not reachable yet")
    norm = normalize_route(route)
    return f"{base}/v1/{norm}"


def proxy_request(
    worker_row: dict,
    endpoint: dict,
    route: str,
    *,
    method: str = "POST",
    json_body: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout_sec: float = 120.0,
) -> httpx.Response:
    capability_gate(route, endpoint, json_body)
    url = build_upstream_url(worker_row, endpoint, route)
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update({k: v for k, v in headers.items() if k.lower() != "host"})
    from serverless.repo import ServerlessRepo

    try:
        with ServerlessRepo().proxied_request(str(worker_row.get("worker_id") or "")):
            with httpx.Client(timeout=timeout_sec) as client:
                if method.upper() == "GET":
                    resp = client.get(url, headers=hdrs)
                else:
                    resp = client.post(url, json=json_body or {}, headers=hdrs)
        return resp
    except httpx.TimeoutException as e:
        raise OpenAIProxyError(504, "upstream_timeout", str(e)) from e
    except httpx.HTTPError as e:
        raise OpenAIProxyError(502, "upstream_error", str(e)) from e


async def async_proxy_stream_lines(
    worker_row: dict,
    endpoint: dict,
    route: str,
    *,
    json_body: dict | None = None,
    timeout_sec: float = 120.0,
):
    """Async line iterator for upstream OpenAI SSE streams."""
    capability_gate(route, endpoint, json_body)
    url = build_upstream_url(worker_row, endpoint, route)
    timeout = httpx.Timeout(timeout_sec, connect=10.0)
    from serverless.repo import ServerlessRepo

    with ServerlessRepo().proxied_request(str(worker_row.get("worker_id") or "")):
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                url,
                json=json_body or {},
                headers={"Content-Type": "application/json"},
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread())[:500].decode("utf-8", errors="replace")
                    raise OpenAIProxyError(
                        resp.status_code,
                        "upstream_http_error",
                        body or f"Upstream returned {resp.status_code}",
                    )
                async for line in resp.aiter_lines():
                    yield line


def endpoint_accrues_tokens(endpoint: dict | None) -> bool:
    """True when parallel token metering applies (preset chat/embed/rerank only)."""
    if not endpoint or str(endpoint.get("mode") or "") != "preset":
        return False
    task = model_task(str(endpoint.get("model_ref") or ""))
    return task in ("chat", "embed", "rerank")


def upstream_stream_body(payload: dict) -> tuple[dict, bool]:
    """The body sent upstream, and whether the client asked to see usage.

    Upstream is always asked for a usage chunk. The client receives that chunk
    only when its own ``stream_options.include_usage`` was true.
    """
    body = {key: value for key, value in payload.items() if value is not None}
    options = body.get("stream_options") or {}
    if not isinstance(options, dict):
        options = {}
    asked = bool(options.get("include_usage"))
    body["stream_options"] = {**options, "include_usage": True}
    body["stream"] = True
    return body, asked


def content_events_in_line(line: str) -> int:
    """How many content deltas this SSE line carries. A usage-only line is zero."""
    raw = (line or "").strip()
    if not raw.startswith("data:"):
        return 0
    payload = raw[5:].strip()
    if not payload or payload == "[DONE]":
        return 0
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return 0
    count = 0
    for choice in data.get("choices") or []:
        if isinstance(choice, dict) and (choice.get("delta") or {}).get("content"):
            count += 1
    return count


def stream_line_for_client(line: str, *, include_usage: bool) -> str | None:
    """The line to forward, or None when the client should not see it."""
    raw = (line or "").strip()
    if raw in {"data: [DONE]", "data:[DONE]"}:
        return None
    usage = extract_usage_from_stream_line(line)
    if usage is None or include_usage:
        return line
    if not raw.startswith("data:"):
        return None
    try:
        data = json.loads(raw[5:].strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    data.pop("usage", None)
    if content_events_in_line("data: " + json.dumps(data)) == 0:
        return None
    return "data: " + json.dumps(data, separators=(",", ":"))


def extract_usage_from_stream_line(line: str) -> dict[str, int] | None:
    """Parse usage from one OpenAI SSE ``data:`` line (final chunk carries usage)."""
    raw = (line or "").strip()
    if not raw.startswith("data:"):
        return None
    payload = raw[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if isinstance(usage, dict) and usage:
        return extract_usage_from_response({"usage": usage})
    return None


def extract_usage_from_response(payload: dict[str, Any]) -> dict[str, int]:
    """Parse OpenAI/vLLM usage block including prefix-cache token details."""
    usage = payload.get("usage") or {}
    if not isinstance(usage, dict):
        return {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    if not isinstance(prompt_details, dict):
        prompt_details = {}
    cached = int(prompt_details.get("cached_tokens") or usage.get("cached_tokens") or 0)
    completion_details = usage.get("completion_tokens_details") or {}
    if not isinstance(completion_details, dict):
        completion_details = {}
    out: dict[str, int] = {
        "input_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        "cached_tokens": max(0, cached),
    }
    for key in ("accepted_tokens", "rejected_tokens", "draft_tokens"):
        val = completion_details.get(key)
        if val is None:
            val = usage.get(f"speculative_{key}")
        if val is not None:
            try:
                out[key] = int(val)
            except (TypeError, ValueError):
                pass
    return out


def accrue_proxy_token_usage(
    repo: Any,
    endpoint: dict,
    usage: dict[str, int],
    *,
    idempotency_key: str | None = None,
    ttft_ms: int = 0,
    latency_ms: int = 0,
    usage_estimated: bool = False,
) -> dict[str, Any]:
    """Record token cost from a synchronous OpenAI proxy response (parallel meter)."""
    from serverless.metering import token_cost_metadata

    if not endpoint_accrues_tokens(endpoint):
        return {"accrued": False, "reason": "not_token_product"}
    if not usage:
        return {"accrued": False, "reason": "no_usage"}
    endpoint_id = str(endpoint.get("endpoint_id") or "")
    if not endpoint_id:
        return {"accrued": False, "reason": "no_endpoint"}
    if idempotency_key and hasattr(repo, "token_usage_already_recorded"):
        if repo.token_usage_already_recorded(endpoint_id, idempotency_key):
            return {"accrued": False, "reason": "duplicate_idempotency_key"}
    try:
        from serverless.speculative_gate import record_speculative_from_usage

        record_speculative_from_usage(
            str(endpoint.get("model_ref") or ""),
            usage if isinstance(usage, dict) else {"completion_tokens_details": {}},
            tokens_per_sec=(
                (int(usage.get("output_tokens") or 0) * 1000.0 / latency_ms)
                if latency_ms and int(usage.get("output_tokens") or 0) > 0
                else None
            ),
            source="proxy",
        )
    except Exception:
        pass

    meta = token_cost_metadata(
        int(usage.get("input_tokens") or 0),
        int(usage.get("output_tokens") or 0),
        model_ref=str(endpoint.get("model_ref") or ""),
        cached_tokens=int(usage.get("cached_tokens") or 0),
    )
    # The cost function has no estimated flag. The ledger row records it.
    meta["usage_estimated"] = bool(usage_estimated)
    cost = float(meta.get("total_token_cost_cad") or 0.0)
    if cost <= 0:
        return {"accrued": False, "reason": "zero_cost", "metadata": meta}
    repo.accrue_endpoint_token_cost(endpoint_id, cost)
    try:
        from serverless.kv_kpi import record_token_cache_sample

        record_token_cache_sample(
            input_tokens=int(usage.get("input_tokens") or 0),
            cached_tokens=int(usage.get("cached_tokens") or 0),
        )
    except Exception:
        pass
    if idempotency_key and hasattr(repo, "record_token_usage_idempotency"):
        repo.record_token_usage_idempotency(
            endpoint_id,
            idempotency_key,
            meta,
            ttft_ms=ttft_ms,
            latency_ms=latency_ms,
        )
    if hasattr(repo, "increment_endpoint_totals"):
        repo.increment_endpoint_totals(endpoint_id, requests=1)
    return {"accrued": True, "metadata": meta}


def proxy_chat_completions(
    worker_row: dict,
    endpoint: dict,
    body: dict[str, Any],
    *,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    timeout = float(timeout_sec or endpoint.get("request_timeout_sec") or 120)
    resp = proxy_request(
        worker_row,
        endpoint,
        "chat/completions",
        json_body=body,
        timeout_sec=timeout,
    )
    if resp.status_code >= 400:
        raise OpenAIProxyError(
            resp.status_code,
            "upstream_http_error",
            resp.text[:500] or f"Upstream returned {resp.status_code}",
        )
    return resp.json()


async def async_proxy_request(
    worker_row: dict,
    endpoint: dict,
    route: str,
    *,
    method: str = "POST",
    json_body: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout_sec: float = 120.0,
) -> httpx.Response:
    """Same proxy as ``proxy_request``, without holding the event loop."""
    capability_gate(route, endpoint, json_body)
    url = build_upstream_url(worker_row, endpoint, route)
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update({k: v for k, v in headers.items() if k.lower() != "host"})
    from serverless.repo import ServerlessRepo

    try:
        with ServerlessRepo().proxied_request(str(worker_row.get("worker_id") or "")):
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                if method.upper() == "GET":
                    return await client.get(url, headers=hdrs)
                return await client.post(url, json=json_body or {}, headers=hdrs)
    except httpx.TimeoutException as e:
        raise OpenAIProxyError(504, "upstream_timeout", str(e)) from e
    except httpx.HTTPError as e:
        raise OpenAIProxyError(502, "upstream_error", str(e)) from e


async def async_proxy_chat_completions(
    worker_row: dict,
    endpoint: dict,
    body: dict[str, Any],
    *,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    timeout = float(timeout_sec or endpoint.get("request_timeout_sec") or 120)
    resp = await async_proxy_request(
        worker_row,
        endpoint,
        "chat/completions",
        json_body=body,
        timeout_sec=timeout,
    )
    if resp.status_code >= 400:
        raise OpenAIProxyError(
            resp.status_code,
            "upstream_http_error",
            resp.text[:500] or f"Upstream returned {resp.status_code}",
        )
    return resp.json()
