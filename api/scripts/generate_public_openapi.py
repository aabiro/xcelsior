#!/usr/bin/env python3
"""Generate the public/client-facing OpenAPI spec.

The FastAPI app exposes many internal worker, admin, maintenance, and callback
endpoints that should not appear in customer-facing docs or the public SDK.
This generator keeps a small, curated operation allowlist and intersects it
with the Fern override file so only explicitly published routes remain.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
FERN_DIR = ROOT / "fern"
OVERRIDES_PATH = FERN_DIR / "openapi-overrides.yml"
OUTPUT_PATH = FERN_DIR / "openapi.json"
PUBLIC_OUTPUT_PATH = ROOT / "public" / "openapi.json"
HTTP_METHODS = {"get", "post", "put", "patch", "delete", "head", "options"}
CLIENT_OPERATION_ALLOWLIST = {
    ("/.well-known/oauth-authorization-server", "get"),
    ("/oauth/authorize", "get"),
    ("/oauth/token", "post"),
    ("/oauth/device/authorize", "post"),
    ("/api/auth/register", "post"),
    ("/api/auth/login", "post"),
    ("/api/auth/me", "get"),
    ("/api/auth/logout", "post"),
    ("/api/artifacts/upload", "post"),
    ("/api/artifacts/download", "post"),
    ("/api/artifacts/{job_id}", "get"),
    ("/api/artifacts/{job_id}/expiry", "get"),
    ("/api/billing/payment-intent", "post"),
    ("/api/billing/paypal/enabled", "get"),
    ("/api/billing/paypal/create-order", "post"),
    ("/api/billing/paypal/capture-order", "post"),
    ("/api/billing/wallet/{customer_id}", "get"),
    ("/api/billing/wallet/{customer_id}/deposit", "post"),
    ("/api/billing/wallet/{customer_id}/history", "get"),
    ("/api/billing/wallet/{customer_id}/depletion", "get"),
    ("/api/billing/usage/{customer_id}", "get"),
    ("/api/billing/invoices/{customer_id}", "get"),
    ("/api/billing/receipts", "get"),
    ("/api/billing/invoice/{customer_id}", "get"),
    ("/api/billing/invoice/{customer_id}/download", "get"),
    ("/api/pricing/estimate", "post"),
    ("/api/pricing/reference", "get"),
    ("/api/v2/billing/auto-topup", "get"),
    ("/api/v2/billing/auto-topup", "post"),
    ("/instance", "post"),
    ("/instances", "get"),
    ("/instance/{job_id}", "get"),
    ("/api/instances/{job_id}/receipt", "get"),
    ("/instances/{job_id}/cancel", "post"),
    ("/instances/{job_id}/logs", "get"),
    ("/tiers", "get"),
    ("/marketplace/search", "get"),
    ("/marketplace", "get"),
    ("/marketplace/stats", "get"),
    ("/api/v2/marketplace/search", "post"),
    ("/api/v2/hosts/{host_id}/evidence", "get"),
    ("/api/v2/marketplace/spot-prices", "get"),
    ("/api/v2/marketplace/spot-prices/{gpu_model}/history", "get"),
    ("/api/v2/marketplace/stats", "get"),
    ("/api/v2/marketplace/reservations", "post"),
    ("/api/v2/marketplace/reservations/{reservation_id}", "delete"),
    ("/api/v2/volumes", "get"),
    ("/api/v2/volumes", "post"),
    ("/api/v2/volumes/{volume_id}", "get"),
    ("/api/v2/volumes/{volume_id}", "delete"),
    ("/api/v2/volumes/{volume_id}", "patch"),
    ("/api/v2/volumes/{volume_id}/attach", "post"),
    ("/api/v2/volumes/{volume_id}/detach", "post"),
    ("/api/inference", "post"),
    ("/api/inference/{job_id}", "get"),
    ("/api/inference/models/available", "get"),
    ("/v1/inference", "post"),
    ("/v1/inference/async", "post"),
    ("/v1/inference/{job_id}", "get"),
    ("/api/v2/serverless/enabled", "get"),
    ("/api/v2/serverless/endpoints", "get"),
    ("/api/v2/serverless/endpoints", "post"),
    ("/api/v2/serverless/endpoints/{endpoint_id}", "get"),
    ("/api/v2/serverless/endpoints/{endpoint_id}", "patch"),
    ("/api/v2/serverless/endpoints/{endpoint_id}", "delete"),
    ("/api/v2/serverless/endpoints/{endpoint_id}/health", "get"),
    ("/api/v2/serverless/endpoints/{endpoint_id}/usage", "get"),
    ("/api/v2/serverless/endpoints/{endpoint_id}/keys", "get"),
    ("/api/v2/serverless/endpoints/{endpoint_id}/keys", "post"),
    ("/api/v2/serverless/endpoints/{endpoint_id}/keys/{key_id}", "delete"),
    ("/v1/serverless/{endpoint_id}/run", "post"),
    ("/v1/serverless/{endpoint_id}/runsync", "post"),
    ("/v1/serverless/{endpoint_id}/status/{job_id}", "get"),
    ("/v1/serverless/{endpoint_id}/stream/{job_id}", "get"),
    ("/v1/serverless/{endpoint_id}/cancel/{job_id}", "post"),
    ("/v1/serverless/{endpoint_id}/openai/v1/chat/completions", "post"),
    ("/v1/serverless/{endpoint_id}/openai/v1/models", "get"),
    ("/api/v2/inference/endpoints", "get"),
    ("/api/v2/inference/endpoints", "post"),
    ("/api/v2/inference/endpoints/{endpoint_id}", "get"),
    ("/api/v2/inference/endpoints/{endpoint_id}", "delete"),
    ("/api/v2/inference/endpoints/{endpoint_id}/health", "get"),
    ("/api/v2/inference/endpoints/{endpoint_id}/usage", "get"),
    ("/api/v2/gpu/available", "get"),
    ("/api/reputation/{entity_id}", "get"),
    ("/api/instances/{job_id}/telemetry", "get"),
    ("/instances/{job_id}/terminate", "post"),
    # The surface a Terraform provider (or any unattended client) needs: SSH
    # keys, the launch and endpoint plans every launch goes through, the
    # read-only quote `terraform plan` asks, and the caller's spend envelope.
    ("/api/ssh/keys", "post"),
    ("/api/ssh/keys", "get"),
    ("/api/ssh/keys/{key_id}", "delete"),
    ("/api/v1/launch-plans", "post"),
    ("/api/v1/launch-plans/quote", "post"),
    ("/api/v1/launch-plans/{plan_id}", "get"),
    ("/api/v1/launch-plans/{plan_id}/approve", "post"),
    ("/api/v1/launch-plans/{plan_id}/revoke", "post"),
    ("/api/v1/launch-plans/{plan_id}/execute", "post"),
    ("/api/v1/serverless/endpoint-plans", "post"),
    ("/api/v1/serverless/endpoint-plans/{plan_id}/execute", "post"),
    ("/api/v1/serverless/job-plans", "post"),
    ("/api/v1/serverless/job-plans/{plan_id}/execute", "post"),
    ("/api/v1/spend-envelope", "get"),
    ("/instances/{job_id}/start", "post"),
    ("/instances/{job_id}/stop", "post"),
    ("/api/events/{entity_type}/{entity_id}", "get"),
}

PUBLIC_SURFACE_NOTE = (
    "This published OpenAPI document contains the public developer surface only. "
    "Account settings, internal worker, admin, maintenance, and callback endpoints "
    "are intentionally omitted."
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI

from api import app


def _live_app_schema() -> dict:
    """The app's *real* OpenAPI schema — not the curated file the app serves.

    ``api.py`` reassigns ``app.openapi`` to a function that reads this script's
    own previous output back off disk (that is how ``/openapi.json`` serves the
    curated spec at runtime). Calling ``app.openapi()`` here therefore fed the
    generator its own last output, and the generator became a fixpoint on a
    file rather than a projection of the application:

    - the "public developer surface only" note was appended once per run, so
      the published spec had accumulated ten copies of it;
    - component ordering was reshuffled on every run, churning ~900 lines of
      diff and making any spec-drift check meaningless;
    - and worst, an allowlisted operation whose request or response model
      changed in the app never updated here, because the app was no longer the
      source. The spec could silently drift from the API it documents.

    ``FastAPI.openapi`` is reached through the class, which bypasses the
    instance attribute and builds the schema from the live routes exactly as
    FastAPI itself would.
    """
    return copy.deepcopy(FastAPI.openapi(app))


# Title-case words that should render as proper acronyms / brand casing in the
# docs sidebar (Fern uses the operation `summary` as the endpoint title).
_ACRONYMS = {
    "Api": "API",
    "Oauth": "OAuth",
    "Paypal": "PayPal",
    "Gpu": "GPU",
    "Ssh": "SSH",
    "Url": "URL",
    "Id": "ID",
    "Llm": "LLM",
    "Ca": "CA",
}


# Longest first: Fern sidebar titles sit under a group (Auth, Billing, …), so
# strip redundant resource prefixes left over from FastAPI function names.
_STRIP_PREFIXES = (
    "V1 Inference ",
    "Inference Compat ",
    "Inference ",
    "Serverless ",
    "Billing ",
    "Marketplace ",
    "Volume ",
    "Artifact ",
    "Auth ",
    "Submit Instance ",
    "Get Instance ",
    "List Instances ",
    "Cancel Instance ",
    "Instance ",
    "Get Marketplace ",
    "List Artifacts ",
)


def _clean_summary(summary: str) -> str:
    """Strip FastAPI ``Api `` noise and redundant group prefixes for Fern titles.

    Examples:
    - ``Api Auth Login`` -> ``Login``
    - ``Api List Artifacts`` -> ``List``
    - ``Serverless List Endpoints`` -> ``List Endpoints``
    """
    text = (summary or "").strip()
    if text.lower().startswith("api "):
        text = text[4:].strip()
    words = [_ACRONYMS.get(word, word) for word in text.split()]
    text = " ".join(words).strip()
    while True:
        stripped = text
        for prefix in _STRIP_PREFIXES:
            if text.startswith(prefix):
                text = text[len(prefix) :].strip()
                break
        if text == stripped:
            break
    return text


def _load_allowlist() -> set[tuple[str, str]]:
    overrides = yaml.safe_load(OVERRIDES_PATH.read_text(encoding="utf-8")) or {}
    allowlist: set[tuple[str, str]] = set()
    for path, methods in (overrides.get("paths") or {}).items():
        if not isinstance(methods, dict):
            continue
        for method, meta in methods.items():
            if method.lower() not in HTTP_METHODS or not isinstance(meta, dict):
                continue
            if meta.get("x-fern-ignore"):
                continue
            allowlist.add((path, method.lower()))
    return allowlist


def _walk_refs(node, refs: set[tuple[str, str]]) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/components/"):
            _, _, section, name = ref.split("/", 3)
            refs.add((section, name))
        for value in node.values():
            _walk_refs(value, refs)
    elif isinstance(node, list):
        for item in node:
            _walk_refs(item, refs)


def _prune_components(spec: dict) -> None:
    components = copy.deepcopy(spec.get("components") or {})
    if not components:
        return

    refs: set[tuple[str, str]] = set()
    _walk_refs(spec.get("paths", {}), refs)

    kept: dict[str, dict] = {}
    seen: set[tuple[str, str]] = set()
    # A sorted worklist, not `set.pop()`. Set iteration order over strings
    # varies with PYTHONHASHSEED, which differs per process, so the traversal
    # emitted components in a different order on every run — semantically
    # identical output that rewrote ~900 lines of the file each time and made a
    # spec-drift check unable to tell a real change from reshuffled noise.
    pending = sorted(refs)
    while pending:
        section, name = pending.pop()
        if (section, name) in seen:
            continue
        seen.add((section, name))
        section_items = components.get(section) or {}
        if name not in section_items:
            continue
        kept.setdefault(section, {})[name] = section_items[name]
        nested: set[tuple[str, str]] = set()
        _walk_refs(section_items[name], nested)
        pending.extend(sorted(nested - seen))

    # Keep security schemes referenced from global or operation-level security blocks.
    security_names: set[str] = set()
    for security_block in spec.get("security") or []:
        if isinstance(security_block, dict):
            security_names.update(security_block.keys())
    for path_item in (spec.get("paths") or {}).values():
        if not isinstance(path_item, dict):
            continue
        for operation in path_item.values():
            if not isinstance(operation, dict):
                continue
            for security_block in operation.get("security") or []:
                if isinstance(security_block, dict):
                    security_names.update(security_block.keys())
    if security_names and (components.get("securitySchemes") or {}):
        kept.setdefault("securitySchemes", {})
        for name in sorted(security_names):
            scheme = components["securitySchemes"].get(name)
            if scheme is not None:
                kept["securitySchemes"][name] = scheme

    # Emit each section in a stable order so the file is diffable.
    for section, items in kept.items():
        kept[section] = {name: items[name] for name in sorted(items)}

    if kept:
        spec["components"] = kept
    else:
        spec.pop("components", None)


def build_public_spec() -> dict:
    full_spec = _live_app_schema()
    allowlist = _load_allowlist()

    filtered_paths: dict[str, dict] = {}
    for path, path_item in (full_spec.get("paths") or {}).items():
        if not isinstance(path_item, dict):
            continue
        kept_ops: dict[str, dict] = {}
        for method, operation in path_item.items():
            method_lc = method.lower()
            if (
                method_lc not in HTTP_METHODS
                or (path, method_lc) not in allowlist
                or (path, method_lc) not in CLIENT_OPERATION_ALLOWLIST
            ):
                continue
            if isinstance(operation.get("summary"), str):
                operation["summary"] = _clean_summary(operation["summary"])
            kept_ops[method] = operation
        if kept_ops:
            filtered_paths[path] = kept_ops

    full_spec["paths"] = filtered_paths
    full_spec.pop("webhooks", None)

    used_tags = {
        tag
        for path_item in filtered_paths.values()
        for operation in path_item.values()
        for tag in (operation.get("tags") or [])
    }
    if used_tags:
        declared = {
            tag.get("name"): tag
            for tag in (full_spec.get("tags") or [])
            if isinstance(tag, dict) and tag.get("name")
        }
        full_spec["tags"] = [
            declared.get(tag_name, {"name": tag_name}) for tag_name in sorted(used_tags)
        ]

    info = full_spec.setdefault("info", {})
    description = str(info.get("description", "")).strip()
    # Appending unconditionally is what let the note pile up when the generator
    # was reading its own output. Keep it idempotent regardless of the source.
    if description and PUBLIC_SURFACE_NOTE not in description:
        info["description"] = f"{description}\n\n{PUBLIC_SURFACE_NOTE}"

    # Declare a bearer-token security scheme so the Fern API playground renders
    # an Authorization input and attaches `Authorization: Bearer <token>` to
    # every "Try it" request. Without this the playground sends no credentials
    # and the API rejects every call with 401 unauthorized. Added before
    # _prune_components so the (now globally-referenced) scheme is retained.
    components = full_spec.setdefault("components", {})
    schemes = components.setdefault("securitySchemes", {})
    schemes["bearerAuth"] = {
        "type": "http",
        "scheme": "bearer",
        "bearerFormat": "JWT",
        "description": (
            "OAuth access token or API key. Obtain one via the OAuth flow "
            "(`POST /oauth/token`) or from your dashboard, then send it as "
            "`Authorization: Bearer <token>`."
        ),
    }
    full_spec["security"] = [{"bearerAuth": []}]

    # Bootstrap endpoints are how a caller *obtains* a token, so they must stay
    # callable without one. Override the global requirement with empty security.
    public_operations = {
        ("/.well-known/oauth-authorization-server", "get"),
        ("/oauth/authorize", "get"),
        ("/oauth/token", "post"),
        ("/oauth/device/authorize", "post"),
        ("/api/auth/register", "post"),
        ("/api/auth/login", "post"),
    }
    for path, path_item in (full_spec.get("paths") or {}).items():
        for method, operation in path_item.items():
            if (path, method.lower()) in public_operations and isinstance(operation, dict):
                operation["security"] = []

    _prune_components(full_spec)
    return full_spec


def main() -> None:
    spec = build_public_spec()
    payload = json.dumps(spec, indent=2, ensure_ascii=False) + "\n"
    OUTPUT_PATH.write_text(payload, encoding="utf-8")
    PUBLIC_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_OUTPUT_PATH.write_text(payload, encoding="utf-8")
    operation_count = sum(len(path_item) for path_item in spec.get("paths", {}).values())
    print(
        f"Wrote {OUTPUT_PATH} and {PUBLIC_OUTPUT_PATH} with "
        f"{len(spec.get('paths', {}))} paths / {operation_count} operations"
    )


if __name__ == "__main__":
    main()
