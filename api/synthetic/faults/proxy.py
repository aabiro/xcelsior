"""Fault injection for the synthetic monitor: production, broken on the way back.

mitmdump runs two reverse proxies, localhost:8899 -> https://xcelsior.ca and
localhost:8898 -> https://mcp.xcelsior.ca, and the monitor is pointed at them
(SYNTHETIC_BASE_URL, SYNTHETIC_MCP_URL). Production is never changed: a fault
rewrites an answer on its way back to the monitor, or answers a request
itself without forwarding it. Every write a fault is about (a register, an
approve, a webhook, a cross-site POST) is answered here and never reaches
production.

FAULTS (comma-separated names from catalogue.json) picks the faults. With
none, the proxy only translates origins, and the monitor must do exactly what
it does against production. Each time a fault fires it writes a line to
FAULT_LOG, so a fault the monitor never triggered (it never made that call)
is reported as not exercised, which is an escape too.

Run by run.py; see the catalogue for what each fault stands for.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from typing import Any

from mitmproxy import http

_SITE_PORT, _MCP_PORT = os.environ.get("FAULT_PORTS", "8899,8898").split(",")
LOCAL = {
    "xcelsior.ca": f"http://localhost:{_SITE_PORT}",
    "mcp.xcelsior.ca": f"http://localhost:{_MCP_PORT}",
}
UPSTREAM = {host: f"https://{host}" for host in LOCAL}
ON = {f.strip() for f in os.environ.get("FAULTS", "").split(",") if f.strip()}
LOG = open(
    os.environ.get("FAULT_LOG", os.devnull), "a", buffering=1
)  # noqa: SIM115 - lives as long as the proxy
NOBODY = "00000000-0000-4000-8000-000000000000"
EVIL = "https://evil.example"

#: What the proxy has seen, for faults that depend on an earlier call.
SEEN: dict = {
    "target_gpu": None,
    "me": {},
    "logged_out": set(),
    "oauth": {},
    "deleted_clients": set(),
}


def fired(name: str, flow: http.HTTPFlow) -> None:
    LOG.write(f"{name}\t{flow.request.method} {flow.request.path[:120]}\n")


def browser(flow: http.HTTPFlow) -> bool:
    """A request made by a page in the browser, not by Playwright's API client."""
    return "sec-fetch-mode" in flow.request.headers


def document(flow: http.HTTPFlow) -> bool:
    return flow.request.headers.get("sec-fetch-dest") == "document"


def bearer(flow: http.HTTPFlow) -> str:
    auth = flow.request.headers.get("authorization", "")
    return auth[7:] if auth.lower().startswith("bearer ") else ""


def signed_in(flow: http.HTTPFlow) -> bool:
    return bool(bearer(flow)) or "xcelsior_session=" in flow.request.headers.get("cookie", "")


def answer(
    flow: http.HTTPFlow, status: int, body: object | str, headers: dict | None = None
) -> None:
    text = body if isinstance(body, str) else json.dumps(body)
    ctype = "text/html; charset=utf-8" if isinstance(body, str) else "application/json"
    flow.response = http.Response.make(
        status, text.encode(), {"Content-Type": ctype, **(headers or {})}
    )


def jwt_alg(token: str) -> str:
    head = token.split(".")[0]
    try:
        return json.loads(base64.urlsafe_b64decode(head + "=" * (-len(head) % 4))).get("alg", "")
    except Exception:
        return ""


ERROR_PAGE = "<!doctype html><html><body><h1>500</h1><p>Internal Server Error</p></body></html>"
ERROR_JSON = {"detail": "Internal Server Error"}


async def request(flow: http.HTTPFlow) -> None:
    host = flow.request.host
    local, upstream = LOCAL.get(host, ""), UPSTREAM.get(host, "")
    for name in ("origin", "referer"):
        if name in flow.request.headers:
            flow.request.headers[name] = flow.request.headers[name].replace(local, upstream)
    path, method = flow.request.path.split("?")[0], flow.request.method
    referer = flow.request.headers.get("referer", "")
    token = bearer(flow)

    if host == "mcp.xcelsior.ca":
        if "mcp_down" in ON and path == "/mcp":
            fired("mcp_down", flow)
            answer(flow, 502, "<html><body><h1>502 Bad Gateway</h1></body></html>")
        return
    if host != "xcelsior.ca":
        return

    # Answered here, never forwarded: (fault, condition, status, body).
    answers = [
        ("healthz_down", path == "/healthz", 503, {"ok": False}),
        (
            "homepage_js_404",
            browser(flow) and path.startswith("/_next/static/chunks/"),
            404,
            "Not Found",
        ),
        ("signup_page_500", document(flow) and path == "/register", 500, ERROR_PAGE),
        ("register_500", method == "POST" and path == "/api/auth/register", 500, ERROR_JSON),
        ("oauth_token_500", method == "POST" and path == "/oauth/token", 500, ERROR_JSON),
        (
            "wallet_cross",
            path.startswith("/api/billing/wallet/cust-00000000"),
            200,
            {"wallet": {"customer_id": "cust-00000000", "balance_micros": 0}},
        ),
        (
            "forged_token_accepted",
            jwt_alg(token) == "none" and path == "/api/agent-keys",
            200,
            {"ok": True, "keys": []},
        ),
        (
            "revoked_plan_approvable",
            method == "POST"
            and re.fullmatch(r"/api/v1/launch-plans/[^/]+/approve", path) is not None,
            200,
            {"ok": True},
        ),
        (
            "oversized_body_500",
            method == "POST"
            and path == "/api/auth/login"
            and len(flow.request.raw_content or b"") > 1_000_000,
            500,
            ERROR_JSON,
        ),
        ("dashboard_api_500", browser(flow) and path == "/instances", 500, ERROR_JSON),
        (
            "csrf_guard_off",
            method == "POST" and flow.request.headers.get("origin") == EVIL,
            200,
            {"feasible": True, "eligible_hosts": 1},
        ),
        (
            "admin_route_open",
            path == "/api/admin/overview" and bool(token) and not browser(flow),
            200,
            {"ok": True, "users": 12, "revenue_cad": 1234.5},
        ),
        (
            "guarded_route_open_to_stranger",
            path == "/api/auth/sessions" and not signed_in(flow),
            200,
            {"ok": True, "sessions": [{"id": "s1", "ip": "203.0.113.9"}]},
        ),
        (
            "foreign_record_readable",
            path == f"/api/billing/invoices/{NOBODY}" and signed_in(flow),
            200,
            {"ok": True, "invoices": []},
        ),
        (
            "stripe_webhook_unconfigured",
            method == "POST" and path == "/api/providers/webhook",
            503,
            {"detail": "Stripe webhook secret is not configured"},
        ),
        (
            "stripe_webhook_accepts_unsigned",
            method == "POST" and path == "/api/providers/webhook",
            200,
            {"received": True},
        ),
        (
            "user_route_500",
            path == "/api/billing/receipts" and signed_in(flow) and not browser(flow),
            500,
            ERROR_JSON,
        ),
        (
            "route_disappears",
            path == "/api/billing/payment-methods" and signed_in(flow) and not browser(flow),
            404,
            {"detail": "Not Found"},
        ),
        ("public_page_500", document(flow) and path == "/about", 500, ERROR_PAGE),
        (
            "status_page_api_500",
            browser(flow) and path == "/api/status" and "/status" in referer,
            500,
            ERROR_JSON,
        ),
        ("dashboard_page_500", document(flow) and path == "/dashboard/settings", 500, ERROR_PAGE),
        (
            "admin_data_leak",
            browser(flow) and path.startswith("/api/admin/") and "/dashboard/admin" in referer,
            200,
            {"ok": True, "users": []},
        ),
    ]
    for name, matches, status, body in answers:
        if name in ON and matches:
            fired(name, flow)
            return answer(flow, status, body)

    if "register_admin_allowed" in ON and method == "POST" and path == "/api/auth/register":
        try:
            role = json.loads(flow.request.content or b"{}").get("role")
        except Exception:
            role = None
        if role == "admin":
            fired("register_admin_allowed", flow)
            return answer(flow, 201, {"ok": True, "user": {"role": "admin"}})
    if "slow_status" in ON and path == "/api/status":
        fired("slow_status", flow)
        await asyncio.sleep(3.5)
    if (
        "logout_not_revoked" in ON
        and path == "/api/auth/me"
        and token in SEEN["logged_out"]
        and token in SEEN["me"]
    ):
        fired("logout_not_revoked", flow)
        return answer(flow, 200, SEEN["me"][token])
    if token and token in SEEN["oauth"]:
        if "credentials_scope_leak" in ON and re.fullmatch(r"/api/billing/wallet/[^/]+", path):
            fired("credentials_scope_leak", flow)
            return answer(flow, 200, {"wallet": {"balance_micros": 0}})
        if (
            "credentials_token_survives_delete" in ON
            and SEEN["oauth"][token] in SEEN["deleted_clients"]
            and path == "/api/v2/serverless/preset-token-pricing"
        ):
            fired("credentials_token_survives_delete", flow)
            return answer(flow, 200, {"quotes": {}})
    if method == "POST" and path == "/oauth/token":
        flow.metadata["client_id"] = flow.request.urlencoded_form.get("client_id", "")
    if method == "DELETE" and path.startswith("/api/oauth/clients/"):
        SEEN["deleted_clients"].add(path.rsplit("/", 1)[1])
    if method == "POST" and path == "/api/auth/logout" and token:
        SEEN["logged_out"].add(token)


def responseheaders(flow: http.HTTPFlow) -> None:
    """Pass event streams through as they come: buffered, they never end."""
    if "text/event-stream" in (flow.response.headers.get("content-type") or ""):
        flow.response.stream = True


def walk_drop(node: Any, target: str) -> Any:
    if isinstance(node, list):
        return [
            walk_drop(x, target) for x in node if not (isinstance(x, dict) and target in x.values())
        ]
    if isinstance(node, dict):
        return {k: walk_drop(v, target) for k, v in node.items()}
    return node


def shift_digits(text: str) -> str:
    return re.sub(r"\d", lambda m: str((int(m.group()) + 1) % 10), text)


def mcp_text(flow: http.HTTPFlow, change) -> None:
    raw: str = flow.response.get_text() or ""
    lines: list[str] = raw.splitlines()
    for i, line in enumerate(lines):
        payload = line[5:].strip() if line.startswith("data:") else line.strip()
        if not payload.startswith("{"):
            continue
        msg = json.loads(payload)
        for part in (msg.get("result") or {}).get("content") or []:
            if isinstance(part.get("text"), str):
                part["text"] = change(part["text"])
        lines[i] = ("data: " if line.startswith("data:") else "") + json.dumps(msg)
    flow.response.set_text("\n".join(lines) + ("\n" if raw.endswith("\n") else ""))


def headers_only(flow: http.HTTPFlow) -> None:
    """Faults in the headers, which apply to any answer, JSON or not."""
    h = flow.response.headers
    path = flow.request.path.split("?")[0]
    if "cors_reflects_origin" in ON and flow.request.headers.get("origin") == EVIL:
        fired("cors_reflects_origin", flow)
        h["access-control-allow-origin"] = EVIL
        h["access-control-allow-credentials"] = "true"
    if "framing_allowed" in ON and not browser(flow) and path in ("/", "/login", "/pricing"):
        if "content-security-policy" in h:
            fired("framing_allowed", flow)
            h["content-security-policy"] = re.sub(
                r"frame-ancestors [^;]+", "frame-ancestors *", h["content-security-policy"]
            )
    if ("server_version" in ON or "server_version_sweep" in ON) and path in (
        "/",
        "/login",
        "/pricing",
    ):
        fired("server_version" if "server_version" in ON else "server_version_sweep", flow)
        h["server"] = "nginx/1.28.3"
    if "session_cookie_unsafe" in ON and not browser(flow) and path == "/api/auth/login":
        cookies = h.get_all("set-cookie")
        if cookies:
            fired("session_cookie_unsafe", flow)
            h.set_all(
                "set-cookie",
                [
                    (
                        re.sub(r";\s*HttpOnly", "", c, flags=re.I)
                        if c.startswith("xcelsior_session=")
                        else c
                    )
                    for c in cookies
                ],
            )
    if (
        "login_no_cookie" in ON
        and browser(flow)
        and path == "/api/auth/login"
        and flow.request.method == "POST"
    ):
        fired("login_no_cookie", flow)
        h.pop("set-cookie", None)


def response(flow: http.HTTPFlow) -> None:
    host = flow.request.host
    if host not in LOCAL or flow.response is None or flow.response.stream:
        return
    local, upstream = LOCAL[host], UPSTREAM[host]
    h = flow.response.headers
    if "location" in h:
        h["location"] = h["location"].replace(upstream, local)
    # The monitor talks plain HTTP to the proxy: no HSTS, no upgrade, no
    # cookie domain, or the browser would leave for production.
    h.pop("strict-transport-security", None)
    for name in ("content-security-policy", "content-security-policy-report-only"):
        if name in h:
            h[name] = re.sub(r"\s*upgrade-insecure-requests;?", "", h[name])
    cookies = h.get_all("set-cookie")
    if cookies:
        h.set_all("set-cookie", [re.sub(r";\s*Domain=[^;]*", "", c, flags=re.I) for c in cookies])

    path, method = flow.request.path.split("?")[0], flow.request.method
    ctype = h.get("content-type", "")

    if host == "mcp.xcelsior.ca":
        if "mcp_wrong_balance" in ON and method == "POST" and flow.request.content:
            try:
                req = json.loads(flow.request.content)
            except Exception:
                req = {}
            if (
                req.get("method") == "tools/call"
                and (req.get("params") or {}).get("name") == "get_wallet_balance"
            ):
                fired("mcp_wrong_balance", flow)
                mcp_text(flow, shift_digits)
        return

    headers_only(flow)
    # The bundle bakes NEXT_PUBLIC_API_URL=https://xcelsior.ca in: same-origin on
    # production, cross-origin through the proxy. Translate it like Location,
    # in JavaScript only: the HTML carries Next's streamed page data, whose
    # text chunks are length-prefixed, and rewriting a URL inside one breaks
    # the page ("Connection closed", React error 412).
    if "javascript" in ctype and upstream.encode() in (flow.response.content or b""):
        flow.response.set_text((flow.response.get_text() or "").replace(upstream, local))
    if "json" not in ctype or flow.response.status_code != 200:
        return
    loaded = json.loads(flow.response.get_text() or "null")
    if not isinstance(loaded, dict):
        return
    body: dict[str, Any] = loaded
    before = json.dumps(body)
    token = bearer(flow)

    if path == "/api/auth/me" and token and body.get("user"):
        SEEN["me"][token] = body
    # A leak needs both guards gone: the dashboard shows the admin pages only
    # to a user /api/auth/me calls an admin (it fetches nothing otherwise),
    # and the admin routes answer (the request-phase half, above).
    if (
        "admin_data_leak" in ON
        and path == "/api/auth/me"
        and browser(flow)
        and "/dashboard/admin" in flow.request.headers.get("referer", "")
        and isinstance(body.get("user"), dict)
    ):
        body["user"].update({"is_admin": True, "role": "admin"})
    if path == "/oauth/token" and body.get("access_token"):
        SEEN["oauth"][body["access_token"]] = flow.metadata.get("client_id", "")
    if path == "/api/mcp/quick-connect" and body.get("mcp_url"):
        body["mcp_url"] = body["mcp_url"].replace(
            UPSTREAM["mcp.xcelsior.ca"], LOCAL["mcp.xcelsior.ca"]
        )
    if path == "/api/v2/gpu/available" and body.get("gpus"):
        offered = [g for g in body["gpus"] if g.get("count_available", 0) > 0] or body["gpus"]
        SEEN["target_gpu"] = SEEN["target_gpu"] or offered[0]["gpu_model"]
        if "inventory_malformed" in ON and not browser(flow):
            fired("inventory_malformed", flow)
            body["gpus"][-1]["vram_gb"] = 0
    if "status_degraded" in ON and path == "/api/status":
        for svc in body.get("services", []):
            if svc.get("required"):
                fired("status_degraded", flow)
                svc["state"] = "degraded"
                break
    if "ratecard_unpriced" in ON and path == "/api/pricing/reference" and body.get("pricing"):
        fired("ratecard_unpriced", flow)
        last = list(body["pricing"])[-1]
        body["pricing"][last]["base_rate_cad"] = 0
    if "quote_off" in ON and method == "POST" and path == "/api/v1/launch-plans":
        est = body.get("estimate") or (body.get("plan") or {}).get("estimate")
        if est and "hourly_burn_micros" in est:
            fired("quote_off", flow)
            est["hourly_burn_micros"] += 10_000
    if "placement_infeasible" in ON and path == "/api/v1/placements/simulate":
        fired("placement_infeasible", flow)
        availability = body.setdefault("availability", {})
        availability.update(
            {"feasible": False, "eligible_hosts": 0, "reason": "no host has a free GPU"}
        )
    if (
        "serverless_unpriced" in ON
        and path == "/api/v2/serverless/preset-token-pricing"
        and body.get("quotes")
    ):
        fired("serverless_unpriced", flow)
        first = list(body["quotes"])[0]
        body["quotes"][first]["output_price_cad_per_m"] = 0
    if (
        "foreign_instance" in ON
        and path == "/instances"
        and not browser(flow)
        and isinstance(body.get("instances"), list)
    ):
        fired("foreign_instance", flow)
        body["instances"].append(
            {"job_id": "job-foreign", "owner": "cust-someone-else", "status": "running"}
        )
    wallet = body.get("wallet")
    if isinstance(wallet, dict) and re.fullmatch(r"/api/billing/wallet/[^/]+", path):
        if "wallet_float" in ON and not browser(flow):
            fired("wallet_float", flow)
            wallet["balance_micros"] = wallet["balance_micros"] + 0.5
        if "billing_page_wrong_balance" in ON and browser(flow):
            fired("billing_page_wrong_balance", flow)
            wallet["balance_micros"] = wallet["balance_micros"] + 1_230_000
            if "balance_cad" in wallet:
                wallet["balance_cad"] = round(wallet["balance_cad"] + 1.23, 2)
    if (
        "marketplace_drops_gpu" in ON
        and browser(flow)
        and SEEN["target_gpu"]
        and path in ("/marketplace", "/api/v2/gpu/available", "/api/v2/marketplace")
    ):
        dropped = walk_drop(body, SEEN["target_gpu"])
        if dropped != body:
            fired("marketplace_drops_gpu", flow)
            body = dropped
    history = re.fullmatch(r"/api/billing/wallet/[^/]+/history", path)
    if "ledger_empty" in ON and history:
        fired("ledger_empty", flow)
        body = {"transactions": []}
    if "ledger_broken" in ON and history and len(body.get("transactions") or []) >= 3:
        # One charge recorded with the wrong amount: the running balance no
        # longer follows from the amounts (a lost or doubled charge).
        fired("ledger_broken", flow)
        tx = body["transactions"][1]
        tx["amount_micros"] = tx.get("amount_micros", 0) - 1_000_000
        if isinstance(tx.get("amount_cad"), (int, float)):
            tx["amount_cad"] = round(tx["amount_cad"] - 1, 6)
    invoices = re.fullmatch(r"/api/billing/invoices/[^/]+", path)
    if "invoices_garbage" in ON and invoices:
        fired("invoices_garbage", flow)
        body = {"invoices": "not a list"}
    if (
        "invoice_total_wrong" in ON
        and invoices
        and isinstance(body.get("invoices"), list)
        and body["invoices"]
    ):
        fired("invoice_total_wrong", flow)
        first = body["invoices"][0]
        if isinstance(first.get("total_cad"), (int, float)):
            first["total_cad"] = round(first["total_cad"] + 1, 2)

    if json.dumps(body) != before:
        flow.response.set_text(json.dumps(body))
