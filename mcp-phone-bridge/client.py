#!/usr/bin/env python3
"""Copy and configure this CLI for one registered, header-authenticated MCP.

Elicitation bridge: when built with elicitation enabled (the default), this
client declares the MCP `elicitation` capability (form + url) at initialize.
If the server sends an `elicitation/create` request during a call, the client
relays it to files under `bridge/pending/` and waits for an answer file
written by the hosting agent, then posts the answer back on the same session.
See bridge/README.md for the relay protocol. Two environment variables exist
for offline testing only: XCELSIOR_MCP_ENDPOINT overrides the endpoint (plain
http is accepted for loopback hosts only) and XCELSIOR_BRIDGE_DIR overrides
the bridge directory. Neither changes production defaults.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import DynamicCredentialError, add_surrogate_to_request

PROVIDER = "custom.xcelsior"
ENDPOINT = os.environ.get("XCELSIOR_MCP_ENDPOINT", "https://mcp.xcelsior.ca/mcp")
CONNECTOR_DIR = Path(__file__).resolve().parent.parent
BRIDGE_DIR = Path(os.environ.get("XCELSIOR_BRIDGE_DIR", CONNECTOR_DIR / "bridge"))
PENDING_DIR = BRIDGE_DIR / "pending"
URL_ELICITATION_REQUIRED = -32042
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
ALLOWED_TOOLS: set[str] = {
    "create_instance",
    "estimate_job_cost",
    "evaluate_placement_preference",
    "explain_instance_placement",
    "get_active_lease",
    "get_artifact_expiry",
    "get_auto_topup",
    "get_event_history",
    "get_host_evidence",
    "get_image_sweep",
    "get_instance",
    "get_instance_budget",
    "get_instance_logs",
    "get_instance_receipt",
    "get_instance_timeline",
    "get_mcp_action_status",
    "get_my_reputation",
    "get_paypal_status",
    "get_permissions",
    "get_pipeline_status",
    "get_pricing_reference",
    "get_promotion_status",
    "get_provider_account",
    "get_provider_earnings",
    "get_reputation_breakdown",
    "get_reputation_history",
    "get_reputation_journey",
    "get_reputation_leaderboard",
    "get_serverless_endpoint",
    "get_serverless_endpoint_health",
    "get_serverless_job_status",
    "get_spend_envelope",
    "get_spot_prices",
    "get_trust_tiers",
    "get_volume",
    "get_wallet_balance",
    "get_wallet_history",
    "get_wise_status",
    "list_available_gpus",
    "list_funding_options",
    "list_instances",
    "list_invoices",
    "list_payment_methods",
    "list_pending_verifications",
    "list_providers",
    "list_serverless_endpoint_jobs",
    "list_serverless_endpoints",
    "list_ssh_keys",
    "list_tiers",
    "list_user_images",
    "list_volume_snapshots",
    "list_volumes",
    "search_marketplace",
    "should_i_run_pel_job",
    "should_i_run_this",
    "simulate_instance_placement",
    "watch_instance",
}
PROTOCOLS = {"2025-11-25", "2025-06-18", "2025-03-26"}


class McpError(RuntimeError):
    """A transport or protocol failure with no automatic replay."""


class UrlElicitationRequired(McpError):
    """The server refused a call until a URL-mode elicitation is completed."""

    def __init__(self, error):
        super().__init__("MCP server requires URL elicitation before this call")
        self.error = error if isinstance(error, dict) else {}


def _is_url_elicitation_error(error):
    if not isinstance(error, dict):
        return False
    if error.get("code") == URL_ELICITATION_REQUIRED:
        return True
    data = error.get("data")
    if isinstance(data, dict):
        elicitations = data.get("elicitations")
        if isinstance(elicitations, list):
            return any(
                isinstance(item, dict)
                and item.get("mode") == "url"
                and isinstance(item.get("url"), str)
                for item in elicitations
            )
    return False


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise McpError("MCP endpoint redirected; verify the endpoint before continuing")


class Client:
    def __init__(self, *, elicit=True, bridge_wait_seconds=600):
        endpoint = urllib.parse.urlsplit(ENDPOINT)
        loopback = endpoint.hostname in LOOPBACK_HOSTS
        if (
            not PROVIDER.startswith("custom.")
            or not endpoint.hostname
            or endpoint.username
            or endpoint.password
            or endpoint.query
            or endpoint.fragment
            or (endpoint.scheme != "https" and not (loopback and endpoint.scheme == "http"))
            or (endpoint.port not in (None, 443) and not loopback)
        ):
            raise McpError("Configure a registered provider and its fixed HTTPS endpoint")
        self.host = endpoint.hostname
        self.opener = urllib.request.build_opener(NoRedirect())
        self.session = None
        self.protocol = "2025-11-25"
        self.sequence = 0
        self.elicit = elicit
        self.bridge_wait_seconds = max(0, bridge_wait_seconds)
        self._pending_counter = 0
        self._answered_elicitation = False

    # -- transport ---------------------------------------------------------

    def _build_request(self, body, *, method="POST"):
        encoded = json.dumps(body).encode() if body is not None else None
        headers = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": self.protocol,
        }
        if encoded is not None:
            headers["Content-Type"] = "application/json"
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        request = urllib.request.Request(ENDPOINT, data=encoded, headers=headers, method=method)
        add_surrogate_to_request(request, PROVIDER, allowed_hosts=[self.host])
        return request

    def _capture_session(self, response):
        if session := response.headers.get("Mcp-Session-Id"):
            if not all(33 <= ord(c) <= 126 for c in session):
                raise McpError("MCP server returned an invalid session header")
            self.session = session

    def send(self, method, params, *, notification=False, timeout=45):
        self.sequence += 1
        request_id = None if notification else self.sequence
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            body["id"] = request_id
        self._answered_elicitation = False
        request = self._build_request(body)
        try:
            with self.opener.open(request, timeout=timeout) as response:
                self._capture_session(response)
                if notification and response.status == 202:
                    return None
                if notification:
                    raise McpError("MCP server did not accept the initialization notification")
                return self.read_result(response, request_id)
        except urllib.error.HTTPError as error:
            raise McpError(
                f"MCP returned HTTP {error.code}; the operation was not replayed"
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise McpError(
                "MCP request did not complete; check any write before retrying"
            ) from None

    def _post_response(self, body):
        """Post a JSON-RPC response (e.g. an elicitation answer) on this session."""
        request = self._build_request(body)
        try:
            with self.opener.open(request, timeout=45) as response:
                self._capture_session(response)
                response.read()
        except urllib.error.HTTPError as error:
            raise McpError(
                f"MCP returned HTTP {error.code}; the operation was not replayed"
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise McpError(
                "MCP request did not complete; check any write before retrying"
            ) from None

    # -- response stream handling ------------------------------------------

    @staticmethod
    def decode(payload, request_id):
        return Client.decode_message(json.loads(payload), request_id)

    @staticmethod
    def decode_message(message, request_id):
        if type(message.get("id")) is not int or message["id"] != request_id:
            return None
        if "error" in message:
            error = message["error"]
            if _is_url_elicitation_error(error):
                raise UrlElicitationRequired(error)
            raise McpError("MCP returned a JSON-RPC error; the operation was not replayed")
        if not isinstance(message.get("result"), dict):
            raise McpError("MCP returned no result object")
        return message["result"]

    @staticmethod
    def _iter_messages(response):
        content_type = response.headers.get_content_type()
        if content_type == "application/json":
            payload = response.read()
            if payload.strip():
                yield json.loads(payload)
            return
        if content_type != "text/event-stream":
            raise McpError("MCP returned an unsupported content type")
        data = []
        while True:
            line = response.readline()
            if not line:
                return
            line = line.rstrip(b"\r\n")
            if line.startswith(b"data:"):
                data.append(line[5:].lstrip(b" "))
            elif not line and data:
                raw = b"\n".join(data)
                data.clear()
                try:
                    yield json.loads(raw)
                except ValueError:
                    continue

    def _drain(self, response, request_id):
        """Read messages until the matching result; relay server requests."""
        for message in self._iter_messages(response):
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                raise McpError("MCP returned an invalid JSON-RPC message")
            method = message.get("method")
            if method is not None and "id" in message:
                if method == "elicitation/create":
                    self._answer_elicitation(message)
                else:
                    self._post_response(
                        {
                            "jsonrpc": "2.0",
                            "id": message["id"],
                            "error": {
                                "code": -32601,
                                "message": "Method not supported by this client",
                            },
                        }
                    )
                continue
            if method is not None:
                continue  # Server notification; nothing to do.
            result = self.decode_message(message, request_id)
            if result is not None:
                return result
        return None

    def read_result(self, response, request_id):
        result = self._drain(response, request_id)
        if result is None and self._answered_elicitation:
            # The elicitation was answered on a bodyless/plain-JSON response;
            # the result may arrive on the standalone server event stream.
            result = self._drain_event_stream(request_id)
        if result is None:
            raise McpError("MCP event stream ended before the matching result")
        return result

    def _drain_event_stream(self, request_id):
        request = self._build_request(None, method="GET")
        try:
            with self.opener.open(request, timeout=max(45, self.bridge_wait_seconds)) as response:
                self._capture_session(response)
                return self._drain(response, request_id)
        except urllib.error.HTTPError as error:
            raise McpError(
                f"MCP returned HTTP {error.code}; the operation was not replayed"
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise McpError(
                "MCP request did not complete; check any write before retrying"
            ) from None

    # -- elicitation bridge --------------------------------------------------

    def _write_pending(self, kind, record):
        PENDING_DIR.mkdir(parents=True, exist_ok=True)
        self._pending_counter += 1
        record_id = f"{kind}-{int(time.time() * 1000)}-{self._pending_counter}"
        record = {"kind": kind, "id": record_id, "created_at": time.time(), **record}
        record["answer_file"] = f"{record_id}.answer.json"
        target = PENDING_DIR / f"{record_id}.json"
        temporary = PENDING_DIR / f".{record_id}.tmp"
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(target)
        print(f"elicitation bridge: waiting for answer in {target}", file=sys.stderr)
        return record_id

    def _wait_for_answer(self, record_id):
        answer_path = PENDING_DIR / f"{record_id}.answer.json"
        deadline = time.monotonic() + self.bridge_wait_seconds
        while True:
            if answer_path.exists():
                try:
                    answer = json.loads(answer_path.read_text())
                    if isinstance(answer, dict):
                        return answer
                except (ValueError, OSError):
                    pass  # Partially written; keep polling briefly.
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.25)

    def _cleanup_pending(self, record_id):
        for name in (f"{record_id}.json", f"{record_id}.answer.json"):
            try:
                (PENDING_DIR / name).unlink()
            except OSError:
                pass

    def _answer_elicitation(self, message):
        if not self.elicit:
            self._post_response(
                {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "error": {
                        "code": -32601,
                        "message": "Elicitation not supported by this client",
                    },
                }
            )
            return
        params = message.get("params")
        if not isinstance(params, dict):
            params = {}
        record_id = self._write_pending(
            "elicitation",
            {
                "method": "elicitation/create",
                "rpc_id": message.get("id"),
                "mode": params.get("mode", "form"),
                "message": params.get("message"),
                "url": params.get("url"),
                "elicitation_id": params.get("elicitationId"),
                "requested_schema": params.get("requestedSchema"),
                "params": params,
            },
        )
        answer = self._wait_for_answer(record_id)
        result: dict[str, object]
        if answer is None:
            result = {"action": "cancel"}
        else:
            action = answer.get("action")
            if action not in ("accept", "decline", "cancel"):
                action = "cancel"
            result = {"action": action}
            content = answer.get("content")
            if action == "accept" and isinstance(content, dict):
                result["content"] = content
        self._post_response({"jsonrpc": "2.0", "id": message["id"], "result": result})
        self._cleanup_pending(record_id)
        self._answered_elicitation = True

    def _relay_url_retry(self, need):
        data = need.error.get("data")
        elicitations = []
        if isinstance(data, dict) and isinstance(data.get("elicitations"), list):
            elicitations = [item for item in data["elicitations"] if isinstance(item, dict)]
        urls = [item["url"] for item in elicitations if isinstance(item.get("url"), str)]
        if not urls:
            return False
        record_id = self._write_pending(
            "url_retry",
            {
                "method": "elicitation/create",
                "mode": "url",
                "message": next(
                    (item.get("message") for item in elicitations if item.get("message")),
                    "Complete the interaction at the URL, then confirm.",
                ),
                "url": urls[0],
                "urls": urls,
                "elicitation_id": next(
                    (
                        item.get("elicitationId")
                        for item in elicitations
                        if item.get("elicitationId")
                    ),
                    None,
                ),
                "elicitations": elicitations,
            },
        )
        answer = self._wait_for_answer(record_id)
        confirmed = bool(answer) and answer.get("action") == "accept"
        self._cleanup_pending(record_id)
        return confirmed

    # -- tool calls ----------------------------------------------------------

    def call_tool(self, name, arguments):
        timeout = max(45, self.bridge_wait_seconds + 120) if self.elicit else 45
        try:
            return self.send("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        except UrlElicitationRequired as need:
            if not self._relay_url_retry(need):
                raise McpError(
                    "URL elicitation was not completed; the operation was not replayed"
                ) from None
            return self.send("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)

    def initialize(self):
        capabilities = {"elicitation": {"form": {}, "url": {}}} if self.elicit else {}
        result = self.send(
            "initialize",
            {
                "protocolVersion": self.protocol,
                "capabilities": capabilities,
                "clientInfo": {"name": "muse-custom-connector", "version": "1"},
            },
        )
        if not isinstance(result, dict):
            raise McpError("MCP server did not answer initialize")
        protocol = result.get("protocolVersion")
        capabilities = result.get("capabilities")
        if (
            not isinstance(protocol, str)
            or protocol not in PROTOCOLS
            or not isinstance(capabilities, dict)
            or not isinstance(capabilities.get("tools"), dict)
        ):
            raise McpError("MCP server did not negotiate a supported tool protocol")
        self.protocol = protocol
        self.send("notifications/initialized", {}, notification=True)


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--no-elicit",
        action="store_true",
        help="Do not declare the elicitation capability or relay elicitations",
    )
    common.add_argument(
        "--bridge-wait-seconds",
        type=int,
        default=600,
        help="How long to wait for an elicitation answer file (default 600)",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    listing = subparsers.add_parser("list-tools", parents=[common])
    listing.add_argument("--cursor")
    calling = subparsers.add_parser("call-tool", parents=[common])
    calling.add_argument("--name", required=True)
    calling.add_argument("--arguments-file", type=Path, required=True)
    args = parser.parse_args()
    if args.bridge_wait_seconds < 0:
        parser.error("--bridge-wait-seconds must be >= 0")
    if args.command == "call-tool":
        if args.name not in ALLOWED_TOOLS:
            parser.error("Inspect this operation's schema and add its exact name to ALLOWED_TOOLS")
        arguments = json.loads(args.arguments_file.read_bytes())
        if not isinstance(arguments, dict):
            parser.error("arguments must be a JSON object")
    client = Client(elicit=not args.no_elicit, bridge_wait_seconds=args.bridge_wait_seconds)
    client.initialize()
    if args.command == "list-tools":
        result = client.send("tools/list", {"cursor": args.cursor} if args.cursor else {})
    else:
        result = client.call_tool(args.name, arguments)
    if not isinstance(result, dict):
        raise McpError("MCP server returned no result")
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result.get("isError") else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (McpError, DynamicCredentialError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
