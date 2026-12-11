#!/usr/bin/env python3
"""Offline mock MCP server for the elicitation bridge tests.

Python standard library only. Behaviour depends on --mode:

- url:  on tools/call, reply with an SSE stream whose first event is an
        elicitation/create request (url mode); wait until the client posts
        the elicitation response, then send the tool result on the stream.
- form: same, but the elicitation is form mode with a requestedSchema.
- none: on tools/call, reply with a plain JSON tool result immediately.
- urlretry: on the first tools/call, reply with a JSON-RPC error -32042
        (URL elicitation required); on the retry, return the tool result.

Everything the test needs to assert is written to the --state JSON file:
the capabilities the client declared at initialize, and the action/content
of the elicitation response the client posted back.
"""

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ELICIT_ID = 424242


class State:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.data = {"initialize_capabilities": None, "elicitation": None, "tool_calls": 0}
        self.answered = threading.Event()

    def record(self, key, value):
        with self.lock:
            self.data[key] = value
            self.path.write_text(json.dumps(self.data, indent=2))


def make_handler(state, mode):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # Keep test output clean.
            pass

        def _send_json(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Mcp-Session-Id", "mock-session-1")
            self.end_headers()
            self.wfile.write(body)

        def _send_empty(self, code):
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.send_header("Mcp-Session-Id", "mock-session-1")
            self.end_headers()

        def do_GET(self):
            self._send_empty(405)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                message = json.loads(raw) if raw else {}
            except ValueError:
                self._send_empty(400)
                return
            if not isinstance(message, dict):
                self._send_empty(400)
                return

            method = message.get("method")
            if method == "initialize":
                params = message.get("params") or {}
                state.record("initialize_capabilities", params.get("capabilities"))
                self._send_json(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": message.get("id"),
                        "result": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "mock-xcelsior", "version": "1"},
                        },
                    },
                )
                return
            if method and "id" not in message:
                self._send_empty(202)  # Notification.
                return
            if method == "tools/list":
                self._send_json(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": message.get("id"),
                        "result": {
                            "tools": [
                                {"name": "get_permissions", "inputSchema": {"type": "object"}}
                            ]
                        },
                    },
                )
                return
            if method == "tools/call":
                self._handle_tool_call(message)
                return
            if "result" in message or "error" in message:
                # A JSON-RPC response: this is the elicitation answer.
                result = message.get("result") or {}
                state.record(
                    "elicitation",
                    {
                        "id": message.get("id"),
                        "action": result.get("action"),
                        "content": result.get("content"),
                        "error": message.get("error"),
                    },
                )
                state.answered.set()
                self._send_empty(202)
                return
            self._send_empty(400)

        def _handle_tool_call(self, message):
            call_id = message.get("id")
            if mode == "urlretry":
                with state.lock:
                    state.data["tool_calls"] += 1
                    count = state.data["tool_calls"]
                    state.path.write_text(json.dumps(state.data, indent=2))
                if count == 1:
                    self._send_json(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": call_id,
                            "error": {
                                "code": -32042,
                                "message": "URL elicitation required",
                                "data": {
                                    "elicitations": [
                                        {
                                            "mode": "url",
                                            "message": "Approve this launch in your browser to continue.",
                                            "url": "https://example.test/approve/mock-plan",
                                            "elicitationId": "mock-elicit-1",
                                        }
                                    ]
                                },
                            },
                        },
                    )
                    return
                self._send_json(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": call_id,
                        "result": {
                            "content": [{"type": "text", "text": "mock tool result"}],
                            "isError": False,
                        },
                    },
                )
                return
            result_payload = {
                "jsonrpc": "2.0",
                "id": call_id,
                "result": {
                    "content": [{"type": "text", "text": "mock tool result"}],
                    "isError": False,
                },
            }
            if mode == "none":
                self._send_json(200, result_payload)
                return
            if mode == "url":
                params = {
                    "mode": "url",
                    "message": "Approve this launch in your browser to continue.",
                    "url": "https://example.test/approve/mock-plan",
                    "elicitationId": "mock-elicit-1",
                }
            else:  # form
                params = {
                    "mode": "form",
                    "message": "Confirm the launch to continue.",
                    "requestedSchema": {
                        "type": "object",
                        "properties": {"confirm": {"type": "boolean"}},
                        "required": ["confirm"],
                    },
                }
            request_payload = {
                "jsonrpc": "2.0",
                "id": ELICIT_ID,
                "method": "elicitation/create",
                "params": params,
            }
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Mcp-Session-Id", "mock-session-1")
            self.end_headers()
            self.wfile.write(b"data: " + json.dumps(request_payload).encode() + b"\n\n")
            self.wfile.flush()
            if not state.answered.wait(timeout=60):
                self.close_connection = True
                return
            self.wfile.write(b"data: " + json.dumps(result_payload).encode() + b"\n\n")
            self.wfile.flush()
            self.close_connection = True

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--mode", choices=["url", "form", "none", "urlretry"], required=True)
    parser.add_argument("--state", required=True)
    args = parser.parse_args()
    state = State(args.state)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state, args.mode))
    server.daemon_threads = True
    print(f"mock server listening on 127.0.0.1:{args.port} mode={args.mode}", file=sys.stderr)
    server.serve_forever()


if __name__ == "__main__":
    main()
