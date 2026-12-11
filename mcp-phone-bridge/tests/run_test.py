#!/usr/bin/env python3
"""Offline end-to-end tests for the Xcelsior MCP elicitation bridge.

Starts the mock MCP server (bridge/tests/mock_server.py), drives the real
connector client (bin/client.py) at it over loopback with a scripted answer
writer standing in for the hosting agent, and asserts the full relay:

  url mode:  pending file appears -> answer accept -> server receives
             action "accept" -> tool result completes.
  form mode: same, and the server receives the form content.
  none:      --no-elicit regression: no capability is declared and a plain
             tool call still returns its result unchanged.

No network beyond 127.0.0.1 and no real credential are involved: the client
attaches only an inert hsurr: surrogate, which the mock ignores.

Run: python3 bridge/tests/run_test.py
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
CONNECTOR_DIR = TESTS_DIR.parent.parent
# In the connector the client is bin/client.py; in the Xcelsior repository copy
# it sits beside tests/.
CLIENT = CONNECTOR_DIR / "bin" / "client.py"
if not CLIENT.exists():
    CLIENT = TESTS_DIR.parent / "client.py"
MOCK = TESTS_DIR / "mock_server.py"
WRITER = TESTS_DIR / "answer_writer.py"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def clean_env(bridge_dir, port):
    env = dict(os.environ)
    for key in list(env):
        if key.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            del env[key]
    env["no_proxy"] = "127.0.0.1,localhost"
    env["XCELSIOR_MCP_ENDPOINT"] = f"http://127.0.0.1:{port}/mcp"
    env["XCELSIOR_BRIDGE_DIR"] = str(bridge_dir)
    return env


def wait_for_port(port, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def run_case(name, mode, answer, extra_client_args, expect_elicitation, expect_kind="elicitation"):
    port = free_port()
    with tempfile.TemporaryDirectory(prefix=f"bridge-test-{name}-") as tmp:
        tmp = Path(tmp)
        bridge_dir = tmp / "bridge"
        state_file = tmp / "state.json"
        writer_log = tmp / "writer.log"
        args_file = tmp / "args.json"
        args_file.write_text("{}")
        env = clean_env(bridge_dir, port)

        server = subprocess.Popen(
            [
                sys.executable,
                str(MOCK),
                "--port",
                str(port),
                "--mode",
                mode,
                "--state",
                str(state_file),
            ],
            stderr=subprocess.DEVNULL,
        )
        writer = None
        try:
            if not wait_for_port(port):
                raise AssertionError("mock server did not start")
            if expect_elicitation:
                writer = subprocess.Popen(
                    [
                        sys.executable,
                        str(WRITER),
                        "--pending-dir",
                        str(bridge_dir / "pending"),
                        "--answer-json",
                        json.dumps(answer),
                        "--log",
                        str(writer_log),
                    ],
                )
            client = subprocess.run(
                [
                    sys.executable,
                    str(CLIENT),
                    "call-tool",
                    "--name",
                    "get_permissions",
                    "--arguments-file",
                    str(args_file),
                    "--bridge-wait-seconds",
                    "30",
                    *extra_client_args,
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if writer is not None:
                writer.wait(timeout=30)
            state = json.loads(state_file.read_text()) if state_file.exists() else {}

            assert (
                client.returncode == 0
            ), f"client exited {client.returncode}: {client.stderr.strip()}"
            result = json.loads(client.stdout)
            texts = [c.get("text", "") for c in result.get("content", [])]
            assert "mock tool result" in texts, f"unexpected tool result: {result}"

            capabilities = state.get("initialize_capabilities")
            if expect_elicitation:
                assert capabilities == {
                    "elicitation": {"form": {}, "url": {}}
                }, f"client declared capabilities: {capabilities}"
                saw = [json.loads(line) for line in writer_log.read_text().splitlines()]
                assert (
                    saw and saw[0]["saw_pending"]["kind"] == expect_kind
                ), f"answer writer saw: {saw}"
                if expect_kind == "elicitation":
                    elicitation = state.get("elicitation") or {}
                    assert elicitation.get("action") == answer.get(
                        "action"
                    ), f"server received elicitation: {elicitation}"
                    if "content" in answer:
                        assert (
                            elicitation.get("content") == answer["content"]
                        ), f"server received content: {elicitation.get('content')}"
                else:  # url_retry: the call must have been retried exactly once.
                    assert (
                        state.get("tool_calls") == 2
                    ), f"server saw tool_calls={state.get('tool_calls')}"
                leftover = list((bridge_dir / "pending").glob("*"))
                assert not leftover, f"pending dir not cleaned up: {leftover}"
            else:
                assert (
                    capabilities == {}
                ), f"--no-elicit still declared capabilities: {capabilities}"
            print(
                f"PASS {name}: tool result completed; "
                f"capabilities={json.dumps(capabilities)}; "
                f"server elicitation={json.dumps(state.get('elicitation'))}"
            )
        finally:
            if writer is not None and writer.poll() is None:
                writer.kill()
            server.kill()


def main():
    run_case(
        "url-elicitation",
        "url",
        {"action": "accept"},
        [],
        expect_elicitation=True,
    )
    run_case(
        "form-elicitation",
        "form",
        {"action": "accept", "content": {"confirm": True}},
        [],
        expect_elicitation=True,
    )
    run_case(
        "url-elicitation-required-retry",
        "urlretry",
        {"action": "accept"},
        [],
        expect_elicitation=True,
        expect_kind="url_retry",
    )
    run_case(
        "no-elicit-regression",
        "none",
        None,
        ["--no-elicit"],
        expect_elicitation=False,
    )
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
