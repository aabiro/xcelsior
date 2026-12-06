"""The daily digest carries the non-urgent alerts in one message, and nothing on a quiet day.

Alertmanager, Prometheus and Telegram are stood in for by one local HTTP
server answering their real API paths, so the script's own requests and
parsing are what is tested.
"""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import threading
import urllib.parse

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "xcelsior_alert_digest", ROOT / "api/scripts/alert_digest.py"
)
digest = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = digest
spec.loader.exec_module(digest)

BACKLOG = {
    "labels": {
        "alertname": "XcelsiorUsageEvidenceMissing",
        "severity": "warning",
        "job": "xcelsior-api",
    },
    "annotations": {"summary": "A started attempt has no usage-meter evidence"},
    "startsAt": "2026-11-14T15:44:00.000Z",
}
PAGED = {
    "labels": {"alertname": "TowerHostDown", "severity": "critical", "instance": "tower:9100"},
    "annotations": {"summary": "Tower is down"},
    "startsAt": "2026-12-06T09:00:00Z",
}
CLEARED = {
    "alertname": "TowerDiskHigh",
    "severity": "warning",
    "instance": "tower:9100",
    "mountpoint": "/",
}


@contextmanager
def stack(active: list[dict], fired: list[dict], accept: bool = True):
    seen: dict[str, list] = {"queries": [], "alert_params": [], "sent": []}

    class Handler(BaseHTTPRequestHandler):
        def _json(self, payload, status=200):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802 - http.server API
            url = urllib.parse.urlparse(self.path)
            params = urllib.parse.parse_qs(url.query)
            if url.path == "/api/v2/alerts":
                seen["alert_params"].append(params)
                self._json(active)
            elif url.path == "/api/v1/query":
                seen["queries"].append(params["query"][0])
                self._json(
                    {
                        "status": "success",
                        "data": {
                            "resultType": "vector",
                            "result": [{"metric": m, "value": [0, "1"]} for m in fired],
                        },
                    }
                )
            else:
                self._json({}, 404)

        def do_POST(self):  # noqa: N802 - http.server API
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/bottest-token/sendMessage"
            if not accept:
                self._json({"ok": False}, 502)
                return
            seen["sent"].append(body)
            self._json({"ok": True})

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{http.server_port}"
    original = digest.TELEGRAM_API
    digest.TELEGRAM_API = base
    try:
        yield base, seen
    finally:
        digest.TELEGRAM_API = original
        http.shutdown()
        http.server_close()


@pytest.fixture(autouse=True)
def telegram_env(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")


def run(base: str, *extra: str) -> int:
    return digest.main(["--alertmanager", base, "--prometheus", base, *extra])


def test_one_message_lists_firing_warnings_cleared_warnings_and_paged_criticals():
    with stack([BACKLOG, PAGED], [CLEARED, BACKLOG["labels"]]) as (base, seen):
        assert run(base) == 0
    (message,) = seen["sent"]
    assert message["chat_id"] == "42"
    text = message["text"]
    assert text.startswith("Xcelsior alert digest: 1 warning(s) firing, 1 cleared in 24 h.")
    assert (
        "- XcelsiorUsageEvidenceMissing, since 2026-11-14 15:44 UTC: "
        "A started attempt has no usage-meter evidence"
    ) in text
    assert "Fired and cleared in the last 24 h:\n- TowerDiskHigh (tower:9100, /)" in text
    assert (
        "Critical, still firing (already paged):\n- TowerHostDown (tower:9100), since 2026-12-06 09:00 UTC"
        in text
    )
    # A firing warning is not also listed as cleared.
    assert text.count("XcelsiorUsageEvidenceMissing") == 1


def test_silenced_and_inhibited_alerts_are_not_asked_for_and_criticals_are_not_counted_as_cleared():
    with stack([], [CLEARED]) as (base, seen):
        assert run(base) == 0
    (params,) = seen["alert_params"]
    assert params["silenced"] == ["false"] and params["inhibited"] == ["false"]
    (query,) = seen["queries"]
    assert 'severity!="critical"' in query and "[24h]" in query


def test_a_quiet_day_sends_nothing(capsys):
    with stack([], []) as (base, seen):
        assert run(base) == 0
    assert seen["sent"] == []
    assert "no message sent" in capsys.readouterr().out


def test_a_refused_message_fails_the_unit_so_systemd_records_it(capsys):
    with stack([BACKLOG], [], accept=False) as (base, seen):
        assert run(base) == 1
    err = capsys.readouterr().err
    assert "HTTP 502" in err and "test-token" not in err


def test_unreadable_alert_state_fails_without_sending(capsys):
    assert run("http://127.0.0.1:9") == 1
    assert "could not read the alert state" in capsys.readouterr().err


def test_dry_run_prints_instead_of_sending(capsys):
    with stack([BACKLOG], []) as (base, seen):
        assert run(base, "--dry-run") == 0
    assert seen["sent"] == []
    assert "Firing now:" in capsys.readouterr().out
