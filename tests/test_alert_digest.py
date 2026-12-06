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
#: Production's inhibit rule for a tower outage (Alertmanager's running config).
AM_CONFIG = """
route: {receiver: xcelsior-digest}
receivers: [{name: xcelsior-digest}]
inhibit_rules:
- source_matchers: ['alertname="TowerHostDown"']
  target_matchers: ['alertname=~"TowerOllamaDown|TowerGPUExporterDown|TowerHealthCheckStale"']
  equal: [host]
- source_match: {alertname: TowerDiskCritical}
  target_match_re: {alertname: TowerDiskHigh|TowerSrvDiskHigh}
  equal: [instance, mountpoint]
"""
NOW = 1_796_558_400  # 2026-12-06 12:00 UTC
MIN = 60


def _firing(labels: dict, *minutes: range) -> dict:
    """An alert that fired over the given minutes before NOW."""
    return {"labels": labels, "times": [NOW - m * MIN for r in minutes for m in r]}


@contextmanager
def stack(
    active: list[dict],
    fired: list[dict],
    accept: bool = True,
    config: str | None = AM_CONFIG,
    untriaged: int | None = None,
):
    seen: dict[str, list] = {"queries": [], "alert_params": [], "sent": [], "ranges": []}
    # A bare label set fired once, an hour ago.
    fired = [f if "times" in f else {"labels": f, "times": [NOW - 3600]} for f in fired]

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
            elif url.path == "/api/v2/status" and config is not None:
                self._json({"config": {"original": config}})
            elif url.path == "/api/v1/query_range":
                seen["ranges"].append({k: v[0] for k, v in params.items()})
                self._json(
                    {
                        "status": "success",
                        "data": {
                            "resultType": "matrix",
                            "result": [
                                {
                                    "metric": {
                                        "__name__": "ALERTS",
                                        "alertstate": "firing",
                                        **f["labels"],
                                    },
                                    "values": [[moment, "1"] for moment in f["times"]],
                                }
                                for f in fired
                            ],
                        },
                    }
                )
            elif url.path == "/api/v1/query":
                seen["queries"].append(params["query"][0])
                result = (
                    [] if untriaged is None else [{"metric": {}, "value": [NOW, str(untriaged)]}]
                )
                self._json(
                    {"status": "success", "data": {"resultType": "vector", "result": result}}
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
    with stack([], [CLEARED, PAGED["labels"]]) as (base, seen):
        assert run(base) == 0
    (params,) = seen["alert_params"]
    assert params["silenced"] == ["false"] and params["inhibited"] == ["false"]
    (window,) = seen["ranges"]
    # Every alert, criticals included: they are what explains a warning.
    assert window["query"] == 'ALERTS{alertstate="firing"}'
    assert int(window["end"]) - int(window["start"]) == 24 * 3600
    (message,) = seen["sent"]
    assert "TowerHostDown" not in message["text"], "a cleared critical was already paged"


def test_a_tower_outage_lists_the_outage_and_not_the_exporters_it_took_down():
    """Production, a tower-outage day: the digest listed every exporter-down
    warning TowerHostDown explains, though Alertmanager had inhibited each."""
    down = {"alertname": "TowerHostDown", "severity": "critical", "host": "tower"}
    gpu = {"alertname": "TowerGPUExporterDown", "severity": "warning", "host": "tower"}
    ollama = {"alertname": "TowerOllamaDown", "severity": "warning", "host": "tower"}
    health = {"alertname": "TowerHealthCheckStale", "severity": "warning", "host": "tower"}
    elsewhere = {"alertname": "TowerOllamaDown", "severity": "warning", "host": "laptop"}
    fired = [
        _firing(down, range(300, 420)),
        # Seen four minutes before the host alert fired, cleared three after it.
        _firing(gpu, range(296, 423)),
        # Down only while the host was.
        _firing(ollama, range(300, 420)),
        # Still stale two hours after the host came back: news of its own.
        _firing(health, range(180, 420)),
        # Same alert on another host: TowerHostDown does not explain it.
        _firing(elsewhere, range(350, 360)),
    ]
    with stack([], fired, untriaged=3) as (base, seen):
        assert run(base) == 0
    (message,) = seen["sent"]
    text = message["text"]
    assert "Fired and cleared in the last 24 h:" in text
    assert "TowerGPUExporterDown" not in text
    assert "- TowerOllamaDown (tower)" not in text
    assert "- TowerHealthCheckStale (tower)" in text
    assert "- TowerOllamaDown (laptop)" in text
    assert text.startswith("Xcelsior alert digest: 0 warning(s) firing, 2 cleared in 24 h.")
    assert "Alert ledger: 3 alert(s) nobody has triaged yet" in text


def test_legacy_match_rules_are_applied_too():
    critical = {
        "alertname": "TowerDiskCritical",
        "severity": "critical",
        "instance": "t",
        "mountpoint": "/",
    }
    high = {"alertname": "TowerDiskHigh", "severity": "warning", "instance": "t", "mountpoint": "/"}
    srv = {
        "alertname": "TowerDiskHigh",
        "severity": "warning",
        "instance": "t",
        "mountpoint": "/srv",
    }
    fired = [
        _firing(critical, range(60, 90)),
        _firing(high, range(60, 90)),
        _firing(srv, range(60, 90)),
    ]
    with stack([], fired) as (base, seen):
        assert run(base) == 0
    text = seen["sent"][0]["text"]
    assert "TowerDiskHigh (t, /srv)" in text and "TowerDiskHigh (t, /)" not in text


def test_unreadable_inhibit_rules_still_send_the_digest(capsys):
    with stack([], [CLEARED], config=None) as (base, seen):
        assert run(base) == 0
    assert "TowerDiskHigh" in seen["sent"][0]["text"]
    assert "cleared list unfiltered" in capsys.readouterr().err


def test_an_untriaged_queue_alone_sends_nothing():
    with stack([], [], untriaged=5) as (base, seen):
        assert run(base) == 0
    assert seen["sent"] == []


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
