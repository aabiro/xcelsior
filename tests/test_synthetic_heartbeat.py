"""Production records when the synthetic monitor last ran, without mistaking a GitHub fault for silence.

GitHub's API is stood in for by a local HTTP server answering the real path.
"""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
import urllib.parse

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "xcelsior_synthetic_heartbeat", ROOT / "api/scripts/synthetic_heartbeat.py"
)
heartbeat = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = heartbeat
spec.loader.exec_module(heartbeat)


@contextmanager
def github(runs: list[dict] | None, status: int = 200):
    asked: list[tuple[str, dict]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            url = urllib.parse.urlparse(self.path)
            asked.append((url.path, urllib.parse.parse_qs(url.query)))
            data = json.dumps(
                {"total_count": len(runs or []), "workflow_runs": runs or []}
            ).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{http.server_port}", asked
    finally:
        http.shutdown()
        http.server_close()


def metrics(path: Path) -> dict[str, float]:
    return heartbeat.read_previous(path)


def test_it_records_the_newest_successful_scheduled_run(tmp_path):
    textfile = tmp_path / "xcelsior_synthetic.prom"
    with github([{"updated_at": "2026-12-06T12:03:41Z", "conclusion": "success"}]) as (api, asked):
        assert heartbeat.main(["--textfile", str(textfile), "--api", api]) == 0
    assert [path for path, _ in asked] == [
        "/repos/aabiro/xcelsior/actions/workflows/synthetic.yml/runs",
        "/repos/aabiro/xcelsior/actions/workflows/synthetic-sweep.yml/runs",
        "/repos/aabiro/xcelsior/actions/workflows/synthetic-canary.yml/runs",
    ], "every lane is watched"
    # A run skipped because the switch is off, or one that crashed, is not the monitor working.
    assert all(q["status"] == ["success"] and q["event"] == ["schedule"] for _, q in asked)
    values = metrics(textfile)
    assert values["xcelsior_synthetic_last_run_timestamp_seconds"] == 1796558621
    assert abs(values["xcelsior_synthetic_heartbeat_check_timestamp_seconds"] - time.time()) < 60
    assert "# TYPE xcelsior_synthetic_last_run_timestamp_seconds gauge" in textfile.read_text()
    assert oct(textfile.stat().st_mode & 0o777) == "0o644"


def test_a_github_fault_keeps_both_previous_values_so_only_the_heartbeat_alert_speaks(tmp_path):
    textfile = tmp_path / "xcelsior_synthetic.prom"
    textfile.write_text(
        "xcelsior_synthetic_last_run_timestamp_seconds 1000\n"
        "xcelsior_synthetic_heartbeat_check_timestamp_seconds 2000\n"
    )
    with github(None, status=403) as (api, _):
        assert heartbeat.main(["--textfile", str(textfile), "--api", api]) == 1
    assert metrics(textfile) == {
        "xcelsior_synthetic_last_run_timestamp_seconds": 1000,
        "xcelsior_synthetic_heartbeat_check_timestamp_seconds": 2000,
    }


def test_a_workflow_that_never_succeeded_writes_only_the_check_time(tmp_path):
    textfile = tmp_path / "xcelsior_synthetic.prom"
    with github([]) as (api, _):
        assert heartbeat.main(["--textfile", str(textfile), "--api", api]) == 0
    values = metrics(textfile)
    assert "xcelsior_synthetic_last_run_timestamp_seconds" not in values
    assert "xcelsior_synthetic_heartbeat_check_timestamp_seconds" in values


def test_the_quieter_lane_decides(tmp_path, monkeypatch):
    textfile = tmp_path / "xcelsior_synthetic.prom"
    finished = {
        "synthetic.yml": 2000.0,
        "synthetic-sweep.yml": 1000.0,
        "synthetic-canary.yml": 5000.0,
    }
    monkeypatch.setattr(
        heartbeat, "last_successful_run", lambda repo, workflow, **_: finished[workflow]
    )
    assert heartbeat.main(["--textfile", str(textfile)]) == 0
    assert metrics(textfile)["xcelsior_synthetic_last_run_timestamp_seconds"] == 1000
    finished["synthetic-sweep.yml"] = None  # type: ignore[assignment]
    assert heartbeat.main(["--textfile", str(textfile)]) == 0
    assert (
        metrics(textfile)["xcelsior_synthetic_last_run_timestamp_seconds"] == 1000
    ), "kept, ageing"


def test_the_rule_reads_the_metrics_the_heartbeat_writes():
    rules = (ROOT / "api/infra/observability/prometheus/native-control-plane-rules.yml").read_text()
    for name in (
        "xcelsior_synthetic_last_run_timestamp_seconds",
        "xcelsior_synthetic_heartbeat_check_timestamp_seconds",
    ):
        assert name in heartbeat.render(1.0, 2.0, {})
        assert f'{name}{{job="prod-hetzner-host"}}' in rules
    assert heartbeat.TEXTFILE.parent == Path("/var/lib/node_exporter/textfile_collector")
    unit = (ROOT / "api/infra/systemd/xcelsior-synthetic-heartbeat.service").read_text()
    assert str(heartbeat.TEXTFILE.parent) in unit
    timer = (ROOT / "api/infra/systemd/xcelsior-synthetic-heartbeat.timer").read_text()
    # The rule allows 15 minutes for a fresh check: the timer must run well inside that.
    assert "OnUnitActiveSec=5min" in timer


def test_a_lane_that_runs_less_often_gets_its_interval_as_grace(tmp_path, monkeypatch):
    textfile = tmp_path / "xcelsior_synthetic.prom"
    finished = {
        "synthetic.yml": 9000.0,
        "synthetic-sweep.yml": 9000.0,
        "synthetic-canary.yml": 8000.0,
    }
    monkeypatch.setattr(
        heartbeat, "last_successful_run", lambda repo, workflow, **_: finished[workflow]
    )
    assert heartbeat.main(["--textfile", str(textfile)]) == 0
    # The canary's run 1000 s before the others is within its 1800 s of grace.
    assert metrics(textfile)["xcelsior_synthetic_last_run_timestamp_seconds"] == 9000
    finished["synthetic-canary.yml"] = 5000.0
    assert heartbeat.main(["--textfile", str(textfile)]) == 0
    assert metrics(textfile)["xcelsior_synthetic_last_run_timestamp_seconds"] == 6800
    for workflow in heartbeat.WORKFLOWS:
        assert (ROOT / ".github/workflows" / workflow).exists(), workflow
