"""The synthetic monitor tells a person only what they must act on.

These tests hold the alert rules in api/scripts/synthetic_alerts.py against
reports shaped exactly like Playwright's JSON reporter output: no single
failure alerts, state changes only, one message per incident, a run that could
not check anything changes nothing, the soak holds alerts back, and a message
Telegram did not take is retried rather than lost. Delivery goes over real
local HTTP.
"""

from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import re
import sys
import threading

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "xcelsior_synthetic_alerts", ROOT / "api/scripts/synthetic_alerts.py"
)
alerts = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = alerts  # dataclasses look their module up while the file loads
spec.loader.exec_module(alerts)

CONFIG_PATH = ROOT / "api/synthetic/alerting.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
AFTER_SOAK = "2027-01-04T09:00:00Z"
DURING_SOAK = "2026-12-07T09:00:00Z"
RUN_URL = "https://github.com/aabiro/xcelsior/actions/runs/1"


# ── Report fixtures, in Playwright's JSON reporter shape ─────────────


def _test(status: str, error: str = "") -> dict:
    results = []
    if status == "unexpected":
        results = [
            {"status": "failed", "error": {"message": error or "boom"}},
            {
                "status": "failed",
                "error": {"message": error or "boom"},
                "errors": [{"message": error or "boom"}],
            },
        ]
    elif status == "flaky":
        results = [{"status": "failed", "error": {"message": "first try"}}, {"status": "passed"}]
    elif status == "expected":
        results = [{"status": "passed"}]
    else:
        results = [{"status": "skipped"}]
    return {
        "expectedStatus": "passed" if status != "skipped" else "skipped",
        "status": status,
        "results": results,
    }


def report(outcomes: dict[str, str], *, errors: dict[str, str] | None = None) -> dict:
    """{check: 'expected'|'unexpected'|'flaky'|'skipped'} → a report with one spec per check."""
    errors = errors or {}
    suites = []
    for cid, status in outcomes.items():
        file = f"{cid}.setup.ts" if cid == "login" else f"{cid}.spec.ts"
        suites.append(
            {
                "title": file,
                "file": file,
                "specs": [
                    {
                        "title": f"{cid} works",
                        "file": file,
                        "tests": [_test(status, errors.get(cid, ""))],
                    }
                ],
            }
        )
    return {"config": {}, "suites": suites, "errors": [], "stats": {}}


ALL_PASS = {cid: "expected" for cid in CONFIG["checks"] if cid != "drill"} | {"drill": "skipped"}


def outcomes(**changes: str) -> dict[str, str]:
    return ALL_PASS | changes


class Monitor:
    """Drives evaluate() run after run with a persisted state file, like the workflow does."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: dict | None = None):
        self.dir = tmp_path
        self.state = tmp_path / "state.json"
        self.summary = tmp_path / "summary.md"
        self.config = tmp_path / "alerting.json"
        self.config.write_text(json.dumps(config or CONFIG), encoding="utf-8")
        self.sent: list[str] = []
        self.accept = True
        monkeypatch.setenv("XCELSIOR_TG_MONITOR_TOKEN", "123:test-token")
        monkeypatch.setenv("XCELSIOR_TG_CHAT_ID", "42")
        monkeypatch.delenv("XCELSIOR_TG_MONITOR_CHAT_ID", raising=False)

    def run(
        self,
        outcome: dict[str, str] | None,
        at: str,
        *,
        void: str = "",
        live: bool = False,
        **errors,
    ) -> list[str]:
        path = self.dir / "report.json"
        if outcome is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(json.dumps(report(outcome, errors=errors)), encoding="utf-8")
        before = len(self.sent)
        argv = [
            "evaluate",
            "--report",
            str(path),
            "--config",
            str(self.config),
            "--state-in",
            str(self.state),
            "--state-out",
            str(self.state),
            "--run-url",
            RUN_URL,
            "--summary",
            str(self.summary),
            "--now",
            at,
        ]
        if void:
            argv += ["--void", void]
        if live:
            argv.append("--live")
        assert alerts.main(argv) == 0
        return self.sent[before:]

    def saved(self) -> dict:
        return json.loads(self.state.read_text(encoding="utf-8"))


@contextmanager
def telegram(monitor: Monitor, monkeypatch: pytest.MonkeyPatch):
    """A local stand-in for api.telegram.org that records what it is sent."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - http.server API
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/bot123:test-token/sendMessage"
            if not monitor.accept:
                self.send_response(502)
                self.end_headers()
                return
            monitor.sent.append(body["text"])
            assert body["chat_id"] == "42"
            payload = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    runner = threading.Thread(target=http.serve_forever, daemon=True)
    runner.start()
    monkeypatch.setattr(alerts, "TELEGRAM_API", f"http://127.0.0.1:{http.server_port}")
    try:
        yield
    finally:
        http.shutdown()
        http.server_close()


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    mon = Monitor(tmp_path, monkeypatch)
    with telegram(mon, monkeypatch):
        yield mon


def at(minutes: int, base: str = AFTER_SOAK) -> str:
    start = alerts.parse_iso(base)
    return alerts.iso(start + alerts.timedelta(minutes=minutes))


# ── Reading the report ───────────────────────────────────────────────


def test_each_spec_file_is_one_check_and_any_failed_test_fails_it():
    data = report(
        {"site": "expected", "login": "unexpected", "inventory": "flaky", "drill": "skipped"}
    )
    # A second test in the same file passes: the file still fails.
    data["suites"][1]["specs"].append({"title": "other", "tests": [_test("expected")]})
    results = alerts.check_results(data)
    assert results["site"].outcome == "pass"
    assert results["login"].outcome == "fail"
    assert results["inventory"].outcome == "pass" and results["inventory"].flaky
    assert results["drill"].outcome == "skip"


def test_tests_inside_describe_blocks_count_toward_their_file():
    data = {
        "suites": [
            {
                "title": "mcp.spec.ts",
                "file": "mcp.spec.ts",
                "specs": [],
                "suites": [
                    {
                        "title": "with a key",
                        "specs": [{"title": "tools/list", "tests": [_test("unexpected", "x")]}],
                    }
                ],
            }
        ]
    }
    assert alerts.check_results(data)["mcp"].outcome == "fail"


def test_the_failure_message_is_the_first_lines_without_terminal_colours():
    colour = "Error: /api/status answered 503\n\n\x1b[2mexpect(\x1b[22mreceived).toContain\nmore\nand more"
    results = alerts.check_results(report({"site": "unexpected"}, errors={"site": colour}))
    (error,) = results["site"].errors
    assert error == "site works: Error: /api/status answered 503 / expect(received).toContain"


def test_a_missing_or_empty_report_is_a_run_that_checked_nothing(tmp_path):
    results, why = alerts.load_report(tmp_path / "absent.json")
    assert results is None and "no report" in why
    path = tmp_path / "skipped.json"
    path.write_text(json.dumps(report({"site": "skipped"})), encoding="utf-8")
    results, why = alerts.load_report(path)
    assert results is None and why.startswith("no check ran")
    path.write_text("{not json", encoding="utf-8")
    assert alerts.load_report(path)[0] is None


# ── Thresholds and state changes ─────────────────────────────────────


def test_one_failed_run_alerts_nobody(monitor):
    assert monitor.run(outcomes(mcp="unexpected"), at(0)) == []
    assert monitor.run(outcomes(), at(10)) == []
    assert monitor.saved()["checks"]["mcp"]["status"] == "up"


def test_two_failed_runs_in_a_row_send_one_down_message_with_what_when_and_logs(monitor):
    assert monitor.run(outcomes(mcp="unexpected"), at(0), mcp="tools/list answered 502") == []
    (message,) = monitor.run(outcomes(mcp="unexpected"), at(10), mcp="tools/list answered 502")
    assert message.startswith("Xcelsior DOWN: MCP endpoint and tool calls")
    assert "Observed: mcp works: tools/list answered 502" in message
    assert "Since: 2027-01-04 09:00 UTC (first failure)" in message
    assert "When: 2027-01-04 09:10 UTC" in message
    assert f"Logs: {RUN_URL}" in message
    # Still failing: no reminder.
    for minute in range(20, 200, 10):
        assert monitor.run(outcomes(mcp="unexpected"), at(minute)) == []


def test_recovery_needs_two_passing_runs_and_says_how_long_it_was_down(monitor):
    monitor.run(outcomes(billing="unexpected"), at(0))
    monitor.run(outcomes(billing="unexpected"), at(10))
    assert monitor.run(outcomes(), at(20)) == []
    # A pass then a failure is not a recovery, and not a second DOWN either.
    assert monitor.run(outcomes(billing="unexpected"), at(30)) == []
    assert monitor.run(outcomes(), at(40)) == []
    (message,) = monitor.run(outcomes(), at(50))
    assert message.startswith("Xcelsior RECOVERED: Wallet, history and quotes")
    assert "was down for 50 min (since 2027-01-04 09:00 UTC)" in message


def test_a_check_that_passes_only_on_retry_is_up_and_waits_for_the_digest(monitor):
    for minute in range(0, 60, 10):
        assert monitor.run(outcomes(console="flaky"), at(minute)) == []
    assert monitor.saved()["checks"]["console"]["status"] == "up"


def test_a_skipped_check_neither_fails_nor_recovers(monitor):
    monitor.run(outcomes(serverless="unexpected"), at(0))
    assert monitor.run(outcomes(serverless="skipped"), at(10)) == []
    (message,) = monitor.run(outcomes(serverless="unexpected"), at(20))
    assert "Serverless" in message


# ── One incident, one message ────────────────────────────────────────


def test_a_site_outage_is_one_message_naming_what_failed_with_it(monitor):
    down = outcomes(
        site="unexpected",
        inventory="unexpected",
        login="unexpected",
        console="skipped",
        jobs="unexpected",
    )
    monitor.run(down, at(0))
    (message,) = monitor.run(down, at(10))
    assert message.count("Xcelsior DOWN") == 1
    assert message.startswith("Xcelsior DOWN: Homepage and status report\n")
    assert "Also failing, same cause: GPU inventory and pricing pages, Sign-in" in message
    # Grandchildren under a down child are not announced on their own either.
    assert "What: Plan, read back" not in message
    (recovered,) = [monitor.run(outcomes(), at(20)), monitor.run(outcomes(), at(30))][1]
    assert recovered.startswith("Xcelsior RECOVERED: Homepage and status report")
    assert "Sign-in" not in recovered


def test_a_child_already_down_under_a_down_parent_stays_quiet(monitor):
    monitor.run(outcomes(login="unexpected", console="skipped"), at(0))
    (first,) = monitor.run(outcomes(login="unexpected", console="skipped"), at(10))
    assert first.startswith("Xcelsior DOWN: Sign-in")
    # Later the API-session checks start failing too: same incident, no message.
    later = outcomes(login="unexpected", console="skipped", billing="unexpected", jobs="unexpected")
    assert monitor.run(later, at(20)) == []
    assert monitor.run(later, at(30)) == []


def test_when_the_parent_recovers_a_child_still_failing_is_announced(monitor):
    both = outcomes(login="unexpected", billing="unexpected")
    monitor.run(both, at(0))
    (first,) = monitor.run(both, at(10))
    assert "Also failing, same cause: Wallet, history and quotes" in first
    monitor.run(outcomes(billing="unexpected"), at(20))
    (second,) = monitor.run(outcomes(billing="unexpected"), at(30))
    assert "Xcelsior DOWN: Wallet, history and quotes" in second
    assert "Xcelsior RECOVERED: Sign-in" in second
    # And it recovers in its own message later.
    monitor.run(outcomes(), at(40))
    (third,) = monitor.run(outcomes(), at(50))
    assert third.startswith("Xcelsior RECOVERED: Wallet, history and quotes")


def test_unrelated_checks_going_down_together_share_one_message(monitor):
    both = outcomes(tls="unexpected", mcp="unexpected")
    monitor.run(both, at(0))
    (message,) = monitor.run(both, at(10))
    assert message.startswith("Xcelsior DOWN: TLS certificates, MCP endpoint and tool calls")


# ── Runs that could not check anything ───────────────────────────────


def test_a_run_without_internet_changes_no_check_and_alerts_nobody(monitor):
    monitor.run(outcomes(mcp="unexpected"), at(0))
    assert monitor.run(None, at(10), void="api.github.com unreachable") == []
    # The failure count was not reset by the void run, nor advanced.
    assert monitor.saved()["checks"]["mcp"]["fails"] == 1
    (message,) = monitor.run(outcomes(mcp="unexpected"), at(20))
    assert "MCP" in message


def test_a_monitor_that_keeps_failing_to_run_says_so_once_and_then_recovers(monitor):
    assert monitor.run(None, at(0)) == []
    assert monitor.run(None, at(10)) == []
    (broken,) = monitor.run(None, at(20))
    assert broken.startswith("Xcelsior DOWN: The synthetic monitor itself")
    assert "no report" in broken
    assert monitor.run(None, at(30)) == []
    (fixed,) = monitor.run(outcomes(), at(40))
    assert fixed.startswith("Xcelsior RECOVERED: The synthetic monitor itself")


# ── Soak, drill, digest ──────────────────────────────────────────────


def test_during_the_soak_alerts_are_recorded_not_sent(monitor):
    monitor.run(outcomes(jobs="unexpected"), at(0, DURING_SOAK))
    assert monitor.run(outcomes(jobs="unexpected"), at(10, DURING_SOAK)) == []
    held = monitor.saved()["soak"]["would_have_sent"]
    assert len(held) == 1 and held[0]["text"].startswith(
        "Xcelsior DOWN [soak]: Plan, read back and cancel a launch"
    )
    assert "Would have alerted (soak)" in monitor.summary.read_text(encoding="utf-8")


def test_the_drill_alerts_even_during_the_soak_and_recovers(monitor):
    drill = outcomes(drill="unexpected")
    monitor.run(
        drill,
        at(0, DURING_SOAK),
        drill="deliberate failure: this is the alert drill, not an outage",
    )
    (down,) = monitor.run(
        drill,
        at(5, DURING_SOAK),
        drill="deliberate failure: this is the alert drill, not an outage",
    )
    assert down.startswith("Xcelsior DOWN [drill]: Alert drill (a deliberate failure)")
    assert "this is the alert drill, not an outage" in down
    # Scheduled runs in between skip the drill and leave its state alone.
    assert monitor.run(outcomes(), at(10, DURING_SOAK)) == []
    monitor.run(outcomes(drill="expected"), at(15, DURING_SOAK))
    (up,) = monitor.run(outcomes(drill="expected"), at(20, DURING_SOAK))
    assert up.startswith("Xcelsior RECOVERED [drill]: Alert drill")


def test_the_first_run_after_the_soak_says_alerts_are_live_once(monitor):
    soak_end = CONFIG["soak_until"]
    monitor.run(outcomes(), at(-20, soak_end))
    monitor.run(outcomes(), at(-10, soak_end))
    (live,) = monitor.run(outcomes(), at(0, soak_end))
    assert "the soak is over and alerts are live" in live
    assert "2 runs since" in live
    assert monitor.run(outcomes(), at(10, soak_end)) == []


def test_a_manual_live_run_during_the_soak_does_not_end_it(monitor):
    monitor.run(outcomes(), at(0, DURING_SOAK))
    monitor.run(outcomes(), at(10, DURING_SOAK), live=True)
    assert monitor.saved()["soak"]["ended"] is False


def test_the_digest_comes_once_a_day_and_only_with_something_in_it(monitor):
    day = "2027-01-04T{}:00Z"
    monitor.run(outcomes(console="flaky"), day.format("10:00"))
    monitor.run(outcomes(mcp="unexpected"), day.format("11:00"))
    monitor.run(outcomes(), day.format("12:50"))
    (digest,) = monitor.run(outcomes(), day.format("13:00"))
    assert digest.startswith("Xcelsior synthetic monitor, daily digest (4 runs in 24 h)")
    assert (
        "Failed then passed again (below the alert threshold): MCP endpoint and tool calls x1"
        in digest
    )
    assert "Passed only on retry: Signed-in dashboard x1" in digest
    assert monitor.run(outcomes(), day.format("13:10")) == []
    # The next day was quiet: no digest at all.
    for hour in range(14, 24):
        monitor.run(outcomes(), day.format(f"{hour}:00"))
    for hour in range(0, 14):
        assert monitor.run(outcomes(), f"2027-01-05T{hour:02d}:00:00Z") == []


def test_the_digest_lists_what_the_soak_held_back(monitor):
    monitor.run(outcomes(jobs="unexpected"), "2026-12-07T10:00:00Z")
    monitor.run(outcomes(jobs="unexpected"), "2026-12-07T10:10:00Z")
    (digest,) = monitor.run(outcomes(jobs="unexpected"), "2026-12-07T13:00:00Z")
    assert "Still down (already alerted): Plan, read back and cancel a launch" in digest
    assert "1 would-be alert(s)" in digest
    assert (
        "- 2026-12-07 10:10 UTC: Xcelsior DOWN [soak]: Plan, read back and cancel a launch"
        in digest
    )


# ── Delivery ─────────────────────────────────────────────────────────


def test_a_message_telegram_refuses_is_kept_and_sent_on_the_next_run(monitor, capsys):
    monitor.run(outcomes(tls="unexpected"), at(0))
    monitor.accept = False
    assert monitor.run(outcomes(tls="unexpected"), at(10)) == []
    assert len(monitor.saved()["outbox"]) == 1
    err = capsys.readouterr().err
    assert "HTTP 502" in err and "test-token" not in err
    monitor.accept = True
    (late,) = monitor.run(outcomes(tls="unexpected"), at(20))
    assert late.startswith("Xcelsior DOWN: TLS certificates")
    assert monitor.saved()["outbox"] == []


def test_without_a_token_nothing_is_lost(tmp_path, monkeypatch):
    mon = Monitor(tmp_path, monkeypatch)
    monkeypatch.delenv("XCELSIOR_TG_MONITOR_TOKEN")
    mon.run(outcomes(tls="unexpected"), at(0))
    mon.run(outcomes(tls="unexpected"), at(10))
    assert len(mon.saved()["outbox"]) == 1


def test_the_monitor_uses_its_own_bot_not_the_schedulers(monkeypatch):
    monkeypatch.setenv("XCELSIOR_TG_TOKEN", "scheduler-bot")
    monkeypatch.delenv("XCELSIOR_TG_MONITOR_TOKEN", raising=False)
    monkeypatch.setenv("XCELSIOR_TG_CHAT_ID", "42")
    assert alerts.telegram_from_env() == ("", "42")
    monkeypatch.setenv("XCELSIOR_TG_MONITOR_CHAT_ID", "7")
    monkeypatch.setenv("XCELSIOR_TG_MONITOR_TOKEN", "monitor-bot")
    assert alerts.telegram_from_env() == ("monitor-bot", "7")


def test_state_from_an_older_format_starts_over_instead_of_crashing(monitor):
    monitor.state.write_text(
        json.dumps({"version": 0, "checks": {"mcp": {"fails": "x"}}}), encoding="utf-8"
    )
    assert monitor.run(outcomes(), at(0)) == []
    assert monitor.saved()["version"] == alerts.STATE_VERSION
    monitor.state.write_text("garbage", encoding="utf-8")
    assert monitor.run(outcomes(), at(10)) == []


# ── Post-deploy gate ─────────────────────────────────────────────────


def _gate(tmp_path, outcome, *extra):
    path = tmp_path / "gate.json"
    if outcome is not None:
        path.write_text(
            json.dumps(report(outcome, errors={"login": "login answered 500"})), encoding="utf-8"
        )
    return alerts.main(["gate", "--report", str(path), "--config", str(CONFIG_PATH), *extra])


def test_the_deploy_gate_fails_and_alerts_on_any_failed_check(tmp_path, monkeypatch, capsys):
    mon = Monitor(tmp_path, monkeypatch)
    with telegram(mon, monkeypatch):
        assert (
            _gate(
                tmp_path,
                outcomes(login="unexpected", console="skipped"),
                "--label",
                "prod deploy abc123",
            )
            == 1
        )
    (message,) = mon.sent
    assert message.startswith("Xcelsior DEPLOY FAILED [prod deploy abc123]: Sign-in")
    assert "login answered 500" in message
    assert "--rollback" in message
    assert "FAIL  login" in capsys.readouterr().out


def test_the_deploy_gate_passes_quietly_and_ignores_the_drill(tmp_path, monkeypatch):
    mon = Monitor(tmp_path, monkeypatch)
    with telegram(mon, monkeypatch):
        assert _gate(tmp_path, outcomes()) == 0
        assert _gate(tmp_path, outcomes(drill="unexpected")) == 0
    assert mon.sent == []


def test_the_deploy_gate_fails_when_the_smoke_could_not_run(tmp_path, monkeypatch):
    mon = Monitor(tmp_path, monkeypatch)
    with telegram(mon, monkeypatch):
        assert _gate(tmp_path, None) == 1
    (message,) = mon.sent
    assert "the smoke test could not run" in message


# ── The catalogue matches the suite ──────────────────────────────────


def test_every_check_in_the_suite_has_alert_settings_and_a_parent_that_exists():
    files = {alerts.check_id(p.name) for p in (ROOT / "api/synthetic/checks").glob("*.ts")}
    assert files == set(
        CONFIG["checks"]
    ), "add the check to api/synthetic/alerting.json (or remove it there)"
    for cid, entry in CONFIG["checks"].items():
        assert entry["title"].strip(), cid
        parent = entry.get("parent")
        assert parent is None or parent in CONFIG["checks"], f"{cid}: unknown parent {parent}"
        seen = {cid}
        while parent:
            assert parent not in seen, f"{cid}: parent cycle"
            seen.add(parent)
            parent = CONFIG["checks"][parent].get("parent")
    assert [c for c, e in CONFIG["checks"].items() if e.get("drill")] == ["drill"]


def test_the_soak_end_and_thresholds_are_what_the_readme_promises():
    assert CONFIG["fail_after_runs"] >= 2, "a single failed run must never alert"
    assert CONFIG["recover_after_runs"] >= 2
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", CONFIG["soak_until"])
    readme = (ROOT / "api/synthetic/README.md").read_text(encoding="utf-8")
    assert CONFIG["soak_until"][:10] in readme
