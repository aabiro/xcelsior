"""The synthetic monitor tells a person only what they must act on.

These tests hold the alert rules in api/scripts/synthetic_alerts.py against
reports shaped exactly like Playwright's JSON reporter output: no single
failure alerts, state changes only, one message per incident, a run that could
not check anything changes nothing, the soak holds alerts back, and a message
Telegram did not take is retried rather than lost. Delivery goes over real
local HTTP.
"""

from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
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


def _test(status: str, error: str = "", problems: list[str] | None = None) -> dict:
    results = []
    if status == "unexpected":
        named = [{"type": "problem", "description": p} for p in problems or []]
        results = [
            {"status": "failed", "error": {"message": error or "boom"}, "annotations": named},
            {
                "status": "failed",
                "error": {"message": error or "boom"},
                "errors": [{"message": error or "boom"}],
                "annotations": named,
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


def report(
    outcomes: dict[str, str],
    *,
    errors: dict[str, str] | None = None,
    problems: dict[str, list[str]] | None = None,
) -> dict:
    """{check: 'expected'|'unexpected'|'flaky'|'skipped'} → a report with one spec per check."""
    errors = errors or {}
    problems = problems or {}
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
                        "tests": [_test(status, errors.get(cid, ""), problems.get(cid))],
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
        lane: str = "vital",
        problems: dict[str, list[str]] | None = None,
        confirm: dict[str, str] | None = None,
        **errors,
    ) -> list[str]:
        path = self.dir / "report.json"
        if outcome is None:
            path.unlink(missing_ok=True)
        else:
            body = report(outcome, errors=errors, problems=problems)
            path.write_text(json.dumps(body), encoding="utf-8")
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
            "--lane",
            lane,
        ]
        if void:
            argv += ["--void", void]
        if live:
            argv.append("--live")
        if confirm is not None:
            rerun = self.dir / "confirm.json"
            body = report(confirm, errors=errors, problems=problems)
            rerun.write_text(json.dumps(body), encoding="utf-8")
            argv += ["--confirm-report", str(rerun)]
        assert alerts.main(argv) == 0
        return self.sent[before:]

    def targets(
        self,
        outcome: dict[str, str],
        *,
        lane: str = "vital",
        problems: dict[str, list[str]] | None = None,
    ) -> str:
        """What the workflow would run again a minute later, as confirm-targets prints it."""
        path = self.dir / "report.json"
        path.write_text(json.dumps(report(outcome, problems=problems)), encoding="utf-8")
        argv = ["confirm-targets", "--report", str(path), "--config", str(self.config)]
        argv += ["--state", str(self.state), "--lane", lane]
        out = io.StringIO()
        with redirect_stdout(out):
            assert alerts.main(argv) == 0
        return out.getvalue().strip()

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
    assert message.startswith("Xcelsior RECOVERED: Wallet, ledger, invoices and quotes")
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
    assert "What: Plan, place, read back" not in message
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
    assert "Also failing, same cause: Wallet, ledger, invoices and quotes" in first
    monitor.run(outcomes(billing="unexpected"), at(20))
    (second,) = monitor.run(outcomes(billing="unexpected"), at(30))
    assert "Xcelsior DOWN: Wallet, ledger, invoices and quotes" in second
    assert "Xcelsior RECOVERED: Sign-in" in second
    # And it recovers in its own message later.
    monitor.run(outcomes(), at(40))
    (third,) = monitor.run(outcomes(), at(50))
    assert third.startswith("Xcelsior RECOVERED: Wallet, ledger, invoices and quotes")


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
        "Xcelsior DOWN [soak]: Plan, place, read back and cancel a launch"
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
    assert digest.startswith(
        "Xcelsior synthetic monitor (vital lane), daily digest (4 runs in 24 h)"
    )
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
    assert "Still down (already alerted): Plan, place, read back and cancel a launch" in digest
    assert "1 would-be alert(s)" in digest
    assert (
        "- 2026-12-07 10:10 UTC: Xcelsior DOWN [soak]: Plan, place, read back and cancel a launch"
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


# ── Lanes, severity, runbooks ────────────────────────────────────────


def _sweep_lane_check(severity: str) -> str:
    return next(
        c for c, e in CONFIG["checks"].items() if e["lane"] == "sweep" and e["severity"] == severity
    )


def test_a_lane_alerts_only_on_its_own_checks(monitor):
    sweep = _sweep_lane_check("critical")
    assert monitor.run(outcomes(**{sweep: "unexpected"}), at(0)) == []
    assert monitor.run(outcomes(**{sweep: "unexpected"}), at(10)) == []
    monitor.state.unlink()  # each lane keeps its own state
    assert monitor.run(outcomes(**{sweep: "unexpected"}), at(15), lane="sweep") == []
    (message,) = monitor.run(outcomes(**{sweep: "unexpected"}), at(30), lane="sweep")
    assert message.startswith(f"Xcelsior DOWN: {CONFIG['checks'][sweep]['title']}")


def test_a_failure_under_the_other_lanes_parent_is_explained_not_sent(monitor):
    child = next(
        c for c, e in CONFIG["checks"].items() if e["lane"] == "sweep" and e["parent"] == "login"
    )
    for minute in (0, 15, 30):
        sent = monitor.run(
            outcomes(login="unexpected", **{child: "unexpected"}), at(minute), lane="sweep"
        )
        assert sent == [], "login belongs to the vital lane, which alerts on it"


def test_a_warning_check_never_pages_but_is_listed_in_the_digest(monitor):
    warning = _sweep_lane_check("warning")
    for minute in (0, 15, 30, 45):
        assert monitor.run(outcomes(**{warning: "unexpected"}), at(minute), lane="sweep") == []
    (digest,) = monitor.run(
        outcomes(**{warning: "unexpected"}), "2027-01-04T13:05:00Z", lane="sweep"
    )
    assert digest.startswith("Xcelsior synthetic monitor (sweep lane), daily digest")
    assert f"Open warnings (not paged" in digest
    assert CONFIG["checks"][warning]["title"] in digest


def test_every_down_message_links_the_checks_runbook(monitor):
    monitor.run(outcomes(billing="unexpected"), at(0))
    (message,) = monitor.run(outcomes(billing="unexpected"), at(10))
    assert f"Runbook: {CONFIG['runbook_url']}#billing" in message


def test_every_check_has_a_lane_a_severity_and_a_runbook_section():
    runbook = (ROOT / "api/synthetic/RUNBOOK.md").read_text(encoding="utf-8")
    # The anchors GitHub gives the headings: lower case, punctuation dropped,
    # spaces to hyphens.
    anchors = {
        re.sub(r"[^a-z0-9 -]", "", heading.strip().lower()).replace(" ", "-")
        for heading in re.findall(r"^## (.+)$", runbook, re.M)
    }
    for cid, entry in CONFIG["checks"].items():
        assert entry.get("lane") in alerts.LANES, cid
        assert entry.get("severity") in ("critical", "warning"), cid
        if entry.get("drill"):
            continue
        assert cid in anchors, f"api/synthetic/RUNBOOK.md has no section for {cid}"
    assert "the-monitor-itself" in anchors
    # A check's parent must run in its lane, or nothing explains its failures.
    config = (ROOT / "api/synthetic/playwright.config.ts").read_text(encoding="utf-8")
    sweep_match = (
        re.search(r'name: "sweep", testMatch: /\\/\(([^)]*)\)', config).group(1).split("|")
    )
    canary_match = (
        re.search(r'name: "canary", testMatch: /\\/\(([^)]*)\)', config).group(1).split("|")
    )
    for cid, entry in CONFIG["checks"].items():
        if entry["lane"] == "sweep" and entry["parent"] == "site":
            assert "site" in sweep_match, "the sweep lane must run the site check it depends on"
        if entry["lane"] == "canary":
            assert "site" in canary_match, "the canary lane must run the site check"
            assert re.search(
                r'name: "canary",[^}]*dependencies: \["login"\]', config
            ), "the canary lane must run sign-in, its checks' parent"


def test_every_check_file_runs_in_its_own_lane_and_nothing_runs_unconfigured():
    # A check file no project matches never runs; a check run by the wrong
    # lane's workflow is never alerted on (a lane alerts on its own checks).
    config = (ROOT / "api/synthetic/playwright.config.ts").read_text(encoding="utf-8")
    projects = {
        name: re.compile(pattern)
        for name, pattern in re.findall(r'name: "([a-z-]+)",\s*testMatch:\s*/(.+?)/,', config, re.S)
    }
    lanes = {
        "vital": ("outside", "login", "console"),
        "sweep": ("sweep", "login", "sweep-console"),
        "canary": ("canary", "login"),
    }
    assert set(projects) == {
        "outside",
        "login",
        "console",
        "sweep",
        "sweep-console",
        "canary",
        "gate-sweep",
        "gate-console",
    }
    # The deploy gate runs the vital lane and the sweep's critical checks:
    # gate-sweep those the sweep project runs, gate-console the signed-in ones.
    gate = {f"/{cid}.spec.ts" for cid, c in CONFIG["checks"].items() if c["lane"] == "sweep"}
    critical = {f for f in gate if CONFIG["checks"][f[1:].split(".")[0]]["severity"] == "critical"}
    for gate_project, lane_project in (("gate-sweep", "sweep"), ("gate-console", "sweep-console")):
        theirs = {f for f in critical if projects[lane_project].search(f)}
        assert {f for f in gate if projects[gate_project].search(f)} == theirs, gate_project
    files = sorted(p.name for p in (ROOT / "api/synthetic/checks").glob("*.ts"))
    for name in files:
        cid = name.split(".", 1)[0]
        matched = {project for project, pattern in projects.items() if pattern.search(f"/{name}")}
        assert matched, f"checks/{name} is matched by no project, so it never runs"
        assert cid in CONFIG["checks"], f"checks/{name} has no entry in alerting.json"
        lane = CONFIG["checks"][cid]["lane"]
        assert matched & set(
            lanes[lane]
        ), f"checks/{name} is in the {lane} lane but no {lane} project runs it"
    for cid in CONFIG["checks"]:
        assert any(
            f.split(".", 1)[0] == cid for f in files
        ), f"alerting.json names {cid}, which has no file"


# ── The alert ledger ─────────────────────────────────────────────────


@contextmanager
def ledger(monkeypatch: pytest.MonkeyPatch, status: int = 200):
    """A local stand-in for POST /api/ops/synthetic/episodes."""
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - http.server API
            assert self.headers["Authorization"] == "Bearer ingest-secret"
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(status)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("XCELSIOR_SYNTHETIC_INGEST_URL", f"http://127.0.0.1:{http.server_port}/x")
    monkeypatch.setenv("XCELSIOR_SYNTHETIC_INGEST_TOKEN", "ingest-secret")
    try:
        yield received
    finally:
        http.shutdown()
        http.server_close()


def test_every_run_records_the_whole_lane_in_the_ledger(monitor, monkeypatch):
    with ledger(monkeypatch) as received:
        monitor.run(outcomes(login="unexpected", console="unexpected"), at(0))
        monitor.run(outcomes(login="unexpected", console="unexpected"), at(10), login="refused 401")
    first, second = received
    assert first["lane"] == "vital" and first["run_url"] == RUN_URL
    names = {c["check"] for c in second["checks"]}
    assert {c for c, e in CONFIG["checks"].items() if e["lane"] == "vital"} <= names
    assert not names & {c for c, e in CONFIG["checks"].items() if e["lane"] == "sweep"}
    assert "monitor-vital" in names
    by = {c["check"]: c for c in second["checks"]}
    assert by["login"]["status"] == "down" and by["login"]["since"] == at(0)
    assert "refused 401" in by["login"]["detail"]
    assert by["console"]["parent_down"] == "login", "a child is recorded as explained by its parent"
    assert by["billing"] == by["billing"] | {"status": "up", "since": None, "detail": ""}
    assert by["login"]["runbook"].endswith("#login")


def test_a_ledger_that_refuses_never_stops_the_alert(monitor, monkeypatch, capsys):
    with ledger(monkeypatch, status=503):
        monitor.run(outcomes(billing="unexpected"), at(0))
        (message,) = monitor.run(outcomes(billing="unexpected"), at(10))
    assert "Wallet" in message
    assert "ledger: refused (HTTP 503)" in capsys.readouterr().err
    assert "alert ledger was not updated" in monitor.summary.read_text(encoding="utf-8")


# ── Public output ────────────────────────────────────────────────────


def test_the_public_summary_and_log_name_checks_but_never_what_failed(monitor, capsys):
    secret = "cust-4242 balance 23.90 body excerpt"
    monitor.run(outcomes(billing="unexpected"), at(0), billing=secret)
    (message,) = monitor.run(outcomes(billing="unexpected"), at(10), billing=secret)
    assert secret in message, "the private alert says what was observed"
    out = capsys.readouterr().out
    summary = monitor.summary.read_text(encoding="utf-8")
    assert secret not in out and secret not in summary
    assert "Xcelsior DOWN: Wallet, ledger, invoices and quotes" in out
    assert (
        "| Wallet, ledger, invoices and quotes (`billing`) | critical | fail | down | 2 |"
        in summary
    )


def test_the_public_summary_during_the_soak_names_held_alerts_only(monitor):
    secret = "excerpt 9191"
    for minute in (0, 10):
        monitor.run(outcomes(jobs="unexpected"), at(minute, DURING_SOAK), jobs=secret)
    summary = monitor.summary.read_text(encoding="utf-8")
    assert "- DOWN: Plan, place, read back and cancel a launch" in summary
    assert secret not in summary


def test_the_deploy_gate_reports_warnings_without_failing_the_deploy(tmp_path, monkeypatch, capsys):
    mon = Monitor(tmp_path, monkeypatch)
    warning = _sweep_lane_check("warning")
    with telegram(mon, monkeypatch):
        assert _gate(tmp_path, outcomes(**{warning: "unexpected"})) == 0
    (message,) = mon.sent
    assert message.startswith("Xcelsior deploy [post-deploy smoke] passed, with warnings:")
    assert CONFIG["checks"][warning]["title"] in message


# ── A known failure never hides a new one ────────────────────────────

PRIVACY = "customer GET /api/privacy/consent/{entity_id} → 200: refused before (403), now answers"
ADMIN = "customer GET /api/admin/overview → 200: a admin route answered a customer"


def _sweep(monitor, minutes: int, *found: str) -> list[str]:
    return monitor.run(
        outcomes(exposure="unexpected"),
        at(minutes),
        lane="sweep",
        problems={"exposure": list(found)},
    )


def test_a_down_check_that_finds_a_new_problem_sends_worse_naming_only_it(monitor):
    _sweep(monitor, 0, PRIVACY)
    (down,) = _sweep(monitor, 15, PRIVACY)
    assert down.startswith("Xcelsior DOWN")
    assert _sweep(monitor, 30, PRIVACY) == []
    # One run with a new hole is a blip; two in a row is news.
    assert _sweep(monitor, 45, PRIVACY, ADMIN) == []
    (worse,) = _sweep(monitor, 60, PRIVACY, ADMIN)
    assert worse.startswith("Xcelsior WORSE: Every route refuses who it must")
    assert f"New: {ADMIN}" in worse
    assert PRIVACY not in worse
    assert f"Runbook: {CONFIG['runbook_url']}#exposure" in worse
    assert _sweep(monitor, 75, PRIVACY, ADMIN) == []


def test_a_new_problem_seen_once_is_forgotten(monitor):
    _sweep(monitor, 0, PRIVACY)
    _sweep(monitor, 15, PRIVACY)
    assert _sweep(monitor, 30, PRIVACY, ADMIN) == []
    assert _sweep(monitor, 45, PRIVACY) == []
    assert _sweep(monitor, 60, PRIVACY, ADMIN) == []  # the count started again


def test_timings_and_ids_do_not_make_a_problem_new(monitor):
    slow = "GET /api/status took {} ms (budget 3000 ms), request {}"
    for minutes, ms in ((0, 3512), (10, 3720), (20, 4100), (30, 3980)):
        sent = monitor.run(
            outcomes(latency="unexpected", site="expected", billing="unexpected"),
            at(minutes),
            problems={"billing": [slow.format(ms, f"{ms:x}aa11bb22cc33")]},
        )
        assert not any(m.startswith("Xcelsior WORSE") for m in sent)


def test_a_known_problem_that_went_away_is_news_when_it_returns(monitor):
    _sweep(monitor, 0, PRIVACY, ADMIN)
    _sweep(monitor, 15, PRIVACY, ADMIN)
    for minutes in (30, 45):  # the admin route is fixed; the check stays down
        assert _sweep(monitor, minutes, PRIVACY) == []
    assert _sweep(monitor, 60, PRIVACY, ADMIN) == []
    (worse,) = _sweep(monitor, 75, PRIVACY, ADMIN)
    assert f"New: {ADMIN}" in worse


def test_a_check_down_before_this_rule_takes_what_it_fails_on_now_as_known(monitor):
    _sweep(monitor, 0, PRIVACY)
    _sweep(monitor, 15, PRIVACY)
    state = monitor.saved()
    for key in ("problems", "new_problems", "gone_problems"):
        state["checks"]["exposure"].pop(key)
    monitor.state.write_text(json.dumps(state), encoding="utf-8")
    for minutes in (30, 45, 60):
        assert _sweep(monitor, minutes, PRIVACY, ADMIN) == []


def test_a_test_with_no_named_problems_counts_as_one_by_its_title(monitor):
    monitor.run(outcomes(billing="unexpected"), at(0))
    monitor.run(outcomes(billing="unexpected"), at(10))
    result = alerts.check_results(report(outcomes(billing="unexpected")))["billing"]
    assert result.problems == ["billing works"]


def test_a_warning_check_getting_worse_is_recorded_not_sent(monitor):
    def pages(minutes: int, *found: str) -> list[str]:
        return monitor.run(
            outcomes(pages="unexpected"), at(minutes), lane="sweep", problems={"pages": list(found)}
        )

    for minutes in (0, 15, 30, 45):
        assert (
            pages(minutes, "/about answered 500", *(["/blog answered 500"] if minutes > 15 else []))
            == []
        )
    assert "/blog answered 500" in monitor.saved()["checks"]["pages"]["problems"]


def test_no_worse_under_a_down_parent(monitor):
    for minutes in (0, 15):
        _sweep(monitor, minutes, PRIVACY)
    for minutes in (30, 45, 60):
        sent = monitor.run(
            outcomes(site="unexpected", exposure="unexpected"),
            at(minutes),
            lane="sweep",
            problems={"exposure": [PRIVACY, ADMIN]},
        )
        assert not any(m.startswith("Xcelsior WORSE") for m in sent)


# ── Confirmation a minute later ──────────────────────────────────────


def test_a_critical_failure_is_run_again_now_instead_of_waiting_a_whole_cadence(monitor):
    assert monitor.targets(outcomes(billing="unexpected")) == "checks/billing.spec.ts"
    # The rerun failed too: the DOWN goes out from this same run.
    (down,) = monitor.run(outcomes(billing="unexpected"), at(0), confirm={"billing": "unexpected"})
    assert down.startswith("Xcelsior DOWN: Wallet, ledger, invoices and quotes")
    assert monitor.saved()["checks"]["billing"]["status"] == "down"


def test_a_failure_the_rerun_does_not_repeat_alerts_nobody(monitor):
    assert monitor.run(outcomes(billing="unexpected"), at(0), confirm={"billing": "expected"}) == []
    assert monitor.saved()["checks"]["billing"]["status"] == "up"
    assert (
        monitor.run(outcomes(billing="unexpected"), at(10), confirm={"billing": "expected"}) == []
    )


def test_a_rerun_that_checked_nothing_changes_nothing(monitor):
    sent = monitor.run(outcomes(billing="unexpected"), at(0), confirm={"billing": "skipped"})
    assert sent == []
    assert monitor.saved()["checks"]["billing"]["fails"] == 1


def test_nothing_is_rerun_that_could_not_send_a_message(monitor):
    assert monitor.targets(outcomes()) == ""
    assert monitor.targets(outcomes(latency="unexpected")) == "", "a warning is never sent"
    assert monitor.targets(outcomes(drill="unexpected")) == "", "the drill proves two runs"
    assert monitor.targets(outcomes(exposure="unexpected")) == "", "the sweep lane reruns its own"
    monitor.run(outcomes(billing="unexpected"), at(0), confirm={"billing": "unexpected"})
    assert monitor.targets(outcomes(billing="unexpected")) == "", "already said"


def test_the_rerun_takes_the_checks_that_failed_under_the_parent_too(monitor):
    targets = monitor.targets(outcomes(site="unexpected", security="unexpected", jobs="unexpected"))
    assert targets.split() == [
        "checks/jobs.spec.ts",
        "checks/security.spec.ts",
        "checks/site.spec.ts",
    ]
    assert monitor.targets(outcomes(login="unexpected")) == "checks/login.setup.ts"


def test_a_new_problem_in_a_down_check_is_confirmed_by_the_rerun(monitor):
    _sweep(monitor, 0, PRIVACY)
    _sweep(monitor, 15, PRIVACY)
    found = {"exposure": [PRIVACY, ADMIN]}
    assert monitor.targets(outcomes(exposure="unexpected"), lane="sweep", problems=found) == (
        "checks/exposure.spec.ts"
    )
    (worse,) = monitor.run(
        outcomes(exposure="unexpected"),
        at(30),
        lane="sweep",
        problems=found,
        confirm={"exposure": "unexpected"},
    )
    assert worse.startswith("Xcelsior WORSE")


def test_the_digest_counts_a_rerun_as_part_of_its_run(monitor):
    day = "2027-01-04T{}:00Z"
    monitor.run(outcomes(mcp="unexpected"), day.format("11:00"), confirm={"mcp": "expected"})
    monitor.run(outcomes(), day.format("12:50"))
    (digest,) = monitor.run(outcomes(), day.format("13:00"))
    assert "(3 runs in 24 h)" in digest
    assert "MCP endpoint and tool calls x1" in digest


def test_the_workflows_rerun_what_confirm_targets_names_after_the_configured_wait():
    assert CONFIG["confirm_after_seconds"] == 60
    for name, lane in (
        ("synthetic.yml", "vital"),
        ("synthetic-sweep.yml", "sweep"),
        ("synthetic-canary.yml", "canary"),
    ):
        flow = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
        assert f"confirm-targets --lane {lane}" in flow
        assert "confirm_after_seconds" in flow
        assert "SYNTHETIC_OUTPUT_DIR: results/confirm" in flow
        assert "--confirm-report api/synthetic/results/confirm/report.json" in flow


# ── Many pages at once is an outage ──────────────────────────────────


def _pages(monitor, minutes: int, broken: int, *, confirm: bool = False) -> list[str]:
    found = [f"/page-{n} answered 500" for n in range(broken)]
    found += [f"/page-{n} rendered no heading" for n in range(broken)]
    return monitor.run(
        outcomes(pages="unexpected" if broken else "expected"),
        at(minutes),
        lane="sweep",
        problems={"pages": found},
        **({"confirm": {"pages": "unexpected"}} if confirm else {}),
    )


def test_one_pages_several_problems_count_as_one_thing_broken():
    assert alerts.breadth(["/about answered 500", "/about rendered no heading"]) == 1
    assert alerts.breadth(["customer GET /api/a → 500: x", "customer GET /api/a#own → 500: x"]) == 1
    assert alerts.breadth(["xcelsior.ca: no HSTS", "docs.xcelsior.ca: no HSTS"]) == 2


def test_a_few_broken_pages_stay_a_warning(monitor):
    threshold = CONFIG["checks"]["pages"]["critical_at"]
    for minutes in (0, 15, 30):
        assert _pages(monitor, minutes, threshold - 1) == []
    assert monitor.saved()["checks"]["pages"]["status"] == "down"


def test_many_broken_pages_at_once_is_an_outage_and_says_so(monitor):
    threshold = CONFIG["checks"]["pages"]["critical_at"]
    assert _pages(monitor, 0, threshold) == []
    (down,) = _pages(monitor, 15, threshold)
    assert down.startswith("Xcelsior DOWN: Every public page renders")
    assert f"{threshold} pages or routes broken at once (critical from {threshold})" in down
    assert _pages(monitor, 30, threshold) == []
    assert _pages(monitor, 45, 0) == []
    (up,) = _pages(monitor, 60, 0)
    assert up.startswith("Xcelsior RECOVERED: Every public page renders")
    assert not monitor.saved()["checks"]["pages"].get("escalated")


def test_a_warning_that_spreads_becomes_an_outage_once(monitor):
    threshold = CONFIG["checks"]["pages"]["critical_at"]
    for minutes in (0, 15, 30):
        assert _pages(monitor, minutes, 1) == []
    assert _pages(monitor, 45, threshold) == []
    (down,) = _pages(monitor, 60, threshold)
    assert down.startswith("Xcelsior DOWN: Every public page renders")
    assert _pages(monitor, 75, threshold) == []
    # Shrinking back below the line does not end the outage; recovery does.
    assert _pages(monitor, 90, 1) == []
    assert monitor.saved()["checks"]["pages"]["escalated"]


def test_a_spreading_warning_is_confirmed_by_the_rerun_too(monitor):
    threshold = CONFIG["checks"]["pages"]["critical_at"]
    found = {"pages": [f"/page-{n} answered 500" for n in range(threshold)]}
    assert monitor.targets(outcomes(pages="unexpected"), lane="sweep", problems=found) == (
        "checks/pages.spec.ts"
    )
    (down,) = _pages(monitor, 0, threshold, confirm=True)
    assert down.startswith("Xcelsior DOWN: Every public page renders")


def test_breadth_thresholds_sit_on_warning_checks_with_pages_or_routes():
    for cid, entry in CONFIG["checks"].items():
        if "critical_at" in entry:
            assert entry["severity"] == "warning", cid
            assert entry["lane"] == "sweep", cid
            assert int(entry["critical_at"]) >= 2, cid


def test_the_ledger_records_an_escalated_warning_as_critical(monitor, monkeypatch):
    threshold = CONFIG["checks"]["pages"]["critical_at"]
    with ledger(monkeypatch) as posted:
        _pages(monitor, 0, threshold)
        _pages(monitor, 15, threshold)
    row = next(c for c in posted[-1]["checks"] if c["check"] == "pages")
    assert row["severity"] == "critical"


def test_a_project_pattern_matches_whole_file_names_only():
    # Unanchored, "pages" matched admin-pages.spec.ts and ran it in the sweep
    # project without its signed-in session, where it passed for nothing.
    config = (ROOT / "api/synthetic/playwright.config.ts").read_text(encoding="utf-8")
    patterns = re.findall(r"testMatch:\s*/(.+?)/,", config, re.S)
    assert patterns
    for pattern in patterns:
        assert pattern.startswith("\\/") and pattern.endswith("$"), pattern
    sweep = re.compile(re.search(r'name: "sweep", testMatch: /(.+?)/,', config).group(1))
    assert not sweep.search("/checks/admin-pages.spec.ts")
