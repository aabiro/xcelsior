"""A production deploy fails when a customer-facing check fails right after it.

Runs deploy.sh's real `synthetic_gate` and the real synthetic_alerts.py with
only `npx` replaced: it writes the Playwright report a real run would have
written. No browser, production host or network is used (no Telegram token
is configured, so the alert is attempted and reported undeliverable).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "api/scripts/deploy.sh"


def _function(name: str) -> str:
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", DEPLOY.read_text(), re.M | re.S)
    assert match, name
    return match.group(0)


def _report(outcome: str) -> dict:
    status = {"pass": "expected", "fail": "unexpected"}[outcome]
    result = (
        {"status": "passed"}
        if outcome == "pass"
        else {"status": "failed", "error": {"message": "login answered 500"}}
    )
    return {
        "suites": [
            {
                "file": "login.setup.ts",
                "specs": [{"title": "sign in", "tests": [{"status": status, "results": [result]}]}],
            }
        ]
    }


def _gate(tmp_path: Path, outcome: str | None, **env: str) -> subprocess.CompletedProcess[str]:
    project = tmp_path / "project"
    (project / "api/synthetic/node_modules/@playwright/test").mkdir(parents=True)
    (project / ".env.audit").write_text(
        "AUDIT_EMAIL=audit@example.test\nAUDIT_PASSWORD=from-audit-file\n"
    )
    (project / ".env.audit-b").write_text(
        "AUDIT_B_EMAIL=tenant-b@example.test\nAUDIT_B_PASSWORD=from-b-file\n"
    )
    (project / ".env").write_text("XCELSIOR_TG_CHAT_ID=42\n")
    report = json.dumps(_report(outcome)) if outcome else ""
    script = f"""
set -euo pipefail
PROJECT_DIR={project}
SCRIPT_DIR={ROOT / "api/scripts"}
ENV_FILE={project / ".env"}
DOMAIN=xcelsior.ca
log() {{ printf 'log: %s\\n' "$*"; }}
warn() {{ printf 'warn: %s\\n' "$*"; }}
success() {{ printf 'ok: %s\\n' "$*"; }}
error() {{ printf 'error: %s\\n' "$*"; exit 1; }}
npm() {{ printf 'npm should not run\\n'; return 1; }}
npx() {{
    printf 'ran: %s with %s at %s\\n' "$*" "$SYNTHETIC_EMAIL/$SYNTHETIC_PASSWORD" "$SYNTHETIC_BASE_URL"
    printf 'tenant b: %s\\n' "$SYNTHETIC_TENANT_B_EMAIL/$SYNTHETIC_TENANT_B_PASSWORD"
    [[ -n '{report}' ]] || return 1
    printf '%s' '{report}' > "$SYNTHETIC_OUTPUT_DIR/report.json"
    [[ '{outcome}' == pass ]]
}}
{_function("get_env_value")}
{_function("synthetic_gate")}
synthetic_gate "prod deploy abc12345"
printf 'deploy continued\\n'
"""
    environment = {
        k: v for k, v in os.environ.items() if not k.startswith(("SYNTHETIC_", "XCELSIOR_"))
    }
    environment.update(env)
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, env=environment, timeout=60
    )


def test_a_passing_suite_lets_the_deploy_finish(tmp_path):
    run = _gate(tmp_path, "pass")
    assert run.returncode == 0, run.stdout + run.stderr
    assert (
        "ran: playwright test --project=outside --project=console --project=gate-sweep"
        " --project=gate-console with audit@example.test/from-audit-file at https://xcelsior.ca"
        in run.stdout
    )
    assert "ok: Post-deploy synthetic gate passed" in run.stdout
    assert "deploy continued" in run.stdout
    # The tenancy check signs in as the second test customer too.
    assert "tenant b: tenant-b@example.test/from-b-file" in run.stdout


def test_a_failed_check_fails_the_deploy_alerts_and_names_the_rollback(tmp_path):
    run = _gate(tmp_path, "fail")
    assert run.returncode == 1
    assert "deploy continued" not in run.stdout
    assert "Xcelsior DEPLOY FAILED [prod deploy abc12345]: Sign-in" in run.stderr
    assert "login answered 500" in run.stderr
    # The alert was attempted; with no token it says so instead of passing silently.
    assert "XCELSIOR_TG_MONITOR_TOKEN or the chat id is not set" in run.stderr
    assert "--rollback" in run.stdout


def test_a_suite_that_could_not_run_fails_the_deploy_instead_of_passing_it(tmp_path):
    run = _gate(tmp_path, None)
    assert run.returncode == 1
    assert "the smoke test could not run" in run.stderr


def test_the_escape_hatch_skips_loudly(tmp_path):
    run = _gate(tmp_path, "fail", XCELSIOR_DEPLOY_SKIP_SYNTHETIC="1")
    assert run.returncode == 0
    assert "ran:" not in run.stdout
    assert "skipping the post-deploy synthetic gate" in run.stdout


def test_every_production_deploy_path_runs_the_gate():
    text = DEPLOY.read_text()
    main = text[text.index("main() {") :]
    for branch, marker in (
        ('""|--docker)', 'synthetic_gate "prod deploy'),
        ("--quick)", 'synthetic_gate "prod quick deploy'),
        ("--post-merge)", 'synthetic_gate "prod post-merge'),
    ):
        start = main.index(f"        {branch}\n")
        end = main.index(";;", start)
        assert marker in main[start:end], branch
