"""An install that stops names its issue and links the dashboard page with the fix.

2026-12-19. Until then a failed `curl ... | bash` ended with a red line on the
machine and nothing anywhere else. Now every stop in install.sh names an issue
from hosts/host_issues.py, the installer prints the hosting page that explains
it (what happened, why, how to fix it, how to start again), and a command
copied from the dashboard (XCELSIOR_SETUP_TOKEN) shows each step on that page
while it runs. The token travels only in a request header read from a private
file, never on a command line, in the install log or to a child process.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from host_issues import KINDS

ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = ROOT / "api" / "scripts" / "install.sh"
TOKEN = "xcs_ThisIsATestTokenNotARealOne"

STUBS = """
check_platform() { :; }
check_deps() { :; }
check_nvidia() { :; }
check_docker() { :; }
ensure_service_user() { :; }
download_worker_files() {
    mkdir -p "$1/lib"
    : > "$1/worker_agent.py"; : > "$1/lib/worker_privileged.py"; : > "$1/worker-requirements.txt"
}
sudo() { :; }
setup_agent_venv() { :; }
migrate_agent_tls() { :; }
install_privd() { :; }
enroll_host() { echo "enrolled"; }
install_registry_login() { :; }
install_systemd() { echo "worker started"; }
install_beacon() { :; }
verify_host_online() { :; }
"""

# A stand-in for curl: it records its arguments, the header file it was handed
# and the body, and answers as the server does.
FAKE_CURL = """#!/bin/bash
{ printf 'ARGS'; printf ' %q' "$@"; printf '\\n'; } >> "$CALLS"
for a in "$@"; do
    case "$a" in @/*) printf 'HEADER %s\\n' "$(cat "${a#@}")" >> "$CALLS" ;; esac
done
printf 'BODY %s\\n' "$(cat)" >> "$CALLS"
printf '{"ok":true,"session_id":"setup-0123abcd","panel_url":"x"}\\n201'
"""


def _host(tmp_path: Path, script: str, *, token: str | None = None):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    curl = bin_dir / "curl"
    curl.write_text(FAKE_CURL)
    curl.chmod(0o755)
    config = tmp_path / "config"
    config.mkdir(exist_ok=True)
    (config / "worker.env").write_text("XCELSIOR_HOST_ID=rig-01\nXCELSIOR_API_TOKEN=xcel_ai_k\n")
    calls = tmp_path / "calls"
    calls.touch()
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "XCELSIOR_CONFIG_DIR": str(config),
        "XCELSIOR_API_URL": "https://xcelsior.example",
        "CALLS": str(calls),
    }
    if token:
        env["XCELSIOR_SETUP_TOKEN"] = token
    result = subprocess.run(
        ["/bin/bash", "-c", f"source {INSTALL_SH}\n{STUBS}\n{script}"],
        text=True,
        capture_output=True,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    lines = calls.read_text().splitlines()
    bodies = [json.loads(line[5:]) for line in lines if line.startswith("BODY ")]
    return result, lines, bodies, config / "install.log"


def test_every_stop_in_the_installer_names_an_issue_the_catalog_explains():
    shell = INSTALL_SH.read_text()
    codes = set(re.findall(r"\bfail_as (install_[a-z_]+)", shell))
    codes |= set(re.findall(r"\b_stage (install_[a-z_]+)", shell))
    codes |= set(re.findall(r"\b_report_issue (install_[a-z_]+)", shell))
    assert len(codes) >= 10, codes
    assert codes <= set(KINDS), codes - set(KINDS)
    # No stop is left without its own issue: a bare `fail "..."` takes the
    # step's, which is right only for a step that has nothing more exact.
    bare = re.findall(r"""(?m)^[^#\n]*[^_\w]fail ["']""", shell)
    assert bare == [], bare


def test_a_stopped_install_prints_the_page_that_explains_its_issue(tmp_path):
    result, calls, _bodies, _log = _host(
        tmp_path,
        "check_docker() { fail_as install_docker 'Docker is installed but it is not running'; }\n"
        "main --agent-only",
    )
    assert result.returncode == 1
    assert "Docker is installed but it is not running" in result.stdout
    assert (
        "https://xcelsior.example/dashboard/hosting?issue=install_docker&host=rig-01"
        in result.stdout
    )
    assert "run the same install command again" in result.stdout
    # Without a setup token nothing is sent anywhere.
    assert calls == []


def test_a_step_that_fails_in_the_background_still_names_its_issue(tmp_path):
    result, _calls, _bodies, _log = _host(
        tmp_path,
        "download_worker_files() { fail_as install_signature 'worker_agent.py hash mismatch'; }\n"
        "main --agent-only",
    )
    assert result.returncode == 1
    assert "dashboard/hosting?issue=install_signature" in result.stdout


def test_a_finished_install_links_its_machine_and_reports_nothing_wrong(tmp_path):
    result, calls, _bodies, _log = _host(tmp_path, "main --agent-only")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "https://xcelsior.example/dashboard/hosting?host=rig-01" in result.stdout
    assert "issue=" not in result.stdout
    assert calls == []


def test_a_worker_that_never_checks_in_links_its_issue_without_failing_the_install(tmp_path):
    result, _calls, _bodies, _log = _host(
        tmp_path, "verify_host_online() { return 1; }\nmain --agent-only"
    )
    assert result.returncode == 0
    assert "dashboard/hosting?issue=install_no_heartbeat&host=rig-01" in result.stdout


def test_with_a_setup_token_each_step_shows_on_the_dashboard_as_it_runs(tmp_path):
    result, calls, bodies, _log = _host(tmp_path, "main --agent-only", token=TOKEN)
    assert result.returncode == 0, result.stdout + result.stderr
    assert all(b["host_id"] == "rig-01" for b in bodies)
    steps = [
        (e["data"]["n"], e["data"]["status"])
        for b in bodies
        for e in b["events"]
        if e["kind"] == "install.step"
    ]
    assert steps[0] == (1, "running") and (5, "ok") in steps
    assert [n for n, status in steps if status == "running"] == [1, 2, 3, 4, 5]
    assert bodies[-1]["state"] == "finished"
    assert bodies[-1]["events"][-1]["kind"] == "install.finished"
    assert all(
        "https://xcelsior.example/api/hosts/setup/events" in line
        for line in calls
        if line.startswith("ARGS")
    )


def test_a_failure_with_a_setup_token_sends_its_issue_and_a_redacted_log_tail(tmp_path):
    script = (
        "check_docker() {\n"
        "  _log 'curl -H \"Authorization: Bearer sk_live_abc123\" https://x/y?sig=s3cr3t&a=1'\n"
        "  fail_as install_docker 'Docker is installed but it is not running'\n"
        "}\n"
        "main --agent-only"
    )
    result, _calls, bodies, _log = _host(tmp_path, script, token=TOKEN)
    assert result.returncode == 1
    last = bodies[-1]
    assert last["state"] == "failed"
    failed = last["events"][-1]
    assert failed["kind"] == "install.failed" and failed["issue_code"] == "install_docker"
    assert failed["message"] == "Docker is installed but it is not running"
    tail = "\n".join(failed["data"]["log_tail"])
    assert "sk_live_abc123" not in tail and "s3cr3t" not in tail
    assert "[redacted]" in tail
    # The page the installer prints is this install's own.
    assert "issue=install_docker&session=setup-0123abcd&host=rig-01" in result.stdout


def test_the_setup_token_stays_in_a_header_file_and_out_of_the_log_and_child_processes(
    tmp_path,
):
    script = (
        'child="$(bash -c \'printf %s "${XCELSIOR_SETUP_TOKEN:-unset}"\')"\n'
        '_log "child sees: $child"\n'
        "main --agent-only"
    )
    result, calls, _bodies, install_log = _host(tmp_path, script, token=TOKEN)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "child sees: unset" in install_log.read_text()
    assert TOKEN not in install_log.read_text()
    assert TOKEN not in result.stdout + result.stderr
    args = [line for line in calls if line.startswith("ARGS")]
    headers = [line for line in calls if line.startswith("HEADER")]
    assert args and all(TOKEN not in line for line in args)
    assert headers and all(line == f"HEADER X-Setup-Token: {TOKEN}" for line in headers)


def test_a_refused_token_stops_the_posts_and_the_install_carries_on(tmp_path):
    script = (
        'curl() { cat > /dev/null; printf \'{"detail":"expired"}\\n401\'; }\n' "main --agent-only"
    )
    result, _calls, _bodies, _log = _host(tmp_path, script, token=TOKEN)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("link in this command has expired") == 1
    assert "Local setup complete" in result.stdout
