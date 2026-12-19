"""A failed copy must not replace the live tree.

sync_code turns errexit off so a failed rsync can fall back to the tarball,
and a mirror host calls the same function with `||`. In both cases bash does
not stop the function, so a failing rsync used to continue into
`rm -rf /opt/xcelsior` and move the half-copied tree into place.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "api" / "scripts" / "deploy.sh"


def _function(name: str) -> str:
    text = DEPLOY.read_text()
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", text, re.M | re.S)
    assert match, f"{name} not found in deploy.sh"
    return match.group(0)


def _assert_live_tree_untouched(recorded: str) -> None:
    """Nothing that replaces, moves or records into the live tree was sent."""
    assert "mv /opt/xcelsior_new" not in recorded
    assert re.search(r"rm -rf /opt/xcelsior(\s|;|$)", recorded) is None
    # sync_code_swap_tree_host and sync_code_record_shipped_host
    assert 'rm -rf "$old"' not in recorded
    assert ".deploy_manifest" not in recorded


def _run(script: str):
    import subprocess

    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)


def test_a_failed_rsync_does_not_replace_the_live_tree(tmp_path: Path) -> None:
    log = tmp_path / "ssh.log"
    project = tmp_path / "proj"
    project.mkdir()
    script = f"""
set +e
RSYNC_EXCLUDES=()
PROJECT_DIR={shlex.quote(str(project))}
SSH_LOG={shlex.quote(str(log))}
log() {{ :; }}
warn() {{ :; }}
success() {{ echo success; }}
_deploy_mark() {{ :; }}
ssh_cmd_host() {{
    shift
    if [[ $# -eq 0 || "$*" == "bash -s" ]]; then
        cat >> "$SSH_LOG"
    else
        printf '%s\\n' "$*" >> "$SSH_LOG"
    fi
}}
sync_code_preserve_remote_files_host() {{ :; }}
sync_code_restore_preserved_files_host() {{ echo restored; }}
sync_code_push_env_host() {{ echo pushed-env; }}
rsync_to_host() {{ return 23; }}
{_function("sync_code_record_shipped_host")}
{_function("sync_code_swap_tree_host")}
{_function("report_kept_host_files")}
{_function("sync_code_rsync_host")}
sync_code_rsync_host example.test 1
printf 'rc:%s\\n' "$?"
"""
    result = _run(script)
    assert result.returncode == 0, result.stderr
    assert "rc:23\n" in result.stdout
    assert "restored" not in result.stdout
    assert "pushed-env" not in result.stdout
    assert "success" not in result.stdout
    recorded = log.read_text() if log.exists() else ""
    _assert_live_tree_untouched(recorded)


def test_a_mirror_call_still_stops_when_errexit_is_disabled(tmp_path: Path) -> None:
    """`||` turns errexit off for the whole function. The copy check cannot rely on it."""
    log = tmp_path / "ssh.log"
    script = f"""
set -euo pipefail
RSYNC_EXCLUDES=()
PROJECT_DIR=/tmp/proj
SSH_LOG={shlex.quote(str(log))}
log() {{ :; }}
warn() {{ :; }}
success() {{ echo success; }}
_deploy_mark() {{ :; }}
ssh_cmd_host() {{
    shift
    if [[ $# -eq 0 || "$*" == "bash -s" ]]; then
        cat >> "$SSH_LOG"
    else
        printf '%s\\n' "$*" >> "$SSH_LOG"
    fi
}}
sync_code_preserve_remote_files_host() {{ :; }}
sync_code_restore_preserved_files_host() {{ :; }}
sync_code_push_env_host() {{ :; }}
rsync_to_host() {{ return 23; }}
{_function("sync_code_record_shipped_host")}
{_function("sync_code_swap_tree_host")}
{_function("report_kept_host_files")}
{_function("sync_code_rsync_host")}
sync_code_rsync_host example.test 0 || rc=$?
printf 'rc:%s\\n' "${{rc:-0}}"
"""
    result = _run(script)
    assert result.returncode == 0, result.stderr
    assert "rc:23\n" in result.stdout
    recorded = log.read_text() if log.exists() else ""
    _assert_live_tree_untouched(recorded)


def test_a_good_copy_does_replace_the_live_tree(tmp_path: Path) -> None:
    """The control for the two above: with the copy made, the swap is sent."""
    log = tmp_path / "ssh.log"
    script = f"""
set -euo pipefail
RSYNC_EXCLUDES=()
PROJECT_DIR=/tmp/proj
SSH_LOG={shlex.quote(str(log))}
log() {{ :; }}
warn() {{ :; }}
success() {{ echo "success: $*"; }}
_deploy_mark() {{ :; }}
ssh_cmd_host() {{
    shift
    if [[ $# -eq 0 || "$*" == "bash -s" ]]; then
        cat >> "$SSH_LOG"
    else
        printf '%s\\n' "$*" >> "$SSH_LOG"
    fi
}}
sync_code_preserve_remote_files_host() {{ :; }}
sync_code_restore_preserved_files_host() {{ :; }}
sync_code_push_env_host() {{ :; }}
rsync_to_host() {{ return 0; }}
{_function("sync_code_record_shipped_host")}
{_function("sync_code_swap_tree_host")}
{_function("report_kept_host_files")}
{_function("sync_code_rsync_host")}
sync_code_rsync_host example.test 0
"""
    result = _run(script)
    assert result.returncode == 0, result.stderr
    assert "success: Code synced via rsync -> example.test (kept example.test's .env)" in (
        result.stdout
    )
    recorded = log.read_text()
    assert recorded.index(".deploy_manifest") < recorded.index('rm -rf "$old"')
