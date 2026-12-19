"""The deploy's tree swap keeps the files the host added, and says what it did with .env.

The code sync builds /opt/xcelsior_new, carries a fixed list across (.env, the
compose overrides, releases/, .venv) and then deleted /opt/xcelsior. Anything
else in the old tree went with it: on 2026-12-19 an operator's copy of the
production .env, made in /opt/xcelsior before a deploy, was gone after it.
The success line also said `env_push=1` for a deploy that kept production's
.env, because it printed the flag the caller passed rather than what happened.

Each deploy now records what it shipped (.deploy_manifest in the new tree).
At the swap a file in the old tree that the new tree does not have is the
host's own unless the last deploy shipped it (a file a later commit deleted),
and the host's own files are moved under /opt/xcelsior-backups/host-only/
rather than deleted. The success line says whether the host's .env was kept
or replaced.
"""

from __future__ import annotations

import getpass
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "api" / "scripts" / "deploy.sh"


def _function(name: str) -> str:
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", DEPLOY.read_text(), re.M | re.S)
    assert match, f"{name} not found in deploy.sh"
    return match.group(0)


def _bash(script: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "USER": getpass.getuser()}
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env
    )


def _remote(function: str, opt: Path) -> subprocess.CompletedProcess:
    """The script a function sends over SSH, run against a sandbox instead of /opt."""
    body = _function(function).split("<< 'EOF'\n", 1)[1].rsplit("\nEOF\n", 1)[0]
    body = body.replace("sudo ", "").replace("/opt/", f"{opt}/")
    result = _bash(body)
    assert result.returncode == 0, result.stderr
    return result


def _write(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)


def _deploy(opt: Path, shipped: dict[str, str]) -> subprocess.CompletedProcess:
    """One sync, from the copy on: the new tree, its manifest, the carry-over, the swap."""
    new = opt / "xcelsior_new"
    for rel, text in shipped.items():
        _write(new / rel, text)
    _remote("sync_code_record_shipped_host", opt)
    # What sync_code_restore_preserved_files_host carries across.
    if (opt / "xcelsior" / ".env").exists():
        _write(new / ".env", (opt / "xcelsior" / ".env").read_text(), 0o600)
    return _remote("sync_code_swap_tree_host", opt)


@pytest.fixture
def opt(tmp_path: Path) -> Path:
    root = tmp_path / "opt"
    (root / "xcelsior-backups").mkdir(parents=True)
    _write(root / "xcelsior" / ".env", "XCELSIOR_STRIPE_MODE=live\n", 0o600)
    return root


def _kept_dirs(opt: Path) -> list[Path]:
    host_only = opt / "xcelsior-backups" / "host-only"
    return sorted(host_only.iterdir()) if host_only.exists() else []


def test_a_file_the_host_added_is_moved_aside_and_a_deleted_one_goes(opt: Path) -> None:
    # The last deploy shipped api.py and core/retired.py.
    _deploy(opt, {"api.py": "v1\n", "core/retired.py": "old\n"})
    assert _kept_dirs(opt) == []
    live = opt / "xcelsior"
    # Then, on the host: an operator's copy of the env, a note, a cache and the
    # hash the deploy writes when it has succeeded.
    _write(live / ".env.bak", "XCELSIOR_STRIPE_MODE=live\n", 0o600)
    _write(live / "ops" / "notes.txt", "rotate the key\n")
    _write(live / "core" / "__pycache__" / "api.cpython-312.pyc", "cache")
    _write(live / ".deploy_hash", "49fe5740\n")

    # The next commit deleted core/retired.py.
    result = _deploy(opt, {"api.py": "v2\n"})

    assert (live / "api.py").read_text() == "v2\n"
    assert (live / ".env").read_text() == "XCELSIOR_STRIPE_MODE=live\n"
    assert not (live / "core" / "retired.py").exists()
    (kept,) = _kept_dirs(opt)
    assert re.fullmatch(r"\d{8}T\d{6}Z", kept.name)
    # Exactly these two, and none of the cache, the hash or the shipped files.
    assert sorted(p.name for p in kept.iterdir()) == [".env.bak", "ops"]
    assert sorted(p.name for p in (kept / "ops").iterdir()) == ["notes.txt"]
    assert (kept / "ops" / "notes.txt").read_text() == "rotate the key\n"
    assert (kept / ".env.bak").read_text() == "XCELSIOR_STRIPE_MODE=live\n"
    assert oct((kept / ".env.bak").stat().st_mode & 0o777) == "0o600"
    assert oct(kept.stat().st_mode & 0o777) == "0o700"
    assert result.stdout.splitlines() == ["KEPT .env.bak", "KEPT ops/notes.txt", f"KEPT_IN {kept}"]


def test_a_tree_from_before_the_manifest_keeps_everything_the_new_tree_lacks(
    opt: Path,
) -> None:
    """Without a record of what was shipped, nothing can be told apart: keep it all."""
    live = opt / "xcelsior"
    _write(live / "api.py", "v1\n")
    _write(live / "core" / "retired.py", "old\n")
    result = _deploy(opt, {"api.py": "v2\n"})
    (kept,) = _kept_dirs(opt)
    assert (kept / "core" / "retired.py").read_text() == "old\n"
    assert "KEPT core/retired.py" in result.stdout.splitlines()


def test_a_deploy_with_nothing_of_the_hosts_keeps_nothing_and_says_nothing(opt: Path) -> None:
    _deploy(opt, {"api.py": "v1\n"})
    result = _deploy(opt, {"api.py": "v2\n"})
    assert _kept_dirs(opt) == []
    assert result.stdout == ""


def test_the_manifest_lists_what_was_shipped_and_nothing_carried_across(opt: Path) -> None:
    _deploy(opt, {"api.py": "v1\n", "core/x.py": "x\n"})
    manifest = (opt / "xcelsior" / ".deploy_manifest").read_text().splitlines()
    assert manifest == ["api.py", "core/x.py"]


def _report(output: str) -> subprocess.CompletedProcess:
    script = (
        "warn() { printf 'WARN %s\\n' \"$*\"; }\n"
        + _function("report_kept_host_files")
        + f"report_kept_host_files example.test <<<{shlex.quote(output)}\n"
    )
    return _bash(script)


def test_the_operator_is_told_which_files_were_moved_and_where() -> None:
    result = _report(
        "KEPT .env.bak\nKEPT ops/notes.txt\nKEPT_IN /opt/xcelsior-backups/host-only/x\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "WARN example.test: 2 file(s) in /opt/xcelsior were the host's own, not a deploy's; "
        "moved to /opt/xcelsior-backups/host-only/x:",
        "WARN   .env.bak",
        "WARN   ops/notes.txt",
    ]
    assert _report("").stdout == ""


# ── The success line says what happened to .env ───────────────────────


def _sync(push_env: str, *, keep_prod_env: bool, swap_rc: int = 0) -> subprocess.CompletedProcess:
    script = f"""
set +e
RSYNC_EXCLUDES=()
PROJECT_DIR=/tmp/proj
TARGET_ENV=prod
ENV_FILE=/tmp/proj/.env
{"SKIP_PROD_ENV_PUSH=1" if keep_prod_env else ""}
log() {{ :; }}
warn() {{ echo "warn: $*"; }}
error() {{ echo "error: $*"; exit 1; }}
success() {{ echo "success: $*"; }}
_deploy_mark() {{ :; }}
ssh_cmd_host() {{ cat >/dev/null; }}
rsync_to_host() {{ return 0; }}
sync_code_preserve_remote_files_host() {{ :; }}
sync_code_restore_preserved_files_host() {{ :; }}
sync_code_record_shipped_host() {{ :; }}
sync_code_swap_tree_host() {{ echo "KEPT .env.bak"; echo "KEPT_IN /kept"; return {swap_rc}; }}
{_function("report_kept_host_files")}
{_function("sync_code_push_env_host")}
{_function("sync_code_rsync_host")}
sync_code_rsync_host example.test {push_env}
echo "rc:$?"
"""
    return _bash(script)


@pytest.mark.parametrize(
    ("push_env", "keep_prod_env", "said"),
    [
        ("1", True, "kept example.test's .env"),
        ("1", False, "replaced example.test's .env with /tmp/proj/.env"),
        ("0", False, "kept example.test's .env"),
    ],
    ids=["production-kept", "pushed", "mirror"],
)
def test_the_success_line_says_whether_the_env_was_kept_or_replaced(
    push_env: str, keep_prod_env: bool, said: str
) -> None:
    result = _sync(push_env, keep_prod_env=keep_prod_env)
    assert f"success: Code synced via rsync -> example.test ({said})" in result.stdout
    assert "env_push" not in result.stdout
    assert "warn:   .env.bak" in result.stdout
    assert "rc:0" in result.stdout


def test_a_failed_swap_stops_before_the_env_and_reports_it() -> None:
    result = _sync("1", keep_prod_env=False, swap_rc=5)
    assert "rc:5" in result.stdout
    assert "success:" not in result.stdout
    # What it kept before failing is still reported.
    assert "warn:   .env.bak" in result.stdout


def test_both_transports_record_carry_and_swap_the_same_way() -> None:
    for transport in ("sync_code_rsync_host", "sync_code_tarball"):
        body = _function(transport)
        order = [
            body.index("sync_code_record_shipped_host"),
            body.index("sync_code_restore_preserved_files_host"),
            body.index("sync_code_swap_tree_host"),
        ]
        assert order == sorted(order), transport
        assert "rm -rf /opt/xcelsior\n" not in body, transport
        assert "ENV_SYNC_ACTION" in body, transport
