"""Maintenance jobs run XCELSIOR_MAINTENANCE_PYTHON when it is set.

The deploy swap used to delete /opt/xcelsior/.venv, which these jobs execute.
When that variable is set they use it. When neither that file nor the project
venv exists, they fail and record it instead of skipping.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "api" / "scripts" / "with-runtime-secrets.sh"
BACKUP = ROOT / "api" / "scripts" / "backup-db.sh"
RESTORE = ROOT / "api" / "scripts" / "restore-db-drill.sh"
REDIS_UNIT = ROOT / "api" / "infra" / "systemd" / "xcelsior-redis-backup.service"


def _env(tmp: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("XCELSIOR_")}
    env.update(
        {
            "XCELSIOR_NODE_EXPORTER_TEXTFILE_DIR": str(tmp / "metrics"),
            "XCELSIOR_PROJECT_DIR": str(tmp / "project"),
            "PROJECT_DIR": str(tmp / "project"),
            "PATH": env.get("PATH", ""),
        }
    )
    env.pop("XCELSIOR_TG_TOKEN", None)
    env.pop("XCELSIOR_TG_CHAT_ID", None)
    env.update(extra)
    return env


def _python(path: Path, body: str = '#!/bin/sh\nprintf \'%s\\n\' "$0" >"$RECORD"\n') -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def test_the_helper_uses_the_configured_interpreter(tmp_path: Path) -> None:
    chosen = tmp_path / "maint" / "python"
    record = tmp_path / "ran"
    _python(chosen, f"#!/bin/sh\nprintf '%s\\n' \"$@\" >{record}\n")
    env = _env(tmp_path, XCELSIOR_MAINTENANCE_PYTHON=str(chosen))
    printed = subprocess.run(
        [str(HELPER), "--print-maintenance-python"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert printed.returncode == 0, printed.stderr
    assert printed.stdout.strip() == str(chosen)

    ran = subprocess.run(
        [
            str(HELPER),
            "--maintenance-python",
            "-m",
            "api.scripts.object_storage_ops",
            "backup-redis",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout == ""
    assert record.read_text().split() == ["-m", "api.scripts.object_storage_ops", "backup-redis"]


def test_the_helper_uses_the_project_venv_when_nothing_is_configured(tmp_path: Path) -> None:
    project = tmp_path / "project"
    venv_py = project / ".venv" / "bin" / "python"
    _python(venv_py)
    env = _env(tmp_path)
    env["RECORD"] = str(tmp_path / "unused")
    printed = subprocess.run(
        [str(HELPER), "--print-maintenance-python"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert printed.returncode == 0, printed.stderr
    assert printed.stdout.strip() == str(venv_py)


def test_a_missing_interpreter_is_recorded_and_not_skipped(tmp_path: Path) -> None:
    missing = tmp_path / "missing-python"
    env = _env(tmp_path, XCELSIOR_MAINTENANCE_PYTHON=str(missing))
    result = subprocess.run(
        [str(HELPER), "--print-maintenance-python"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "maintenance interpreter is missing" in result.stderr
    metric = (tmp_path / "metrics" / "xcelsior_maintenance_interpreter.prom").read_text()
    assert "xcelsior_maintenance_interpreter_missing 1" in metric

    # A set-but-missing path does not fall through to a venv that is also absent.
    env.pop("XCELSIOR_MAINTENANCE_PYTHON")
    unset = subprocess.run(
        [str(HELPER), "--print-maintenance-python"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert unset.returncode != 0
    assert str(tmp_path / "project" / ".venv" / "bin" / "python") in unset.stderr


def test_backup_and_restore_and_the_redis_unit_ask_the_helper(tmp_path: Path) -> None:
    chosen = tmp_path / "maint" / "python"
    record = tmp_path / "argv"
    _python(chosen, f"#!/bin/sh\nprintf '%s\\n' \"$@\" >{record}\nexit 0\n")
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(
        "XCELSIOR_POSTGRES_DB=fixture\n"
        "XCELSIOR_POSTGRES_USER=fixture\n"
        "XCELSIOR_POSTGRES_HOST=127.0.0.1\n"
        "XCELSIOR_POSTGRES_PORT=5434\n"
        "XCELSIOR_POSTGRES_PASSWORD=not-a-real-secret\n"
    )
    backups = tmp_path / "backups"
    backups.mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "pg_dump").write_text(
        "#!/bin/sh\n"
        "out=\n"
        "while [ $# -gt 0 ]; do\n"
        '  if [ "$1" = -f ]; then out=$2; shift 2; else shift; fi\n'
        "done\n"
        "printf 'dump\\n' >\"$out\"\n"
    )
    (fake_bin / "pg_restore").write_text("#!/bin/sh\nexit 0\n")
    (fake_bin / "sha256sum").write_text('#!/bin/sh\nprintf \'abc  %s\\n\' "$1" >"$1.sha256"\n')
    for name in ("pg_dump", "pg_restore", "sha256sum"):
        (fake_bin / name).chmod(0o755)

    env = _env(
        tmp_path,
        XCELSIOR_MAINTENANCE_PYTHON=str(chosen),
        XCELSIOR_BACKUP_DIR=str(backups),
        XCELSIOR_BACKUP_LOCK_FILE=str(backups / ".backup.lock"),
        XCELSIOR_PG_BINDIR=str(fake_bin),
        XCELSIOR_OBJECT_STORE_BUCKET="fixture-bucket",
        XCELSIOR_POSTGRES_PORT="5434",
    )
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    backed = subprocess.run([str(BACKUP)], env=env, text=True, capture_output=True, check=False)
    assert backed.returncode == 0, backed.stdout + backed.stderr
    assert record.read_text().split()[:3] == ["-m", "api.scripts.object_storage_ops", "put"]

    record.unlink()
    restored = subprocess.run(
        [str(RESTORE)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert record.is_file(), restored.stdout + restored.stderr
    assert record.read_text().split()[:3] == [
        "-m",
        "api.scripts.object_storage_ops",
        "latest-postgres",
    ]

    unit = REDIS_UNIT.read_text()
    assert "--maintenance-python" in unit
    assert "/opt/xcelsior/.venv/bin/python" not in unit
