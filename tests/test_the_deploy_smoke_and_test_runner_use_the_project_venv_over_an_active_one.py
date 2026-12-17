"""The deploy's smoke and the test runner use the project's .venv, whatever venv is active.

Both scripts used to keep any virtualenv the calling shell had active. On
2026-12-12 ``deploy.sh --post-merge`` ran from a shell with another project's
venv active: the release went live, then the smoke ran the OpenAPI generator on
that venv, stopped on ``No module named 'docker'``, and the synthetic gate after
it never ran. These tests run each script from a copy of the repository whose
``.venv`` holds a stand-in ``python``, with a different venv active.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PYTHON = """#!/bin/sh
echo "{name} $*" >> "$LOG"
[ "$1" = "-" ] && cat > /dev/null
exit {code}
"""


def _venv(path: Path, name: str, code: int) -> None:
    bin_dir = path / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text(
        f'VIRTUAL_ENV="{path}"; export VIRTUAL_ENV; PATH="$VIRTUAL_ENV/bin:$PATH"; export PATH\n'
    )
    python = bin_dir / "python"
    python.write_text(PYTHON.format(name=name, code=code))
    python.chmod(0o755)


def _run(tmp_path: Path, script: str, *args: str) -> list[str]:
    repo = tmp_path / "repo"
    (repo / Path(script).parent).mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / script, repo / script)
    # The smoke copies a template of the database this names (it never connects here).
    (repo / ".env.test").write_text("XCELSIOR_POSTGRES_DSN=postgresql://test@localhost/smoke\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_one.py").write_text("")
    _venv(repo / ".venv", "project", 0)
    other = tmp_path / "another-project-venv"
    _venv(other, "other", 1)
    log = tmp_path / "python.log"
    result = subprocess.run(
        ["/bin/bash", str(repo / script), *args],
        cwd=tmp_path,
        env={
            "PATH": f"{other}/bin:/usr/bin:/bin",
            "VIRTUAL_ENV": str(other),
            "HOME": str(tmp_path),
            "LOG": str(log),
            "XCELSIOR_SKIP_TEST_DB_MIGRATE": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return log.read_text().splitlines()


def test_the_post_merge_smoke_runs_on_the_project_venv(tmp_path):
    calls = _run(tmp_path, "api/scripts/post_merge_smoke.sh")
    assert "project api/scripts/generate_public_openapi.py" in calls
    assert any(call.startswith("project -m pytest ") for call in calls)
    assert not [call for call in calls if call.startswith("other ")]


def test_the_test_runner_runs_on_the_project_venv(tmp_path):
    calls = _run(tmp_path, "run-tests.sh", "tests/test_one.py")
    assert any(call.startswith("project -m pytest tests/test_one.py") for call in calls), calls
    assert not [call for call in calls if call.startswith("other ")]
