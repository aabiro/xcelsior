"""The post-merge smoke runs from the repository root, on targets that exist.

``deploy.sh --post-merge`` runs ``api/scripts/post_merge_smoke.sh`` after the
release is live, then the synthetic gate. When the ``api/`` package was
extracted the script stayed one directory short: it took ``api/`` for the
repository, activated a ``venv/`` that is not there and ran the OpenAPI
generator without the import path, so every post-merge deploy stopped at the
smoke with ``No module named 'log_pii_filter'`` and never reached the gate.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "api" / "scripts" / "post_merge_smoke.sh"
TEXT = SCRIPT.read_text(encoding="utf-8")


def test_the_script_takes_the_repository_root_as_its_project():
    match = re.search(r'^PROJECT_DIR="\$\(cd "\$SCRIPT_DIR/([./]+)" && pwd\)"$', TEXT, re.M)
    assert match, "PROJECT_DIR is no longer worked out from SCRIPT_DIR"
    assert (SCRIPT.parent / match.group(1)).resolve() == ROOT
    assert re.search(r'^cd "\$PROJECT_DIR"$', TEXT, re.M)


def test_the_scripts_it_runs_exist_at_the_paths_it_names():
    for path in re.findall(r"^python (\S+\.py)", TEXT, re.M):
        assert (ROOT / path).is_file(), path


def test_every_test_it_runs_exists():
    block = re.search(r"PYTEST_TARGETS\+=\((.*?)\)", TEXT, re.S)
    assert block, "the smoke's test list moved"
    targets = shlex.split(block.group(1))
    first = re.search(r"PYTEST_TARGETS=\((\S+)\)", TEXT)
    assert first and list(ROOT.glob(first.group(1))), "no coverage tests match the smoke's glob"
    for target in targets:
        file, *names = target.split("::")
        source = (ROOT / file).read_text(encoding="utf-8")
        for name in names:
            assert re.search(rf"^\s*(class|def) {re.escape(name)}\b", source, re.M), target


def test_its_tests_run_on_copies_of_a_template_at_head_not_on_a_stale_database():
    # Straight against the database .env.test names, the smoke ran on whatever
    # schema that database last had (201 under a 210 release on 2026-12-16).
    template = TEXT.index("python -m tests._parallel_db template")
    run = TEXT.index('python -m pytest "${PYTEST_TARGETS[@]}"')
    assert template < run
    assert "export XCELSIOR_TEST_TEMPLATE_DSN" in TEXT[template:run]
    assert re.search(r'python -m pytest "\$\{PYTEST_TARGETS\[@\]\}" -n ', TEXT)


def test_it_runs_on_the_project_interpreter_and_import_path():
    assert "source .venv/bin/activate" in TEXT
    assert "export PYTHONPATH=" in TEXT
    assert '["tool"]["pytest"]["ini_options"]["pythonpath"]' in TEXT
