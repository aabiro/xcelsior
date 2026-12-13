"""A test module that changes the server's roles runs in the roles xdist group.

Each worker of a parallel run has a database of its own, and that isolates
rows, not roles: a role, its login, its password and who is a member of it
belong to the whole server. A module that granted itself a service role's
membership for its tests and revoked it at teardown failed another worker's
module that was still in the middle of ``SET ROLE``, and a test that let a
role log in lost it to another that set it back to ``NOLOGIN``. Such modules
join ``POSTGRES_ROLES_GROUP`` and run on one worker, one after another; this
finds the ones that do not.
"""

from __future__ import annotations

import re

from tests._parallel_db import POSTGRES_ROLES_GROUP
from tests._source_tree import REPO, read_source

#: What changes a role for the whole server: the module-scoped membership
#: fixture, the login helper, and the statements themselves.
_CHANGES_A_ROLE = re.compile(
    r"\bprovisioned_roles\b|\ballow_test_login\b|ALTER ROLE|CREATE ROLE|DROP ROLE"
    r"|TO CURRENT_USER|FROM CURRENT_USER"
)
_JOINS_THE_GROUP = "pytest.mark.xdist_group(POSTGRES_ROLES_GROUP)"


def _modules_that_change_roles() -> dict[str, str]:
    found = {}
    for path in sorted((REPO / "tests").glob("test_*.py")):
        if path.name == "test_tests_that_change_server_roles_share_one_worker.py":
            continue
        source = read_source(path)
        match = _CHANGES_A_ROLE.search(source)
        if match:
            found[path.name] = match.group(0)
    return found


def test_every_module_that_changes_a_role_joins_the_roles_group():
    outside = {
        name: what
        for name, what in _modules_that_change_roles().items()
        if _JOINS_THE_GROUP not in read_source(REPO / "tests" / name)
    }
    assert not outside, (
        "these change the server's roles but can run beside each other on two workers; "
        f"add `pytestmark = {_JOINS_THE_GROUP}` (from tests._parallel_db):\n"
        + "\n".join(f"    {name}: {what}" for name, what in sorted(outside.items()))
    )


def test_the_finder_sees_the_modules_it_guards():
    found = _modules_that_change_roles()
    assert "test_db_service_roles.py" in found
    assert "test_db_role_restore_drill.py" in found
    assert POSTGRES_ROLES_GROUP == "postgres_roles"
