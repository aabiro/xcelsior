"""Runtime logins cannot rewrite operator policy or erase policy history."""

import os

import psycopg
import pytest
from psycopg.errors import InsufficientPrivilege

from control_plane import db_roles
from tests.test_db_service_roles import provisioned_roles  # noqa: F401
from tests._parallel_db import POSTGRES_ROLES_GROUP

pytestmark = pytest.mark.xdist_group(POSTGRES_ROLES_GROUP)


@pytest.mark.parametrize("service", db_roles.runtime_role_keys())
@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE scheduling_team_policies SET weight=weight",
        "DELETE FROM scheduling_team_policies",
        "INSERT INTO scheduling_team_policies(team_key,version,created_by) VALUES('owner:forbidden',1,'runtime')",
    ],
)
def test_policy_revisions_are_operator_owned(provisioned_roles, service, statement):
    with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"]) as conn:
        conn.execute(
            psycopg.sql.SQL("SET ROLE {}").format(
                psycopg.sql.Identifier(db_roles.SERVICE_ROLES[service].name)
            )
        )
        with pytest.raises(InsufficientPrivilege):
            conn.execute(statement)


def test_no_team_policy_or_table_can_plan_a_preemption():
    with psycopg.connect(os.environ["XCELSIOR_POSTGRES_DSN"]) as conn:
        columns = {
            row[0] for row in conn.execute("""SELECT column_name FROM information_schema.columns
            WHERE table_name='scheduling_team_policies'""").fetchall()
        }
        assert not columns & {"preemption_enabled", "grace_seconds", "force_after_deadline"}
        for table in ("preemption_plans", "preemption_plan_victims", "preemption_plan_devices"):
            assert conn.execute("SELECT to_regclass(%s)", (table,)).fetchone() == (None,)
