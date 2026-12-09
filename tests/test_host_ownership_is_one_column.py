"""Whose host it is is read from one column, ``hosts.owner_user_id``.

Before migration 185 a host named its owner in ``hosts.owner_id``, the
payload's ``owner``/``owner_id``/``provider_id`` and ``hosts.provider_id``, and
every reader OR-ed some of them, partly through JSONB. These hold the rule at
the source: no SQL outside the migration and the orphan listing reads a legacy
owner field of a host, and every function that decides ownership reads only
``owner_user_id``.

The release serving beside this one during a deploy still reads the legacy
fields, so ``DatabaseOps.upsert_host`` keeps writing ``owner_id`` until the
contract step in 185's docstring drops it. That write is the one exception.
"""

from __future__ import annotations

import ast
import inspect
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

#: A host's legacy owner fields, as SQL names them.
LEGACY = re.compile(
    r"(?<![\w.])(?:(?:h|hosts)\.)?payload\s*->>?\s*'(?:owner|owner_id|provider_id)'"
    r"|\b(?:h|hosts)\.owner_id\b",
    re.I,
)
HOSTS_TABLE = re.compile(r"\b(?:FROM|JOIN|UPDATE|INTO)\s+hosts\b", re.I)

#: Where reading them is the point: the migration that backfills from them and
#: the listing that explains the rows it could not resolve.
READS_LEGACY_ON_PURPOSE = {"api/scripts/hosts_without_an_owner.py"}

#: The legacy write kept for the release serving beside this one (see above).
WRITES_LEGACY = {("core/db.py", "upsert_host")}


def _sources() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [
        path
        for path in listed
        if not path.startswith(("tests/", "api/migrations/"))
        and path not in READS_LEGACY_ON_PURPOSE
    ]


def _enclosing_functions(tree: ast.AST) -> dict[int, str]:
    """line -> name of the innermost function defined over it."""
    spans: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for line in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                current = spans.get(line)
                if current is None or node.lineno >= current[0]:
                    spans[line] = (node.lineno, node.name)
    return {line: name for line, (_, name) in spans.items()}


def test_no_query_reads_a_hosts_legacy_owner_fields():
    offenders = []
    for path in _sources():
        source = (ROOT / path).read_text()
        if "hosts" not in source:
            continue
        tree = ast.parse(source)
        functions = None
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            if not (HOSTS_TABLE.search(node.value) and LEGACY.search(node.value)):
                continue
            functions = functions or _enclosing_functions(tree)
            if (path, functions.get(node.lineno)) in WRITES_LEGACY:
                continue
            offenders.append(f"{path}:{node.lineno}: {LEGACY.search(node.value).group(0)}")
    assert (
        not offenders
    ), "These queries read a host's legacy owner fields; read hosts.owner_user_id:\n" + "\n".join(
        offenders
    )


def test_the_ownership_module_queries_only_owner_user_id():
    import ownership

    tree = ast.parse(inspect.getsource(ownership))
    queries = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and HOSTS_TABLE.search(node.value)
    ]
    assert queries, "ownership.py no longer queries hosts; update this test"
    for query in queries:
        assert "owner_user_id" in query, query
        assert not re.search(r"payload|\bowner_id\b|\bprovider_id\b", query), query


def _ownership_readers():
    import provider_payouts
    import routes.agent as agent
    import routes.hosts as hosts
    import track_record
    from control_plane import identity

    return [
        hosts.visible_hosts,
        hosts._require_host_operator,
        hosts._owns,
        hosts.account_user_id,
        hosts.api_enroll_host,
        agent._require_agent_auth,
        agent._notify_provider_admission_failure,
        identity.require_admitted_host,
        track_record.host_owners,
        track_record.first_admissions,
        track_record._owner,
        provider_payouts._owner_user_id,
        provider_payouts.settlement_cut_bps,
        provider_payouts.provider_host_ids,
    ]


@pytest.mark.parametrize("reader", _ownership_readers(), ids=lambda f: f.__qualname__)
def test_an_ownership_reader_never_reads_a_legacy_owner_field(reader):
    source = inspect.getsource(reader)
    for legacy in ('"owner"', "'owner'", '"owner_id"', "payload"):
        assert legacy not in source, f"{reader.__qualname__} reads {legacy}"
