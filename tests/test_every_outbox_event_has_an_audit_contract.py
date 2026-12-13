"""Every event the code puts on the outbox has an audit contract.

The audit sink dead-letters an event whose type has no active contract ("no
active contract for ..."), so the audit log silently lacks it. Eight emitted
types had none, and production had dead-lettered 47 of their events by
2026-12-13. This scans the production code for every event type it emits and
fails on one the registry does not know.
"""

from __future__ import annotations

import ast
import pathlib

from analytics.contracts import CONTRACTS

ROOT = pathlib.Path(__file__).resolve().parent.parent
PACKAGES = ("api", "auth", "billing", "control_plane", "core", "hosts", "privacy", "workers")
SKIP_PARTS = {"node_modules", "migrations", "tests", "frontend", "mcp", "mcp-cli", "wizard"}

#: `Event(...)` is the hash-chained event store (`events`), not the outbox; its
#: types are a separate vocabulary and never reach the audit sink.
NOT_OUTBOX_CALLS = {"Event"}

#: Types built at run time, with the source that builds them. The test fails if
#: the source changes, so a new dynamic type can't slip past.
DYNAMIC = {
    "control_plane/runtime_callbacks.py": (
        'event_type=f"job.v1.{kind}_ready"',
        {"job.v1.http_ports_ready", "job.v1.auto_launch_ports_ready"},
    ),
}

REGISTERED = {contract.event_type for contract in CONTRACTS}


def _call_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _emitted() -> dict[str, str]:
    found: dict[str, str] = {}
    for package in PACKAGES:
        for path in (ROOT / package).rglob("*.py"):
            if SKIP_PARTS.intersection(path.relative_to(ROOT).parts):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or _call_name(node) in NOT_OUTBOX_CALLS:
                    continue
                for keyword in node.keywords:
                    value = keyword.value
                    if (
                        keyword.arg == "event_type"
                        and isinstance(value, ast.Constant)
                        and isinstance(value.value, str)
                    ):
                        found.setdefault(value.value, f"{path.relative_to(ROOT)}:{node.lineno}")
    return found


def test_every_literal_event_type_on_the_outbox_has_a_contract():
    emitted = _emitted()
    assert len(emitted) > 20, "the scan found too few event types to be looking anywhere"
    missing = {etype: where for etype, where in emitted.items() if etype not in REGISTERED}
    assert not missing, f"emitted with no audit contract (the audit sink drops them): {missing}"


def test_every_event_type_built_at_run_time_has_a_contract():
    for relative, (source, types) in DYNAMIC.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert source in text, f"{relative} no longer builds {source}; update DYNAMIC"
        assert types <= REGISTERED, f"no contract for {sorted(types - REGISTERED)}"


def test_every_automatic_resume_event_has_a_contract():
    from control_plane.attempts import RESUME_EVENT_TYPES

    assert set(RESUME_EVENT_TYPES.values()) <= REGISTERED
