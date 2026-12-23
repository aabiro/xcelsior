"""Billing is described by one versioned snapshot, and nothing not live is quoted as live.

Contract B (``billing/snapshot_contract.py``): a snapshot holds the config and
the live book in force, every billing setting, and what is live, read from the
code that refuses a launch. ``contracts/billing-snapshot/v1.schema.json`` is
generated from the contract; a reader refuses any other schema version. The
packet renderer (``core/release_facts.py packet``) fills a private template
from a snapshot and refuses a figure or a name that would describe something
not live as live.

The schema file is checked here with a small JSON Schema validator written for
this test, not with the Pydantic model it was generated from, so a schema that
stopped saying what the model enforces fails here.
"""

from __future__ import annotations

import copy
import json
import os
import re
import stat
import subprocess
import sys
from datetime import timezone
from pathlib import Path

import pytest

os.environ.setdefault("XCELSIOR_ENV", "test")

import release_facts  # noqa: E402
import snapshot_contract as contract  # noqa: E402
from release_facts import PacketRefused, render_packet  # noqa: E402
from snapshot_contract import BillingSnapshotError, load_billing_snapshot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
FAKE_SNAPSHOT = FIXTURES / "billing_snapshot.fake.json"
FAKE_TEMPLATE = FIXTURES / "billing_packet.fake.md"
FAKE_RENDERED = FIXTURES / "billing_packet.fake.expected.md"


def _fake() -> dict:
    return json.loads(FAKE_SNAPSHOT.read_text(encoding="utf-8"))


# ── A JSON Schema validator for the keywords the contract's schema uses ──

_ANNOTATIONS = {"title", "description", "$schema", "$id", "$defs"}
_ASSERTIONS = {
    "type",
    "enum",
    "const",
    "anyOf",
    "$ref",
    "properties",
    "required",
    "additionalProperties",
    "propertyNames",
    "items",
    "minItems",
    "minLength",
    "maxLength",
    "pattern",
    "minimum",
    "maximum",
    "multipleOf",
}


def _keywords(schema) -> set[str]:
    found: set[str] = set()
    if isinstance(schema, dict):
        for key, value in schema.items():
            found.add(key)
            if key in ("properties", "$defs"):
                for sub in value.values():
                    found |= _keywords(sub)
            elif key in ("anyOf",):
                for sub in value:
                    found |= _keywords(sub)
            elif key in ("items", "additionalProperties", "propertyNames"):
                found |= _keywords(value)
    return found


def _is(kind: str, value) -> bool:
    return {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: type(v) is int,
        "boolean": lambda v: type(v) is bool,
        "null": lambda v: v is None,
    }[kind](value)


def _errors(value, schema: dict, root: dict, at: str = "$") -> list[str]:
    if "$ref" in schema:
        name = schema["$ref"].removeprefix("#/$defs/")
        return _errors(value, root["$defs"][name], root, at)
    if "anyOf" in schema:
        if all(_errors(value, option, root, at) for option in schema["anyOf"]):
            return [f"{at}: matches none of anyOf"]
        return []
    if "type" in schema and not _is(schema["type"], value):
        return [f"{at}: not {schema['type']}"]
    if "const" in schema and not (
        value == schema["const"] and type(value) is type(schema["const"])
    ):
        return [f"{at}: not {schema['const']!r}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{at}: not one of {schema['enum']}"]
    errors: list[str] = []
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 1e9):
            errors.append(f"{at}: length")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{at}: does not match {schema['pattern']}")
    if type(value) is int:
        if value < schema.get("minimum", -(10**30)) or value > schema.get("maximum", 10**30):
            errors.append(f"{at}: out of range")
        if value % schema.get("multipleOf", 1):
            errors.append(f"{at}: not a multiple of {schema['multipleOf']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{at}: too few items")
        for index, item in enumerate(value):
            errors += _errors(item, schema.get("items", {}), root, f"{at}[{index}]")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{at}: {name} is missing")
        for name, item in value.items():
            if "propertyNames" in schema:
                errors += _errors(name, schema["propertyNames"], root, f"{at} key {name!r}")
            if name in properties:
                errors += _errors(item, properties[name], root, f"{at}.{name}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{at}: {name} is not in the contract")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors += _errors(item, schema["additionalProperties"], root, f"{at}.{name}")
    return errors


def _committed_schema() -> dict:
    return json.loads(contract.SCHEMA_FILE.read_text(encoding="utf-8"))


def _schema_errors(snapshot: dict) -> list[str]:
    schema = _committed_schema()
    return _errors(snapshot, schema, schema)


# ── The schema ──────────────────────────────────────────────────────


def test_the_committed_schema_is_the_one_the_contract_generates() -> None:
    assert contract.SCHEMA_FILE.read_text(encoding="utf-8") == contract.schema_text(), (
        "contracts/billing-snapshot/v1.schema.json is stale: "
        "run python -m billing.snapshot_contract --schema"
    )
    assert contract.main(["--schema", "--check"]) == 0
    schema = _committed_schema()
    assert schema["$id"].endswith("/billing-snapshot/v1.schema.json")
    assert schema["properties"]["schema_version"] == {
        "const": 1,
        "title": "Schema Version",
        "type": "integer",
    }


def test_the_validator_here_knows_every_keyword_the_schema_uses() -> None:
    """A keyword this test's validator ignored could hide a rule it never checks."""
    unknown = _keywords(_committed_schema()) - _ANNOTATIONS - _ASSERTIONS
    assert not unknown, f"teach the validator {sorted(unknown)}"
    text = contract.SCHEMA_FILE.read_text(encoding="utf-8")
    assert '"number"' not in text, "the contract has no float anywhere"


def test_the_fake_snapshot_validates_against_the_committed_schema_and_the_contract() -> None:
    assert _schema_errors(_fake()) == []
    assert load_billing_snapshot(FAKE_SNAPSHOT).config_version == 9001


def _set(path: str, value):
    def change(snapshot: dict) -> None:
        *parents, last = path.split(".")
        node = snapshot
        for part in parents:
            node = node[int(part)] if part.isdigit() else node[part]
        if value is _DROP:
            del node[int(last) if last.isdigit() else last]
        else:
            node[int(last) if last.isdigit() else last] = value

    return change


_DROP = object()
#: Where each knob and feature sits in the fake snapshot, by name.
_KNOB = {knob["setting"]: index for index, knob in enumerate(_fake()["knobs"])}
_FEATURE = {f["name"]: index for index, f in enumerate(_fake()["sellable"]["features"])}

#: Each change breaks a rule the schema file states, so both it and the
#: contract refuse it.
SCHEMA_BREAKS = {
    "a float rate": _set("price_rows.0.list_rate_micros", 1.5),
    "a float version": _set("config_version", 9001.0),
    "a boolean for a count": _set("price_rows.0.payout_topup_micros", True),
    "a string for a count": _set("price_rows.0.floor_micros", "500000"),
    "a floor past 64 bits": _set("price_rows.0.floor_micros", 2**63),
    "a zero rate": _set("price_rows.0.list_rate_micros", 0),
    "a rate in part cents": _set("price_rows.0.list_rate_micros", 1_234_567),
    "a base rate in part cents": _set("price_rows.0.base_rate_micros", 1_110_001),
    "a top-up in part cents": _set("price_rows.0.payout_topup_micros", 5_000),
    "an unknown form factor": _set("price_rows.0.form_factor", "NVL"),
    "a VRAM past 32 bits": _set("price_rows.0.vram_gb", 2**31),
    "an empty GPU model": _set("price_rows.0.gpu_model", ""),
    "a knob past 64 bits": _set(f"knobs.{_KNOB['take_rate_bp']}.value", 2**63),
    "a table entry past 64 bits": lambda s: s["knobs"][_KNOB["multipliers_bp"]]["value"].update(
        standard=-(2**63) - 1
    ),
    "an empty text knob": _set(f"knobs.{_KNOB['publish_time_zone']}.value", ""),
    "busy above 100%": _set("price_rows.0.busy_bp", 10_001),
    "an unknown tier": _set("price_rows.0.tier", "platinum"),
    "a key the contract does not name": _set("forecast", {"next_year": 1}),
    "a knob key the contract does not name": _set("knobs.0.note", "x"),
    "no currency": _set("currency", _DROP),
    "a lowercase currency": _set("currency", "cad"),
    "a local time": _set("generated_at", "2030-01-02T03:04:05+01:00"),
    "schema version 2": _set("schema_version", 2),
    "a float knob value": _set(f"knobs.{_KNOB['deadband_bp']}.value", 1.5),
    "a float in a knob table": _set(f"knobs.{_KNOB['multipliers_bp']}.value.pro", 1.5),
    "no knobs": _set("knobs", []),
    "no live pricing mode": _set("sellable.pricing_modes", []),
    "a feature off the list of statuses": _set("sellable.features.0.status", "maybe"),
    "a feature of no known kind": _set("sellable.features.0.kind", "plan"),
}


def _as_gpu_a(rows: list[dict]) -> None:
    """Fake GPU B's rows, renamed to Fake GPU A's variant under B's id."""
    for row in rows:
        row.update(gpu_model="Fake GPU A", vram_gb=24, form_factor="PCIe", high_frequency=False)


#: Each change breaks a rule between fields that only the contract states.
CONTRACT_BREAKS = {
    "a price row twice": lambda s: s["price_rows"].append(copy.deepcopy(s["price_rows"][0])),
    "a knob twice": lambda s: s["knobs"].append(copy.deepcopy(s["knobs"][0])),
    "rows without a book": _set("book_version", None),
    "a live tier the features call unbuilt": _set("sellable.tiers", ["pro"]),
    "a mode listed live and not": _set(f"sellable.features.{_FEATURE['queue']}.live", True),
    "a tier missing from the features": lambda s: s["sellable"]["features"].pop(
        _FEATURE["community"]
    ),
    "a switch that disagrees with its knob": lambda s: s["sellable"]["features"][
        _FEATURE["take_ladder_on"]
    ].update(live=True, status="live"),
    "a switch no knob applies while or unless": lambda s: (
        _set(f"knobs.{_KNOB['take_ladder_bp']}.applies_while", None)(s),
        _set(f"knobs.{_KNOB['take_rate_bp']}.applies_unless", None)(s),
    ),
    "a switch named by no knob at all": _set(
        f"knobs.{_KNOB['take_ladder_bp']}.applies_while", "payout_minimum_micros"
    ),
    "a tier table keyed by something else": _set(
        f"knobs.{_KNOB['multipliers_bp']}.value", {"gold": 1}
    ),
    "a month thirteen": _set("generated_at", "2030-13-02T03:04:05Z"),
    "a GPU variant under two ids": lambda s: _as_gpu_a(s["price_rows"][4:8]),
    "one id with two variants": _set("price_rows.1.vram_gb", 48),
    "a rate under its floor and its ceiling": lambda s: s["price_rows"][0].update(
        floor_micros=99_990_000, ceiling_micros=None
    ),
    "a knob gated by itself": _set(
        f"knobs.{_KNOB['take_ladder_on']}.applies_while", "take_ladder_on"
    ),
    "a knob gated off by itself": _set(
        f"knobs.{_KNOB['take_ladder_on']}.applies_unless", "take_ladder_on"
    ),
    "a knob live only while one switch is both on and off": _set(
        f"knobs.{_KNOB['take_rate_bp']}.applies_while", "take_ladder_on"
    ),
    "an off-switch named by no knob at all": _set(
        f"knobs.{_KNOB['take_rate_bp']}.applies_unless", "payout_minimum_micros"
    ),
}


@pytest.mark.parametrize("change", SCHEMA_BREAKS.values(), ids=SCHEMA_BREAKS.keys())
def test_the_schema_file_and_the_contract_both_refuse_what_the_schema_states(change) -> None:
    snapshot = _fake()
    change(snapshot)
    assert _schema_errors(snapshot), "the committed schema accepted it"
    with pytest.raises(BillingSnapshotError):
        load_billing_snapshot(snapshot)


@pytest.mark.parametrize("change", CONTRACT_BREAKS.values(), ids=CONTRACT_BREAKS.keys())
def test_the_contract_refuses_a_snapshot_that_contradicts_itself(change) -> None:
    snapshot = _fake()
    change(snapshot)
    with pytest.raises(BillingSnapshotError):
        load_billing_snapshot(snapshot)


@pytest.mark.parametrize("version", [2, 0, "1", 1.0, True, None, [1]])
def test_a_reader_refuses_any_schema_version_but_the_one_it_reads(version) -> None:
    snapshot = _fake()
    snapshot["schema_version"] = version
    with pytest.raises(BillingSnapshotError, match="schema_version"):
        load_billing_snapshot(snapshot)
    del snapshot["schema_version"]
    with pytest.raises(BillingSnapshotError, match="schema_version None"):
        load_billing_snapshot(snapshot)


def test_a_reader_refuses_json_that_names_a_key_twice() -> None:
    text = FAKE_SNAPSHOT.read_text(encoding="utf-8")
    twice = text.replace('"config_version": 9001,', '"config_version": 9001, "config_version": 1,')
    assert twice != text
    with pytest.raises(BillingSnapshotError, match="twice"):
        load_billing_snapshot(twice)
    with pytest.raises(BillingSnapshotError, match="not JSON"):
        load_billing_snapshot("{")
    with pytest.raises(BillingSnapshotError, match="JSON object"):
        load_billing_snapshot("[]")


# ── Building from the database ──────────────────────────────────────

_VARIANTS = [
    ("Contract B Test GPU One", 24, "PCIe", False, 1_230_000),
    ("Contract B Test GPU Two", 80, "SXM", True, 4_560_000),
]


@pytest.mark.needs_db
def test_a_snapshot_of_the_live_book_holds_every_row_and_setting_in_force() -> None:
    import decisions
    import price_book
    from db import pg_transaction
    from tests._db_helpers import publish_test_rates

    book = publish_test_rates(_VARIANTS)
    snapshot = contract.build_in_force()
    assert _schema_errors(snapshot) == []
    with pg_transaction() as conn:
        live, settings = price_book.in_force(conn)
        expected_rows = conn.execute(
            "SELECT count(*) FROM price_rows WHERE book_version = %s", (book,)
        ).fetchone()[0]
    view = price_book.settings_view(settings)
    assert (snapshot["book_version"], snapshot["config_version"]) == (live, settings.config_version)
    assert live == book
    assert [k["setting"] for k in snapshot["knobs"]] == [d.setting for d in decisions.DECISIONS]
    assert {k["setting"]: k["value"] for k in snapshot["knobs"]} == view
    assert len(snapshot["price_rows"]) == expected_rows
    for model, vram, form, high_frequency, rate in _VARIANTS:
        rows = [r for r in snapshot["price_rows"] if r["gpu_model"] == model]
        assert [r["tier"] for r in rows] == list(price_book.TIERS)
        assert {r["list_rate_micros"] for r in rows} == {rate}
        assert {(r["vram_gb"], r["form_factor"], r["high_frequency"]) for r in rows} == {
            (vram, form, high_frequency)
        }
    assert snapshot["currency"] == "CAD"


@pytest.mark.needs_db
def test_the_snapshot_round_trips_through_the_cli_the_route_and_the_reader(
    tmp_path, monkeypatch
) -> None:
    from fastapi.testclient import TestClient

    from api import app
    from tests._db_helpers import publish_test_rates

    publish_test_rates(_VARIANTS)
    out = tmp_path / "snapshot.json"
    assert contract.main(["--out", str(out)]) == 0
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    written = json.loads(out.read_text(encoding="utf-8"))
    read = load_billing_snapshot(out)
    assert read.model_dump(mode="json") == written
    assert json.loads(contract.snapshot_text(read.model_dump(mode="json"))) == written

    client = TestClient(app)
    admin = {
        "Authorization": "Bearer "
        + (os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production")
    }
    served = client.get("/api/admin/billing/snapshot", headers=admin)
    assert served.status_code == 200, served.text
    assert served.headers["cache-control"] == "private, no-store"
    body = served.json()
    assert load_billing_snapshot(body)
    assert {**body, "generated_at": None} == {**written, "generated_at": None}
    # The suite turns sign-in off for every test (conftest); with it on, the
    # route answers an admin only.
    monkeypatch.setattr("routes._deps.AUTH_REQUIRED", True)
    assert client.get("/api/admin/billing/snapshot").status_code == 401
    assert client.get("/api/admin/billing/snapshot", headers=admin).status_code == 200


@pytest.mark.needs_db
def test_a_snapshot_is_read_in_one_read_only_repeatable_read_transaction(monkeypatch) -> None:
    import psycopg

    seen = {}
    build = contract.build_billing_snapshot

    def watched(conn, **kwargs):
        seen["isolation"] = conn.execute("SHOW transaction_isolation").fetchone()[0]
        seen["read_only"] = conn.execute("SHOW transaction_read_only").fetchone()[0]
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("CREATE TEMP TABLE snapshot_wrote (x int)")
        raise RuntimeError("stop: the transaction is aborted by the refused write")

    monkeypatch.setattr(contract, "build_billing_snapshot", watched)
    with pytest.raises(RuntimeError, match="stop"):
        contract.build_in_force()
    assert seen == {"isolation": "repeatable read", "read_only": "on"}
    monkeypatch.setattr(contract, "build_billing_snapshot", build)
    assert contract.build_in_force()["schema_version"] == 1


@pytest.mark.needs_db
def test_a_snapshot_is_dated_by_the_database_when_its_transaction_began() -> None:
    import time

    from db import pg_transaction

    with pg_transaction() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        began = conn.execute("SELECT now()").fetchone()[0]
        time.sleep(1.1)
        snapshot = contract.build_billing_snapshot(conn)
    assert snapshot["generated_at"] == began.astimezone(timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")


def test_a_switch_that_is_not_on_or_off_is_refused_not_read_as_off() -> None:
    for value in (1, 0, None, "false"):
        with pytest.raises(BillingSnapshotError, match="not on or off"):
            contract.sellable({"take_ladder_on": value})


def test_a_decision_depends_only_on_a_real_switch_or_on_the_tiers() -> None:
    import decisions

    by_setting = {d.setting: d for d in decisions.DECISIONS}
    for decision in decisions.DECISIONS:
        for gate in (decision.applies_while, decision.applies_unless):
            if gate:
                switch = by_setting[gate]
                assert switch.setting != decision.setting
                assert switch.unit == "on or off"
                assert switch.applies_while is None and switch.applies_unless is None
        assert not (decision.applies_while and decision.applies_while == decision.applies_unless)
        # A setting that decides only while something is on (or off) names that
        # switch, and a table per tier says so, so the snapshot can gate them.
        if re.search(r"\bwhile\b.*\bis on\b", decision.decides):
            assert decision.applies_while, decision.setting
        if re.search(r"\bwhile\b.*\bis off\b", decision.decides):
            assert decision.applies_unless, decision.setting
        assert decision.keyed_by_tier == decision.unit.endswith("per tier"), decision.setting


def test_a_missing_schema_file_is_reported_as_missing(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(contract, "SCHEMA_FILE", contract.ROOT / "contracts" / "none" / "v9.json")
    assert contract.main(["--schema", "--check"]) == 1
    assert capsys.readouterr().err.startswith("missing: contracts/none/v9.json")


def test_the_sellable_block_is_read_from_the_code_that_refuses_a_launch(monkeypatch) -> None:
    import control_plane.contracts as launch
    import price_book

    view = {"take_ladder_on": False}
    block = contract.sellable(view)
    assert block["pricing_modes"] == list(launch.LAUNCH_PRICING_MODES) == ["on_demand"]
    assert block["tiers"] == ["standard"]
    status = {(f["kind"], f["name"]): f["status"] for f in block["features"]}
    assert status == {
        ("pricing_mode", "on_demand"): "live",
        ("pricing_mode", "queue"): "unbuilt",
        ("pricing_mode", "reserved"): "unbuilt",
        ("pricing_mode", "spot"): "retired",
        **{("tier", t): ("live" if t == "standard" else "unbuilt") for t in price_book.TIERS},
        ("switch", "take_ladder_on"): "off",
    }
    for kind, name in status:
        if kind == "pricing_mode" and status[(kind, name)] != "live":
            with pytest.raises(ValueError):
                launch.require_job_pricing_mode(name)

    monkeypatch.setattr(launch, "LAUNCH_PRICING_MODES", ("on_demand", "reserved"))
    changed = contract.sellable({"take_ladder_on": True})
    assert changed["pricing_modes"] == ["on_demand", "reserved"]
    status = {(f["kind"], f["name"]): f["status"] for f in changed["features"]}
    assert status[("pricing_mode", "reserved")] == "live"
    assert status[("switch", "take_ladder_on")] == "live"


# ── The packet ──────────────────────────────────────────────────────


def _render(template: str, snapshot: dict | None = None) -> str:
    return render_packet(template, _fake() if snapshot is None else snapshot)


def test_the_fake_packet_renders_from_the_fake_snapshot_with_its_versions_on_top() -> None:
    page = render_packet(FAKE_TEMPLATE.read_text(encoding="utf-8"), FAKE_SNAPSHOT)
    assert page == FAKE_RENDERED.read_text(encoding="utf-8")
    assert page.splitlines()[0] == (
        "Billing figures (CAD) from snapshot v1: config 9001, book 4242, "
        "read 2030-01-02T03:04:05Z."
    )


@pytest.mark.parametrize(
    ("template", "status"),
    [
        ("Reserved instances save a third.", "unbuilt"),
        ("Queue pricing is cheaper for batch work.", "unbuilt"),
        ("Rent on demand, or by queue pricing.", "unbuilt"),
        ("Reserved-capacity contracts start next month.", "unbuilt"),
        ("Rent on demand or as Reserved.", "unbuilt"),
        ("Spot rentals are the cheapest way in.", "retired"),
        ("The Pro tier adds priority support.", "unbuilt"),
        ("the secure-tier rate is listed below", "unbuilt"),
        ("The take ladder rewards loyal hosts.", "off"),
    ],
)
def test_a_template_naming_queue_or_reserved_as_live_is_refused_while_launches_are_on_demand_only(
    template, status
) -> None:
    from control_plane.contracts import LAUNCH_PRICING_MODES

    assert LAUNCH_PRICING_MODES == ("on_demand",)
    with pytest.raises(PacketRefused, match=f"line 1: .* which is {status}"):
        _render(template)
    page = _render(f"{{{{{status}}}}}{template}{{{{/{status}}}}}")
    assert template in page
    for other in set(contract.NOT_LIVE) - {status}:
        with pytest.raises(PacketRefused, match=f"names nothing that is {other}"):
            _render(f"{{{{{other}}}}}{template}{{{{/{other}}}}}")


def test_a_block_around_only_live_figures_is_refused_as_a_false_label() -> None:
    for block in contract.NOT_LIVE:
        with pytest.raises(PacketRefused, match="its label would be false"):
            _render(f"{{{{{block}}}}}{{{{rate:standard:Fake GPU A:24:PCIe|cad}}}}{{{{/{block}}}}}")
    page = _render(
        "{{unbuilt}}Pro at {{rate:pro:Fake GPU A:24:PCIe|cad}}, against "
        "{{rate:standard:Fake GPU A:24:PCIe|cad}} today.{{/unbuilt}}"
    )
    assert page.endswith("Not built yet: Pro at $1.37, against $1.11 today.")


def test_the_packet_block_labels_are_the_contract_statuses_that_are_not_live() -> None:
    assert tuple(release_facts._PACKET_BLOCK_LABEL) == contract.NOT_LIVE
    assert contract.NOT_LIVE == ("unbuilt", "retired", "off")


def test_the_packet_names_what_the_snapshot_lists_live() -> None:
    snapshot = _fake()
    snapshot["sellable"]["pricing_modes"] = ["on_demand", "reserved"]
    snapshot["sellable"]["features"][_FEATURE["reserved"]].update(live=True, status="live")
    assert "Reserved instances" in _render("Reserved instances save a third.", snapshot)
    with pytest.raises(PacketRefused, match="queue"):
        _render("Queue pricing too.", snapshot)


@pytest.mark.parametrize(
    ("template", "page"),
    [
        ("{{rate:pro:Fake GPU A:24:PCIe|cad|unbuilt}}", "$1.37 (unbuilt)"),
        ("{{unbuilt}}{{rate:pro:Fake GPU A:24:PCIe|cad}}{{/unbuilt}}", "Not built yet: $1.37"),
        (
            "{{unbuilt}}{{rate:pro:Fake GPU A:24:PCIe|cad|unbuilt}}{{/unbuilt}}",
            "Not built yet: $1.37",
        ),
        ("{{knob:take_ladder_bp.zenith|pct|off}}", "9.87% (off)"),
        ("{{knob:multipliers_bp.standard|pct}}", "100%"),
        ("{{knob:multipliers_bp.pro|pct|unbuilt}}", "123% (unbuilt)"),
        ("{{knob:take_ladder_on}}", "false"),
        ("{{knob:payout_minimum_micros|cad}}", "$13.45"),
        ("{{knob:reference_max_age_days}}", "9"),
        ("{{knob:failure_credit_hours}}", "3"),
        ("{{knob:payout_review_multiple_bp|pct}}", "250%"),
        ("{{knob:zero_balance_second_email_s|days}}", "3"),
        ("{{knob:publish_time_zone}}", "Etc/UTC"),
        ("{{rate:standard:Fake GPU B:80:SXM:hf|cad}}", "$3.33"),
        ("{{unbuilt}}{{/unbuilt}}", ""),
    ],
)
def test_a_figure_renders_exactly_with_the_label_its_status_needs(template, page) -> None:
    assert _render(template).split("\n\n", 1)[1] == page


@pytest.mark.parametrize(
    ("template", "refusal"),
    [
        ("{{rate:pro:Fake GPU A:24:PCIe}}", "pro is unbuilt"),
        ("{{rate:standard:Fake GPU A:24:PCIe|unbuilt}}", "standard is live, not unbuilt"),
        ("{{off}}{{rate:pro:Fake GPU A:24:PCIe}}{{/off}}", "pro is unbuilt"),
        ("{{knob:take_ladder_bp.zenith|pct}}", "take_ladder_on is off"),
        ("{{knob:take_ladder_bp.zenith|pct|unbuilt}}", "take_ladder_on is off"),
        ("{{unbuilt}}{{knob:take_ladder_bp.zenith|pct}}{{/unbuilt}}", "take_ladder_on is off"),
        ("{{knob:multipliers_bp.secure|pct}}", "secure is unbuilt"),
        ("{{knob:multipliers_bp.standard|pct|unbuilt}}", "standard is live"),
        ("{{knob:payout_minimum_micros|cad|unbuilt}}", "in force, not unbuilt"),
        ("{{knob:no_such_setting}}", "no setting 'no_such_setting'"),
        ("{{knob:multipliers_bp|pct}}", "is a table"),
        ("{{knob:multipliers_bp.gold|pct}}", "no entry 'gold'"),
        ("{{knob:payout_first_hold_s|cad}}", "cannot be written as cad"),
        ("{{knob:take_rate_bp|days}}", "cannot be written as days"),
        ("{{knob:take_rate_bp|euro}}", "unknown format"),
        ("{{knob:take_rate_bp|pct|cad}}", "at most one format"),
        ("{{knob:publish_time_zone|pct}}", "not a number"),
        ("{{rate:standard:Fake GPU A:24:PCIe|pct}}", "cannot be written as pct"),
        ("{{rate:standard:Fake GPU A:48:PCIe|cad}}", "has 0 such rates, not one"),
        ("{{rate:standard:Fake GPU A:24:PCIe}}", "write it as |cad"),
        ("{{knob:payout_minimum_micros}}", "write it as |cad"),
        ("{{knob:take_rate_bp}}", "write it as |pct"),
        ("{{knob:stale_after_s}}", "write it as |days"),
        ("{{rate:standard:Fake GPU A:PCIe}}", "a rate is rate:"),
        ("{{rate:gold:Fake GPU A:24:PCIe}}", "no tier 'gold'"),
        ("{{forecast:next_year}}", "a figure is knob:"),
        ("{{unbuilt}}open", "never closed"),
        ("{{unbuilt}}a{{off}}b{{/off}}{{/unbuilt}}", "do not nest"),
        ("a{{/off}}", "closes no"),
        ("{{unbuilt}}a{{/off}}", "closes no"),
        ("{{knob:take_rate_bp|pct", "not closed"),
        ("costs }} less", "not closed"),
    ],
)
def test_a_figure_the_snapshot_cannot_state_truthfully_is_refused(template, refusal) -> None:
    with pytest.raises(PacketRefused, match=re.escape(refusal)):
        _render(template)


def test_the_refusal_names_the_line_of_the_template() -> None:
    template = (
        "Fine.\n{{knob:take_rate_bp|pct}}\n\n{{unbuilt}}Queue pricing.{{/unbuilt}}\nReserved too.\n"
    )
    with pytest.raises(PacketRefused, match=r"line 5: 'Reserved' names reserved"):
        _render(template)


@pytest.mark.parametrize(
    ("template", "refusal"),
    [
        (
            "Fine.\n\nNow {{knob:no_such_setting}}.",
            "line 3: {{knob:no_such_setting}}: the snapshot has no setting",
        ),
        ("A\n{{knob:take_rate_bp|pct}}\nB {{rate:pro:Fake GPU A:24:PCIe|cad}}", "line 3: "),
        ("A\n{{unbuilt}}Queue,\nat {{knob:take_rate_bp}}.{{/unbuilt}}", "line 3: "),
        ("A\nB\n{{knob:take_rate_bp|pct", "line 3: a figure is not closed"),
        ("A {{knob:take_rate_bp|pct}}\nB }} C", "line 2: a figure is not closed"),
    ],
)
def test_a_figure_refusal_names_the_line_the_figure_is_on(template, refusal) -> None:
    with pytest.raises(PacketRefused, match=re.escape(refusal)):
        _render(template)


def test_braces_in_a_value_from_the_snapshot_are_not_taken_for_the_templates() -> None:
    snapshot = _fake()
    snapshot["knobs"][_KNOB["publish_time_zone"]]["value"] = "Etc/{{UTC}}"
    assert _render("{{knob:publish_time_zone}}", snapshot).endswith("\n\nEtc/{{UTC}}")


def test_release_facts_loads_with_only_core_on_the_path_as_its_generator_loads_it() -> None:
    """``api/scripts/generate_release_facts.py`` puts only ``core/`` on the path.

    The packet mode reaches ``billing/`` only when it runs, so an import of a
    billing module at the top of ``release_facts`` breaks the generator and the
    release; this suite cannot see that in-process, where every folder is on
    the path.
    """
    loaded = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, 'core'); "
            "import release_facts; print(release_facts.currency())",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert loaded.returncode == 0, loaded.stderr[-2000:]
    assert loaded.stdout.strip() == release_facts.currency()


def test_the_cad_format_refuses_a_snapshot_in_another_currency() -> None:
    snapshot = _fake()
    snapshot["currency"] = "USD"
    with pytest.raises(PacketRefused, match="not CAD"):
        _render("{{knob:payout_minimum_micros|cad}}", snapshot)


def test_the_packet_refuses_a_snapshot_of_another_schema_version() -> None:
    snapshot = _fake()
    snapshot["schema_version"] = 2
    with pytest.raises(PacketRefused, match="schema_version 2"):
        _render("Nothing.", snapshot)


def test_the_packet_mode_shadows_nothing_release_facts_already_defines() -> None:
    """A second ``def`` of a name replaces the first for every later call.

    The packet helpers once reused ``_figure`` and ``_dollars``, and the copy
    of every threshold and the minimum withdrawal ("$20") broke with them.
    """
    import ast
    from collections import Counter

    tree = ast.parse(Path(release_facts.__file__).read_text(encoding="utf-8"))
    names: Counter[str] = Counter()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names[node.name] += 1
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names[node.target.id] += 1
    assert [name for name, count in names.items() if count > 1] == []
    assert re.fullmatch(r"\$\d+", release_facts.minimum_withdrawal())


# ── Where exports may be written ────────────────────────────────────


def test_neither_writer_puts_an_export_in_the_repository_or_over_its_sources(tmp_path) -> None:
    inside = ROOT / "snapshot-should-never-exist.json"
    assert contract.main(["--out", str(inside)]) == 2
    assert not inside.exists()
    link = tmp_path / "into-the-repo.json"
    link.symlink_to(inside)
    assert contract.main(["--out", str(link)]) == 2
    assert not inside.exists()
    assert contract.main(["--out", str(tmp_path)]) == 2
    assert contract.main(["--out", str(tmp_path / "missing" / "s.json")]) == 2
    assert contract.main(["--out"]) == 2
    assert contract.main(["--out", "--schema"]) == 2

    template = tmp_path / "packet.md"
    template.write_text("Fee: {{knob:take_rate_bp|pct}}\n", encoding="utf-8")
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(FAKE_SNAPSHOT.read_text(encoding="utf-8"), encoding="utf-8")
    base = ["packet", "--snapshot", str(snapshot), "--template", str(template)]
    before = (template.read_bytes(), snapshot.read_bytes())
    for out in (template, snapshot, inside):
        assert release_facts._main([*base, "--out", str(out)]) == 1
    assert (template.read_bytes(), snapshot.read_bytes()) == before
    assert not inside.exists()
    assert release_facts._main([*base, "--snapshot", str(snapshot)]) == 2
    assert release_facts._main(["packet", "--template", str(template)]) == 2
    assert release_facts._main([*base, "--draft", "x"]) == 2

    page = tmp_path / "page.md"
    assert release_facts._main([*base, "--out", str(page)]) == 0
    assert page.read_text(encoding="utf-8").endswith("Fee: 12.34%\n")
    assert stat.S_IMODE(page.stat().st_mode) == 0o600


def test_an_export_never_goes_in_the_tree_the_code_runs_from(tmp_path, monkeypatch) -> None:
    """A deployed tree may have no .git; the code's own tree is refused all the same."""
    deployed = tmp_path / "app"
    (deployed / "billing").mkdir(parents=True)
    monkeypatch.setattr(contract, "ROOT", deployed)
    with pytest.raises(BillingSnapshotError, match="in the repository"):
        contract.export_destination(deployed / "billing" / "snapshot.json")
    assert contract.export_destination(tmp_path / "snapshot.json") == tmp_path / "snapshot.json"


def test_an_export_goes_in_no_git_work_tree_and_over_no_source_by_another_name(tmp_path) -> None:
    checkout = tmp_path / "some-checkout"
    (checkout / ".git").mkdir(parents=True)
    (checkout / "exports").mkdir()
    with pytest.raises(BillingSnapshotError, match="git work tree"):
        contract.export_destination(checkout / "exports" / "snapshot.json")
    assert contract.main(["--out", str(checkout / "snapshot.json")]) == 2

    template = tmp_path / "packet.md"
    template.write_text("Fee: {{knob:take_rate_bp|pct}}\n", encoding="utf-8")
    hard = tmp_path / "same-file.md"
    os.link(template, hard)
    with pytest.raises(BillingSnapshotError, match="made from"):
        contract.export_destination(hard, not_onto=(template,))
    argv = ["packet", "--snapshot", str(FAKE_SNAPSHOT), "--template", str(template)]
    assert release_facts._main([*argv, "--out", str(hard)]) == 1
    assert template.read_text(encoding="utf-8") == "Fee: {{knob:take_rate_bp|pct}}\n"


def test_an_unreadable_input_is_refused_in_one_line(tmp_path, capsys) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(BillingSnapshotError, match="cannot read"):
        load_billing_snapshot(missing)
    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe{")
    with pytest.raises(BillingSnapshotError, match="cannot read"):
        load_billing_snapshot(binary)
    template = tmp_path / "packet.md"
    template.write_bytes(b"Fee \xff\n")
    for argv in (
        ["packet", "--snapshot", str(missing), "--template", str(FAKE_TEMPLATE)],
        ["packet", "--snapshot", str(FAKE_SNAPSHOT), "--template", str(template)],
        ["packet", "--snapshot", str(FAKE_SNAPSHOT), "--template", str(tmp_path / "none.md")],
    ):
        assert release_facts._main(argv) == 1
        assert capsys.readouterr().err.startswith("refused: ")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("an integer longer than Python reads", '{"schema_version": 1, "x": ' + "9" * 5000 + "}"),
        (
            "nesting deeper than Python reads",
            '{"schema_version": 1, "x": ' + "[" * 100_000 + "]" * 100_000 + "}",
        ),
        ("NaN", '{"schema_version": 1, "x": NaN}'),
        ("Infinity", '{"schema_version": 1, "x": -Infinity}'),
    ],
)
def test_input_python_cannot_read_as_json_is_refused_not_raised(
    name, text, tmp_path, capsys
) -> None:
    with pytest.raises(BillingSnapshotError, match="not JSON"):
        load_billing_snapshot(text)
    source = tmp_path / "snapshot.json"
    source.write_text(text, encoding="utf-8")
    argv = ["packet", "--snapshot", str(source), "--template", str(FAKE_TEMPLATE)]
    assert release_facts._main(argv) == 1
    assert capsys.readouterr().err.startswith("refused: ")


def test_the_cli_refuses_in_one_line_when_the_database_cannot_be_read(
    tmp_path, monkeypatch, capsys
) -> None:
    import psycopg

    def unreachable():
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(contract, "build_in_force", unreachable)
    out = tmp_path / "snapshot.json"
    assert contract.main(["--out", str(out)]) == 1
    assert capsys.readouterr().err == "refused: OperationalError: connection refused\n"
    assert not out.exists()


@pytest.mark.parametrize(
    ("value", "page"),
    [
        (-5, "-$0.000005"),
        (-1_500_000, "-$1.50"),
        (0, "$0.00"),
        (1_234_567_890_000, "$1,234,567.89"),
        (2**63 - 1, "$9,223,372,036,854.775807"),
    ],
)
def test_money_is_written_exactly_with_its_sign(value, page) -> None:
    snapshot = _fake()
    snapshot["knobs"][_KNOB["payout_minimum_micros"]]["value"] = value
    assert _render("{{knob:payout_minimum_micros|cad}}", snapshot).split("\n\n", 1)[1] == page


@pytest.mark.parametrize(
    ("seconds", "page"),
    [(86_400, "1"), (129_600, "1.5"), (21_600, "0.25"), (0, "0"), (3_600, None), (1, None)],
)
def test_days_are_written_exactly_or_refused(seconds, page) -> None:
    snapshot = _fake()
    snapshot["knobs"][_KNOB["stale_after_s"]]["value"] = seconds
    template = "{{knob:stale_after_s|days}}"
    if page is None:
        with pytest.raises(PacketRefused, match="no decimal number of days"):
            _render(template, snapshot)
    else:
        assert _render(template, snapshot).split("\n\n", 1)[1] == page


def test_a_rate_names_a_model_whose_name_holds_a_colon_and_only_ascii_digits_for_vram() -> None:
    snapshot = _fake()
    for row in snapshot["price_rows"]:
        if row["gpu_model"] == "Fake GPU A":
            row["gpu_model"] = "Fake:GPU A"
    assert _render("{{rate:standard:Fake:GPU A:24:PCIe|cad}}", snapshot).endswith("$1.11")
    for vram in ("²⁴", "٢٤", "24.0", ""):
        with pytest.raises(PacketRefused, match="a rate is rate:"):
            _render(f"{{{{rate:standard:Fake GPU A:{vram}:PCIe|cad}}}}")


def test_a_figure_behind_two_features_needs_each_one_marked_or_blocked() -> None:
    snapshot = _fake()
    # The tier table, applying only while the (off) take ladder is on.
    snapshot["knobs"][_KNOB["multipliers_bp"]]["applies_while"] = "take_ladder_on"
    assert (
        _render(
            "{{unbuilt}}Pro at {{knob:multipliers_bp.pro|pct|off}}.{{/unbuilt}}", snapshot
        ).split("\n\n", 1)[1]
        == "Not built yet: Pro at 123% (off)."
    )
    assert _render("{{knob:multipliers_bp.standard|pct|off}}", snapshot).endswith("100% (off)")
    for template, refusal in (
        ("{{knob:multipliers_bp.pro|pct|off}}", "pro is unbuilt"),
        ("{{knob:multipliers_bp.pro|pct|unbuilt}}", "take_ladder_on is off"),
        ("{{knob:multipliers_bp.standard|pct}}", "take_ladder_on is off"),
        ("{{knob:multipliers_bp.standard|pct|unbuilt}}", "not unbuilt"),
    ):
        with pytest.raises(PacketRefused, match=re.escape(refusal)):
            _render(template, snapshot)


def _ladder_on(snapshot: dict) -> dict:
    snapshot["knobs"][_KNOB["take_ladder_on"]]["value"] = True
    snapshot["sellable"]["features"][_FEATURE["take_ladder_on"]].update(live=True, status="live")
    return snapshot


def test_the_flat_take_is_never_quoted_as_live_while_the_ladder_sets_each_hosts_take() -> None:
    # The ladder off (as the sample has it): the flat take is the take, and nothing else.
    assert _render("{{knob:take_rate_bp|pct}}").endswith("12.34%")
    with pytest.raises(PacketRefused, match=re.escape("take_ladder_on is off, not off")):
        _render("{{knob:take_rate_bp|pct|off}}")
    # The ladder on: the levels are the take, and the flat take is off.
    on = _ladder_on(_fake())
    load_billing_snapshot(on)
    assert _render("{{knob:take_ladder_bp.zenith|pct}}", on).endswith("9.87%")
    assert _render("{{knob:take_rate_bp|pct|off}}", on).endswith("12.34% (off)")
    assert _render("{{off}}Flat: {{knob:take_rate_bp|pct}}.{{/off}}", _ladder_on(_fake()))
    for template in ("{{knob:take_rate_bp|pct}}", "{{knob:take_rate_bp|pct|unbuilt}}"):
        with pytest.raises(PacketRefused, match=re.escape("take_ladder_on is live")):
            _render(template, _ladder_on(_fake()))


def test_prose_naming_tiers_that_are_not_sold_in_the_plural_is_refused() -> None:
    for prose in ("The Pro and Secure tiers are coming.", "secure-tiers", "Pro tier"):
        with pytest.raises(PacketRefused, match="which is unbuilt"):
            _render(prose)


def test_a_refused_packet_writes_nothing(tmp_path) -> None:
    template = tmp_path / "packet.md"
    template.write_text("Reserved instances save a third.\n", encoding="utf-8")
    page = tmp_path / "page.md"
    argv = ["packet", "--snapshot", str(FAKE_SNAPSHOT), "--template", str(template)]
    assert release_facts._main([*argv, "--out", str(page)]) == 1
    assert not page.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["packet.md"]
