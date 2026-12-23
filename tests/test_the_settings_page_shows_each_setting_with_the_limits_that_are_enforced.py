"""The billing settings page shows every setting with the limits that are enforced.

``GET /api/admin/price-book/config`` lists each setting of the pricing config
(``catalog``) with its label, its group, what it decides, how the page edits
it, and every rule that guards it. The rules are the ones that refuse a config
(``core/config_rules.py``), so a limit cannot read one way on the page and be
enforced another: each range the page shows is refused just outside it, with
the rule's own words, through the route the page saves with.
"""

from __future__ import annotations

import os
import re

import pytest

pytestmark = pytest.mark.needs_db

ADMIN = {
    "Authorization": "Bearer "
    + (os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production")
}


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api import app

    return TestClient(app)


def _config(client) -> dict:
    response = client.get("/api/admin/price-book/config", headers=ADMIN)
    assert response.status_code == 200, response.text
    return response.json()


def test_every_setting_is_listed_once_with_a_label_a_group_and_an_editor(client):
    import decisions
    import price_book

    catalog = _config(client)["catalog"]
    assert [item["setting"] for item in catalog] == list(decisions.SHOWN_AS)
    assert {item["setting"] for item in catalog} == set(price_book.CONFIG_FIELDS)
    # Each group's settings together, the groups in order.
    groups = [item["group"] for item in catalog]
    shown = [group for at, group in enumerate(groups) if at == 0 or groups[at - 1] != group]
    assert shown == list(decisions.GROUPS), shown
    labels = [item["label"] for item in catalog]
    assert len(set(labels)) == len(labels), "two settings share a label"
    for item in catalog:
        assert item["label"] and item["decides"], item
        assert item["group"] in decisions.GROUPS, item
        assert item["edited_as"] in set(price_book.EDITED_AS.values()), item


def test_a_setting_is_shown_as_a_multiple_exactly_when_its_unit_says_10000_is_1x():
    # The unit is what the billing snapshot says too, so the page and the
    # snapshot cannot describe the same number differently.
    import price_book

    for item in price_book.settings_catalog():
        multiple = item["edited_as"] in {"multiple", "multiple_table"}
        assert multiple == ("10000 is 1x" in item["unit"]), item["setting"]


def test_every_unit_in_the_registry_has_an_editor_and_every_group_is_used():
    import decisions
    import price_book

    assert {d.unit for d in decisions.DECISIONS} == set(price_book.EDITED_AS)
    assert set(decisions.SHOWN_AS) == {d.setting for d in decisions.DECISIONS}
    assert {group for _label, group in decisions.SHOWN_AS.values()} == set(decisions.GROUPS)


def test_a_rule_between_two_settings_is_shown_with_both(client):
    import price_book

    catalog = {item["setting"]: item for item in _config(client)["catalog"]}
    for rule in price_book.RULES:
        for setting in rule.settings:
            assert rule.to_dict() in catalog[setting]["rules"], (setting, rule.says)


def _column_most(setting: str) -> int:
    """The largest number the setting's column holds (the catalog's ``column``)."""
    import price_book

    return (
        price_book._BIGINT_MAX
        if setting in price_book._BIGINT_SETTINGS
        else price_book._INTEGER_MAX
    )


def test_each_setting_names_the_column_type_the_database_holds_it_in(client):
    """The page tells a column's own limit from a business limit by this type."""
    import psycopg
    import price_book

    columns = {
        "multipliers_bp": [f"{tier}_multiplier_bp" for tier in price_book.TIERS],
        "take_ladder_bp": ["take_ladder_json"],
    }
    with psycopg.connect(_dsn()) as conn:
        types = dict(
            conn.execute(
                "SELECT column_name, data_type FROM information_schema.columns"
                " WHERE table_name = 'pricing_configs'"
            ).fetchall()
        )
    for item in _config(client)["catalog"]:
        setting = item["setting"]
        held = {types[name] for name in columns.get(setting, [setting])}
        expected = held.pop() if len(held) == 1 and held <= {"integer", "bigint"} else None
        assert item["column"] == expected, (setting, item["column"], types)
        if expected is not None:
            assert _column_most(setting) == (
                price_book._BIGINT_MAX if expected == "bigint" else price_book._INTEGER_MAX
            ), setting


def _just_outside(rule: dict, ranged: list[dict], setting: str) -> list[int]:
    """Values just outside ``rule`` and inside the setting's other ranges.

    A bound at a column's limit is left out: past it the value is refused as
    out of the column's range before any rule is read.
    """
    least = max((r["least"] for r in ranged if r["least"] is not None), default=None)
    most = min((r["most"] for r in ranged if r["most"] is not None), default=None)
    values = []
    if rule["least"] is not None:
        values.append(rule["least"] - 1)
    if rule["most"] is not None and rule["most"] < _column_most(setting):
        values.append(rule["most"] + 1)
    if rule["step"] is not None and rule["step"] > 1:
        start = max(least if least is not None else 0, rule["step"])
        multiple = -(-start // rule["step"]) * rule["step"]
        if most is None or multiple + 1 <= most:
            values.append(multiple + 1)
    return values


def test_each_range_the_page_shows_is_refused_just_outside_it_in_its_own_words(client):
    config = _config(client)
    in_force = config["in_force"]
    checked = []
    for item in config["catalog"]:
        setting = item["setting"]
        for rule in item["rules"]:
            if rule["check"]:
                continue
            ranged = [r for r in item["rules"] if not r["check"] and r["entry"] == rule["entry"]]
            for value in _just_outside(rule, ranged, setting):
                change = (
                    value if rule["entry"] is None else {**in_force[setting], rule["entry"]: value}
                )
                response = client.post(
                    "/api/admin/price-book/configs",
                    json={"changes": {setting: change}, "reason": "just outside"},
                    headers=ADMIN,
                )
                assert response.status_code == 422, (setting, value, response.text)
                assert response.json()["error"]["message"] == rule["says"], (setting, value)
                checked.append((setting, rule["entry"], value))
    # Every ranged setting, and every level of the take, was tried.
    assert len(checked) >= 40, checked
    assert {entry for _s, entry, _v in checked if entry} == {
        "operator",
        "veteran",
        "elite",
        "zenith",
    }


def test_the_settings_and_their_limits_are_for_admins_only(client, monkeypatch):
    from routes import _deps

    # The suite relaxes authentication (tests/conftest.py); production requires it.
    monkeypatch.setattr(_deps, "AUTH_REQUIRED", True)
    assert client.get("/api/admin/price-book/config").status_code == 401
    assert client.get("/api/admin/price-book/config", headers=ADMIN).status_code == 200


# ── The rules are complete ────────────────────────────────────────────

#: The settings with no range rule, and what guards them instead. Every other
#: setting is a number, and a number with no range would take any value the
#: column holds: a new one fails here until it has one.
NO_RANGE = {
    "publish_local_time": "a time of day (price_book._coerce)",
    "publish_time_zone": "a zone the zone database knows (price_book._coerce)",
    "take_ladder_on": "on or off",
    "multipliers_bp": "above 0 and rising with the tier: a check on the four together",
}


def test_every_rule_names_settings_and_entries_that_exist():
    import price_book
    from take_terms import LEVELS

    entries = {"take_ladder_bp": set(LEVELS), "multipliers_bp": set(price_book.TIERS)}
    for rule in price_book.RULES:
        assert set(rule.settings) <= set(price_book.CONFIG_FIELDS), rule.says
        if rule.entry is not None:
            assert rule.entry in entries[rule.settings[0]], rule.says


def test_every_number_has_a_range():
    import price_book

    ranged = {rule.settings[0] for rule in price_book.RULES if rule.holds is None}
    assert set(price_book.CONFIG_FIELDS) - ranged == set(NO_RANGE)
    from take_terms import LEVELS

    levels = {r.entry for r in price_book.RULES if r.settings == ("take_ladder_bp",) and r.entry}
    assert levels == set(LEVELS), "a ladder level with no range"


# ── The database agrees with every rule ───────────────────────────────

#: For each check (a rule that is code, not a range), changes on both sides of
#: it, so the database is tried on what the page can only describe in words.
CHECK_CASES = {
    "publish_time_zone names a time zone": (("publish_time_zone", ""),),
    "quiet_below_bp is below busy_above_bp, which is at most 10000": (
        ("quiet_below_bp", "busy_above_bp"),
        ("quiet_below_bp", "busy_above_bp-1"),
    ),
    "the tier multipliers are above 0 and rise with the tier": (
        ("multipliers_bp", {"community": 0}),
        ("multipliers_bp", {"community": "standard"}),
        ("multipliers_bp", {"pro": "secure"}),
        ("multipliers_bp", {"pro": "secure-1"}),
    ),
    "the ladder names a take for exactly operator, veteran, elite, zenith": (
        ("take_ladder_bp", {"zenith": None}),
    ),
    "zero_balance_second_email_s is whole days above 0 and before the hold ends": (
        ("zero_balance_second_email_s", "zero_balance_hold_s"),
        ("zero_balance_second_email_s", "zero_balance_hold_s-86400"),
    ),
}
#: Checks the column's type already holds: psycopg cannot send "yes" to a boolean.
TYPE_CHECKS = {"the ladder switch is on or off"}


def _level_cases(base: dict) -> list[tuple[str, dict]]:
    """For each level above operator: equal to the level below (taken), one above it (refused)."""
    from take_terms import LEVELS

    cases = []
    for below, level in zip(LEVELS, LEVELS[1:]):
        for value in (base["take_ladder_bp"][below], base["take_ladder_bp"][below] + 1):
            cases.append(("take_ladder_bp", {**base["take_ladder_bp"], level: value}))
    return cases


def _resolve(base: dict, setting: str, spec) -> object:
    """A case's value: a literal; ``"name"`` or ``"name-N"``, another setting's
    value (or a sibling entry's, in a table) less N; or a table with entries
    replaced, and removed where None."""
    if isinstance(spec, dict):
        table = dict(base[setting])
        for key, value in spec.items():
            if value is None:
                del table[key]
            else:
                table[key] = _resolve(table, key, value)
        return table
    if isinstance(spec, str):
        name, _, less = spec.partition("-")
        if name in base:
            return base[name] - int(less or 0)
    return spec


def _verdicts(conn, base_settings, setting: str, value) -> tuple[bool, bool]:
    """(the code takes it, the database takes it), for ``value`` over the newest config."""
    from dataclasses import replace

    import psycopg
    import price_book

    try:
        price_book.candidate_settings(base_settings, {setting: value})
        code = True
    except price_book.PriceBookError:
        code = False
    try:
        held = price_book._coerce(setting, value)
    except price_book.PriceBookError:
        held = (
            value  # refused before any rule (a zone that is not one): the database is still tried
        )
    unchecked = replace(base_settings, config_version=0, **{setting: held})
    placeholders = ", ".join(["%s"] * (len(price_book._settings_values(unchecked)) + 2))
    try:
        with conn.transaction():  # a savepoint: each try leaves nothing behind
            conn.execute(
                f"INSERT INTO pricing_configs ({price_book._INSERT_COLUMNS}) VALUES ({placeholders})",
                (*price_book._settings_values(unchecked), "parity", "parity"),
            )
            raise _Undo
    except _Undo:
        database = True
    except (psycopg.errors.CheckViolation, psycopg.errors.NumericValueOutOfRange):
        database = False
    return code, database


class _Undo(Exception):
    """Rolls a savepoint back after a row the database took."""


def test_the_database_takes_and_refuses_what_the_rules_do_at_every_limit_the_page_shows(client):
    import psycopg
    import price_book

    catalog = _config(client)["catalog"]
    level_checks = {r.says for r in price_book.RULES if r.holds and "the level below" in r.says}
    checks = {rule.says for rule in price_book.RULES if rule.holds is not None}
    assert checks == set(CHECK_CASES) | TYPE_CHECKS | level_checks, "a check with no case"
    disagree, decided, tried = [], set(), 0
    with psycopg.connect(_dsn()) as conn:
        try:
            base_settings = price_book.settings_for_next_publish(conn)
            base = price_book.settings_view(base_settings)
            cases: list[tuple[str, object]] = []
            for item in catalog:
                setting = item["setting"]
                for rule in item["rules"]:
                    if rule["check"]:
                        continue
                    ranged = [
                        r for r in item["rules"] if not r["check"] and r["entry"] == rule["entry"]
                    ]
                    bounds = [rule[b] for b in ("least", "most") if rule[b] is not None]
                    for value in [
                        *_just_outside(rule, ranged, setting),
                        *(b for b in bounds if b < _column_most(setting)),
                    ]:
                        entry = rule["entry"]
                        cases.append(
                            (setting, value if entry is None else {**base[setting], entry: value})
                        )
            for pairs in CHECK_CASES.values():
                cases.extend((setting, _resolve(base, setting, spec)) for setting, spec in pairs)
            cases.extend(_level_cases(base))
            for setting, value in cases:
                code, database = _verdicts(conn, base_settings, setting, value)
                decided.add(code)
                tried += 1
                if code != database:
                    disagree.append(f"{setting}={value!r}: code {code}, database {database}")
        finally:
            conn.rollback()
    assert not disagree, "\n".join(disagree)
    assert decided == {True, False}, "the cases were all taken or all refused"
    assert tried >= 80, tried


def _dsn() -> str:
    return os.environ.get("XCELSIOR_POSTGRES_DSN") or os.environ["DATABASE_URL"]


# ── The page reads the fields the server sends ────────────────────────

FRONTEND_TYPES = (
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    + "/api/frontend/src/lib/pricing-settings.ts"
)


def _ts_fields(source: str, interface: str) -> set[str]:

    body = re.search(rf"export interface {interface} \{{(.*?)\n\}}", source, re.S)
    assert body, f"{interface} is not in {FRONTEND_TYPES}"
    return set(re.findall(r"^\s{2}(\w+)\??:", body.group(1), re.M))


def test_the_page_names_every_editor_and_field_the_server_sends(client):

    import price_book

    source = open(FRONTEND_TYPES, encoding="utf-8").read()
    editors = re.search(r"export type SettingEditor =([^;]+);", source)
    assert editors, "SettingEditor is not in the page's types"
    assert set(re.findall(r'"(\w+)"', editors.group(1))) == set(price_book.EDITED_AS.values())
    item = _config(client)["catalog"][0]
    assert _ts_fields(source, "SettingCatalogItem") == set(item)
    assert _ts_fields(source, "SettingRule") == set(price_book.RULES[0].to_dict())
    history = client.get("/api/admin/price-book/configs?limit=1", headers=ADMIN).json()
    assert _ts_fields(source, "ConfigHistoryEntry") == set(history["configs"][0])


# ── The history ───────────────────────────────────────────────────────


UTC_INSTANT = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


def test_every_time_the_settings_and_a_preview_send_is_utc_ending_in_z(client):
    # One spelling for a moment, so a time is found by its text wherever it is joined.
    view = client.get("/api/admin/price-book/config", headers=ADMIN).json()
    assert UTC_INSTANT.fullmatch(view["next_publish_at"]), view["next_publish_at"]
    take = view["in_force"]["take_rate_bp"]
    changes = {"take_rate_bp": take + 100 if take < 9000 else take - 100}
    response = client.post(
        "/api/admin/price-book/configs", json={"changes": changes, "reason": "times"}, headers=ADMIN
    )
    assert response.status_code == 200, response.text
    preview = response.json()["preview"]
    assert preview["take"]["notice_ends_at"] is not None  # a take change gives hosts notice
    for at in (preview["takes_effect_at"], preview["take"]["notice_ends_at"]):
        assert UTC_INSTANT.fullmatch(at), at


def test_a_time_with_no_zone_is_refused_rather_than_read_as_local():
    from datetime import datetime, timedelta, timezone

    import price_book

    toronto = timezone(timedelta(hours=-5))
    assert price_book.utc_instant(datetime(2026, 12, 22, 12, 1, 55, 535219, toronto)) == (
        "2026-12-22T17:01:55Z"
    )
    with pytest.raises(ValueError, match="no time zone"):
        price_book.utc_instant(datetime(2026, 12, 22, 12, 1, 55))


def _save(client, changes: dict, reason: str) -> dict:
    preview = client.post(
        "/api/admin/price-book/configs", json={"changes": changes, "reason": reason}, headers=ADMIN
    )
    assert preview.status_code == 200, preview.text
    saved = client.post(
        "/api/admin/price-book/configs",
        json={
            "changes": changes,
            "reason": reason,
            "confirm": True,
            "based_on": preview.json()["preview"]["based_on"],
        },
        headers=ADMIN,
    )
    assert saved.status_code == 200, saved.text
    return saved.json()


def test_the_history_lists_who_saved_each_config_when_why_and_what_it_changed(client):
    from tests._db_helpers import config_back_to, newest_test_config

    before = newest_test_config()
    hours = before["failure_credit_hours"]
    try:
        one = _save(client, {"failure_credit_hours": hours + 1}, "the history, one")
        two = _save(client, {"failure_credit_hours": hours + 2}, "the history, two")
        response = client.get("/api/admin/price-book/configs?limit=3", headers=ADMIN)
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "private, no-store"
        configs = response.json()["configs"]
        assert len(configs) == 3
        newest, older = configs[0], configs[1]
        assert (newest["config_version"], older["config_version"]) == (
            two["config_version"],
            one["config_version"],
        )
        assert (newest["reason"], older["reason"]) == ("the history, two", "the history, one")
        assert newest["changed"] == {
            "failure_credit_hours": {"before": hours + 1, "after": hours + 2}
        }
        assert older["changed"] == {"failure_credit_hours": {"before": hours, "after": hours + 1}}
        assert newest["created_by"] and newest["created_at"] >= older["created_at"]
        for saved in configs:  # UTC, ISO-8601, to the second, ending in Z
            assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", saved["created_at"]), saved
        for saved in (newest, older):
            assert saved["newer_than_in_force"] and not saved["in_force"] and not saved["published"]
    finally:
        config_back_to(before, reason="the history demo")
    back = client.get("/api/admin/price-book/configs?limit=3", headers=ADMIN).json()["configs"]
    assert back[0]["in_force"] and back[0]["published"] and not back[0]["newer_than_in_force"]
    # Saved and replaced before a publish: never in force.
    assert [c["published"] for c in back[1:]] == [False, False]


def test_tiers_and_ladder_levels_are_sent_lowest_first_as_the_database_reads_them(client):
    # The ladder is kept in a JSON column, which hands its keys back shortest first
    # (elite, zenith, veteran, operator). The page shows them in the order sent.
    import price_book
    from take_terms import LEVELS

    config = client.get("/api/admin/price-book/config", headers=ADMIN).json()["in_force"]
    assert list(config["take_ladder_bp"]) == list(LEVELS)
    assert list(config["multipliers_bp"]) == list(price_book.TIERS)
    for entry in client.get("/api/admin/price-book/configs?limit=5", headers=ADMIN).json()[
        "configs"
    ]:
        for name, values in (entry["changed"] or {}).items():
            if name == "take_ladder_bp":
                assert list(values["before"]) == list(values["after"]) == list(LEVELS)


@pytest.mark.parametrize("limit", ["0", "101", "ten"])
def test_a_history_read_is_one_to_a_hundred_configs(client, limit):
    response = client.get(f"/api/admin/price-book/configs?limit={limit}", headers=ADMIN)
    assert response.status_code == 422, response.text


def test_the_history_is_for_admins_only(client, monkeypatch):
    from routes import _deps

    monkeypatch.setattr(_deps, "AUTH_REQUIRED", True)
    assert client.get("/api/admin/price-book/configs").status_code == 401


# ── The page's tests read what the server sends ───────────────────────

FIXTURE = (
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    + "/api/frontend/src/__tests__/fixtures/billing-settings.json"
)


def test_the_page_tests_read_the_catalog_the_code_sends_and_a_config_it_takes():
    import json

    import price_book
    from db import pg_transaction

    with open(FIXTURE, encoding="utf-8") as handle:
        fixture = json.load(handle)
    rerun = "rerun python3 api/scripts/write_settings_page_fixture.py against the test database"
    assert fixture["catalog"] == price_book.settings_catalog(), rerun
    config = {k: v for k, v in fixture["config"].items() if k != "config_version"}
    assert set(config) == set(price_book.CONFIG_FIELDS), rerun
    with pg_transaction() as conn:
        base = price_book.settings_for_next_publish(conn)
        preview = price_book.preview_config(conn, fixture["previewed"])
        history = price_book.config_history(conn, limit=1)
    price_book.candidate_settings(base, config)  # the code takes every value in it
    # The preview and the history are a database's, so their values vary; their shape may not.
    assert set(fixture["preview"]) == set(preview), rerun
    assert set(fixture["preview"]["settings"]) == set(fixture["previewed"]), rerun
    assert fixture["history"] and all(set(e) == set(history[0]) for e in fixture["history"]), rerun
    source = open(FRONTEND_TYPES, encoding="utf-8").read()
    assert _ts_fields(source, "ConfigPreview") == set(preview)


def test_the_page_knows_an_integer_columns_limit_as_the_server_does():

    import price_book

    source = open(FRONTEND_TYPES, encoding="utf-8").read()
    found = re.search(r"export const INTEGER_COLUMN_MAX = 2 \*\* 31 - 1;", source)
    assert found and 2**31 - 1 == price_book._INTEGER_MAX
