"""The synthetic sweeps cover every page and GET route, and accept no hole as normal.

The sweeps (api/synthetic/checks/exposure, api, pages, dashboard) read their
lists from api/synthetic/manifest/, generated from the code by
api/scripts/generate_synthetic_manifest.py, and judge each answer against what
production answered when it was learned (manifest/expected-status.json).

Two ways that could let something slip by, both held here:

* the manifest goes stale, so a new page or route is never swept;
* a learn run records a hole as the expected answer (a stranger reading a
  guarded route, a customer reading another tenant's record, an admin route
  answering a customer), after which the sweep would defend the hole. Every
  such answer must be named below with the reason it is intended.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "api" / "synthetic" / "manifest"
GENERATOR = ROOT / "api" / "scripts" / "generate_synthetic_manifest.py"

ROUTES = {r["path"]: r for r in json.loads((MANIFEST / "routes.json").read_text())["routes"]}
EXPECTED = json.loads((MANIFEST / "expected-status.json").read_text())

#: Guarded routes (their guard is not "none") that answer a stranger, on purpose.
STRANGER_MAY_READ = {
    "GET /api/auth/me": "the session probe every page makes; a stranger gets {user: null}",
    "GET /api/auth/username/check": (
        "the sign-up form checks a handle before the account exists; rate-limited "
        "per address, and handles are public at /@handle (2026-12-09)"
    ),
    "GET /api/status": "the public status report; signing in only adds detail",
    "GET /api/v2/gpu/available": "the public GPU inventory the marketing pages show",
    "GET /api/v2/serverless/enabled": "whether the serverless catalog is on (a public path)",
}

#: Routes with an id in the path that answer a customer for an id that is not
#: theirs (the sweep sends one that belongs to nobody), on purpose.
ANY_CUSTOMER_MAY_READ = {
    "GET /api/reputation/{entity_id}": "a host's or user's reputation score, shown in the marketplace",
    "GET /api/sla/{host_id}": "a host's SLA record, shown to customers choosing a host",
    "GET /api/sla/violations/{host_id}": "a host's SLA violations, shown beside its SLA record",
    "GET /api/verify/{host_id}/status": "one host's verification status, for any signed-in user (its docstring)",
}


def _open(status) -> bool:
    return any(200 <= s < 400 for s in (status if isinstance(status, list) else [status]))


def _route(key: str) -> dict:
    return ROUTES[key.split(" ", 1)[1].split("#", 1)[0]]


def test_the_checked_in_manifest_matches_the_code():
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        "api/synthetic/manifest is stale (or the generator failed): run "
        "`python api/scripts/generate_synthetic_manifest.py` and commit it.\n"
        + result.stderr[-800:]
    )


def test_every_learned_answer_is_for_a_route_that_exists():
    stale = [
        key
        for persona in ("anon", "customer")
        for key in EXPECTED[persona]
        if key.split(" ", 1)[1].split("#", 1)[0] not in ROUTES
    ]
    assert stale == [], "learned answers for routes that are gone; remove them"


def test_no_learned_answer_lets_a_stranger_into_a_guarded_route():
    let_in = [
        key
        for key, status in EXPECTED["anon"].items()
        if _open(status) and _route(key)["kind"] != "public" and key not in STRANGER_MAY_READ
    ]
    assert let_in == [], "a stranger reads these guarded routes; review each, then list it here"


def test_no_learned_answer_lets_a_customer_into_an_admin_route_or_another_tenants_record():
    admin = [
        key
        for key, status in EXPECTED["customer"].items()
        if _open(status) and _route(key)["kind"] in ("admin", "machine")
    ]
    assert admin == [], "an admin or machine route may never answer a customer"
    foreign = [
        key
        for key, status in EXPECTED["customer"].items()
        if _open(status)
        and _route(key)["params"]
        and not key.endswith("#own")
        and _route(key)["kind"] != "public"
        and key not in ANY_CUSTOMER_MAY_READ
    ]
    assert foreign == [], "these answer a customer for an id that is not theirs; review each"


def test_the_privacy_records_found_open_on_2026_12_06_are_expected_closed():
    # Found by the first exposure sweep: any account read any account's consent
    # records and any organisation's privacy configuration. Fixed in
    # api/routes/privacy.py; production answers 200 until that is deployed,
    # and the sweep reports it every run until then.
    for key in ("GET /api/privacy/consent/{entity_id}", "GET /api/privacy/config/{org_id}"):
        assert EXPECTED["customer"][key] == 403


def test_the_reviewed_lists_name_only_routes_that_exist():
    for key in (*STRANGER_MAY_READ, *ANY_CUSTOMER_MAY_READ):
        assert key.split(" ", 1)[1] in ROUTES, key
