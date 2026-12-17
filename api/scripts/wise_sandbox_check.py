#!/usr/bin/env python3
"""Run the Wise payout rail's own Wise calls against the Wise sandbox.

The test suite fakes Wise at the HTTP layer, so it proves the rail's logic but
not that Wise still answers the way the fake does. This script makes the real
calls, with the rail's own client (``wise_payouts.WiseClient``), in the order a
payout makes them:

1. the profile the token belongs to
2. the bank-detail form for EUR, GBP and USD, in English and in French
3. the form again after an answer that changes it
4. a bank recipient: refused with a bad IBAN (Wise's field errors), then
   created and read back with Wise's hash
5. a quote and a transfer to that recipient, as a payout makes them
6. the CAD balance topped up by Wise's simulator, and the transfer paid from it
7. the transfer moved through Wise's simulated states to ``outgoing_payment_sent``
8. the recipient deactivated again

It refuses to run unless ``XCELSIOR_WISE_ENV`` is ``sandbox``. The token is
read from the environment or from ``--env-file`` and is never printed. A file
inside this repository is read only when git ignores it, as it does
``.env.test``. Sandbox money is not real; nothing here touches the database.

    .venv/bin/python api/scripts/wise_sandbox_check.py --env-file .env.test

``.env.test`` holds the sandbox account as ``WISE_SANDBOX_API_TOKEN`` and
``WISE_SANDBOX_PROFILE_ID``: names the app never reads, because the test suite
loads that file and must not reach Wise. Those two imply the sandbox. A file
outside the repository may instead hold ``XCELSIOR_WISE_ENV=sandbox``,
``XCELSIOR_WISE_API_TOKEN=…`` and ``XCELSIOR_WISE_PROFILE_ID=…``. Without a
profile id the script lists the token's profiles and stops.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "billing"))

import httpx  # noqa: E402

import wise_payouts as wise  # noqa: E402
from money import CURRENCY  # noqa: E402

#: Wise's documented example IBAN, valid by checksum.
SANDBOX_IBAN = "DE89370400440532013000"
#: Wrong checksum: Wise must refuse it and name the field.
BAD_IBAN = "DE89370400440532013001"
SAMPLE_DETAILS = {
    "legalType": "PRIVATE",
    "IBAN": SANDBOX_IBAN,
    "address.country": "DE",
    "address.city": "Berlin",
    "address.postCode": "10115",
    "address.firstLine": "Unter den Linden 1",
}
HOLDER = "Sandbox Provider"
TRANSFER_CAD = "25.00"
TOP_UP_CAD = 100


class Report:
    def __init__(self) -> None:
        self.failed = 0

    def ok(self, step: str, said: str) -> None:
        print(f"ok    {step}: {said}")

    def note(self, step: str, said: str) -> None:
        print(f"note  {step}: {said}")

    def fail(self, step: str, said: str) -> None:
        self.failed += 1
        print(f"FAIL  {step}: {said}")


#: The sandbox account in ``.env.test``, under names the app never reads.
SANDBOX_KEYS = {
    "WISE_SANDBOX_API_TOKEN": "XCELSIOR_WISE_API_TOKEN",
    "WISE_SANDBOX_PROFILE_ID": "XCELSIOR_WISE_PROFILE_ID",
}


def git_ignores(path: Path) -> bool:
    """True when git ignores ``path`` and does not track it, so it cannot be committed."""
    relative = str(path.relative_to(ROOT))
    git = ["git", "-C", str(ROOT)]
    tracked = subprocess.run(
        [*git, "ls-files", "--error-unmatch", "--", relative], capture_output=True
    )
    ignored = subprocess.run([*git, "check-ignore", "-q", "--", relative], capture_output=True)
    return tracked.returncode != 0 and ignored.returncode == 0


def load_env_file(path: Path) -> None:
    resolved = path.expanduser().resolve()
    if resolved.is_relative_to(ROOT) and not git_ignores(resolved):
        raise SystemExit(
            f"{path} is inside the repository and git would commit it; "
            "keep the sandbox token in an ignored file such as .env.test"
        )
    values = {}
    for line in resolved.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep:
            values[key] = value.strip().strip('"').strip("'")
    sandbox = {SANDBOX_KEYS[k]: v for k, v in values.items() if k in SANDBOX_KEYS and v}
    if sandbox:
        os.environ.update(sandbox, XCELSIOR_WISE_ENV="sandbox")
        return
    for key, value in values.items():
        if key.startswith("XCELSIOR_WISE_"):
            os.environ[key] = value


def list_profiles(transport: httpx.BaseTransport | None = None) -> int:
    token = os.environ.get("XCELSIOR_WISE_API_TOKEN", "").strip()
    with httpx.Client(
        base_url=wise._API_BASE["sandbox"],
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        timeout=20,
        transport=transport,
    ) as http:
        resp = http.get("/v2/profiles")
    if resp.status_code != 200:
        print(f"Wise answered {resp.status_code} to GET /v2/profiles; check the token")
        return 1
    profiles = resp.json()
    if not profiles:
        # A new sandbox login has no profile until its onboarding is finished.
        print(
            "This sandbox account has no profile yet. Sign in at wise-sandbox.com, finish"
            " Your account > Personal details > Complete your account, then run this again."
        )
        return 2
    print("Set WISE_SANDBOX_PROFILE_ID in .env.test to one of this token's profiles:")
    for profile in profiles:
        name = (profile.get("businessName") or profile.get("fullName") or "").strip()
        print(f"  {profile.get('id')}  {profile.get('type')}  {name}")
    if not any(str(p.get("type", "")).upper() == "BUSINESS" for p in profiles):
        # Production pays from a business profile; the sandbox's own form for one fails.
        print(
            "None is a business profile, which is what production pays from. Create one as"
            " step 4 of the Sandbox section in api/docs/WISE_PAYOUTS_RUNBOOK.md says."
        )
    return 2


def field_names(form: dict) -> list[str]:
    return [g["name"] for t in form["types"] for f in t["fields"] for g in f["group"]]


def check_requirements(report: Report, client: wise.WiseClient) -> None:
    for currency in ("EUR", "GBP", "USD"):
        step = f"requirements {currency}"
        try:
            english = wise.bank_requirements(currency=currency, language="en", client=client)
            french = wise.bank_requirements(currency=currency, language="fr", client=client)
        except wise.WiseError as exc:
            report.fail(step, str(exc))
            continue
        types = [t["type"] for t in english["types"]]
        if not types:
            report.fail(step, "Wise offered no bank account type")
            continue
        report.ok(step, f"types {types}, {len(field_names(english))} fields")
        if field_names(french) != field_names(english):
            report.ok(f"{step} in French", f"field names such as {field_names(french)[:3]}")
        else:
            report.note(
                f"{step} in French", "Wise answered in English; the form shows Wise's English names"
            )
    try:
        refreshed = wise.bank_requirements(
            currency="EUR",
            recipient_type="iban",
            holder_name=HOLDER,
            details={"legalType": "BUSINESS", "address.country": "US"},
            client=client,
        )
        keys = [g["key"] for t in refreshed["types"] for f in t["fields"] for g in f["group"]]
        report.ok("requirements refreshed", f"{len(keys)} fields for a US business")
    except wise.WiseError as exc:
        report.fail("requirements refreshed", str(exc))


def create_recipient(report: Report, client: wise.WiseClient) -> int | None:
    form = wise.bank_requirements(currency="EUR", client=client)
    iban = next((t for t in form["types"] if t["type"] == "iban"), None)
    if iban is None:
        report.fail("recipient", "Wise's EUR form has no iban type")
        return None
    fields = [g for f in iban["fields"] for g in f["group"]]
    details = {
        g["key"]: SAMPLE_DETAILS[g["key"]]
        for g in fields
        if g["key"] in SAMPLE_DETAILS and g["key"] != "accountHolderName"
    }
    missing = [g["key"] for g in fields if g["required"] and g["key"] not in SAMPLE_DETAILS]
    missing = [k for k in missing if k != "accountHolderName"]
    if missing:
        report.note("recipient", f"Wise also asks for {missing}; the check has no sample for them")

    try:
        client.create_bank_recipient(
            currency="EUR",
            recipient_type="iban",
            holder_name=HOLDER,
            details=wise._nest_details({**details, "IBAN": BAD_IBAN}),
            language="fr",
        )
        report.fail("bad IBAN refused", "Wise accepted an IBAN with a wrong checksum")
    except wise.WiseAPIError as exc:
        paths = [e.get("path") for e in exc.field_errors]
        if exc.field_errors:
            first = exc.field_errors[0]
            report.ok(
                "bad IBAN refused", f"{exc.http_status}, fields {paths}: {first.get('message')!r}"
            )
        else:
            report.fail("bad IBAN refused", f"{exc.http_status} without field errors: {exc}")

    try:
        created = client.create_bank_recipient(
            currency="EUR",
            recipient_type="iban",
            holder_name=HOLDER,
            details=wise._nest_details(details),
        )
        recipient_id = int(created["id"])
        read = client.get_recipient(recipient_id)
    except (wise.WiseError, KeyError, TypeError, ValueError) as exc:
        report.fail("recipient", str(exc))
        return None
    if not read.get("hash"):
        report.fail("recipient read back", "GET /v2/accounts has no hash; destinations cannot bind")
    else:
        summary = read.get("longAccountSummary") or read.get("accountSummary")
        report.ok("recipient", f"id {recipient_id}, summary {summary!r}, hash present")
    return recipient_id


def cad_balance(client: wise.WiseClient) -> dict | None:
    for balance in client.balances():
        amount = balance.get("amount") or {}
        if str(amount.get("currency") or balance.get("currency")).upper() == CURRENCY:
            return balance
    return None


def pay(report: Report, client: wise.WiseClient, recipient_id: int) -> None:
    try:
        quote = client.create_quote(
            source_currency=CURRENCY,
            target_currency="EUR",
            source_amount=TRANSFER_CAD,
            recipient_id=recipient_id,
        )
        option = next(
            (o for o in quote.get("paymentOptions", []) if o.get("payIn") == "BALANCE"), {}
        )
        fee = (option.get("fee") or {}).get("total")
        report.ok(
            "quote", f"{TRANSFER_CAD} {CURRENCY} -> {option.get('targetAmount')} EUR, fee {fee}"
        )
        transfer = client.create_transfer(
            recipient_id=recipient_id,
            quote_id=quote["id"],
            customer_transaction_id=str(uuid.uuid4()),
            reference="XCL-SANDBOX",
        )
        transfer_id = int(transfer["id"])
        report.ok("transfer", f"id {transfer_id}, status {transfer.get('status')}")
    except (wise.WiseError, KeyError, TypeError, ValueError) as exc:
        report.fail("quote and transfer", str(exc))
        return

    try:
        balance = cad_balance(client)
        if balance is None:
            balance = client._call(
                "POST",
                f"/v4/profiles/{client.profile}/balances",
                json_body={"currency": CURRENCY, "type": "STANDARD"},
                headers={"X-idempotence-uuid": str(uuid.uuid4())},
            )
            report.note("balance", f"opened a {CURRENCY} balance in the sandbox")
        client._call(
            "POST",
            "/v1/simulation/balance/topup",
            json_body={
                "profileId": client.profile,
                "balanceId": balance["id"],
                "currency": CURRENCY,
                "amount": TOP_UP_CAD,
            },
        )
        report.ok("balance", f"simulated top-up of {TOP_UP_CAD} {CURRENCY}")
    except (wise.WiseError, KeyError, TypeError) as exc:
        report.fail("balance", str(exc))

    try:
        paid = client.fund_from_balance(transfer_id)
        report.ok("funded from balance", f"{paid.get('type')} {paid.get('status')}")
    except wise.WiseError as exc:
        report.fail(
            "funded from balance",
            f"{exc} (a profile that needs strong customer authentication cannot fund by API; "
            "production funding is manual by default)",
        )
        try:
            client.cancel_transfer(transfer_id)
            report.note("transfer", f"{transfer_id} cancelled, as it was not funded")
        except wise.WiseError as cancel_exc:
            report.fail("transfer cancel", str(cancel_exc))
        return

    for state in ("processing", "funds_converted", "outgoing_payment_sent"):
        try:
            client._call("GET", f"/v1/simulation/transfers/{transfer_id}/{state}")
            seen = client.get_transfer(transfer_id).get("status")
        except wise.WiseError as exc:
            report.fail(f"simulated {state}", str(exc))
            return
        if seen == state:
            report.ok(f"simulated {state}", "Wise reports it")
        else:
            report.fail(f"simulated {state}", f"Wise reports {seen!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--env-file", type=Path, help="KEY=VALUE file: .env.test, or one outside the repository"
    )
    args = parser.parse_args(argv)
    if args.env_file:
        load_env_file(args.env_file)

    if wise.wise_env() != "sandbox":
        print("Refusing: XCELSIOR_WISE_ENV is not sandbox. This check creates transfers.")
        return 1
    if not os.environ.get("XCELSIOR_WISE_API_TOKEN", "").strip():
        print(
            "No sandbox token: set WISE_SANDBOX_API_TOKEN in .env.test and pass --env-file .env.test."
        )
        return 1
    if not os.environ.get("XCELSIOR_WISE_PROFILE_ID", "").strip().isdigit():
        return list_profiles()

    report = Report()
    client = wise.WiseClient()
    try:
        check_requirements(report, client)
        recipient_id = create_recipient(report, client)
        if recipient_id is not None:
            pay(report, client, recipient_id)
            try:
                client.deactivate_recipient(recipient_id)
                report.ok("recipient deactivated", str(recipient_id))
            except wise.WiseError as exc:
                report.fail("recipient deactivated", str(exc))
    finally:
        client.close()
    print(f"\n{report.failed} step(s) failed" if report.failed else "\nevery step passed")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
