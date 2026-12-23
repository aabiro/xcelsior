"""Contract B: one versioned, read-only description of billing as it is in force.

The arbiter, the forecast and every packet read billing from a snapshot of
this shape instead of from the code or the database, so they all describe the
same billing and say which. A snapshot holds:

* ``schema_version``: the shape, :data:`SCHEMA_VERSION`. A reader refuses any
  other (:func:`load_billing_snapshot`); a new shape is a new version and a new
  file beside ``contracts/billing-snapshot/v1.schema.json``.
* ``generated_at``, and the ``config_version`` and ``book_version`` it was read
  from: the live book and the config it was published with
  (``price_book.in_force``), else, before any book is live, the config the next
  publish takes and no book.
* ``currency`` and every billing setting ``billing/decisions.py`` registers,
  with its unit, what it decides, and what it depends on (``knobs``).
* every row of the live book, all four tiers (``price_rows``).
* what is live (``sellable``), read from code and the config: the pricing modes
  a launch may name (``control_plane.contracts.LAUNCH_PRICING_MODES``), the book
  tier a launch is priced from (``rate_quote.RATE_TIER``), and each on-or-off
  setting another setting applies only while it is on. Every mode, tier and
  switch that is not live is listed with why (``unbuilt``, ``retired`` or
  ``off``), so nothing reading a snapshot describes it as live.

Money is integer micros and rates are per GPU-hour; the contract has no float
anywhere. A snapshot describes one book: the config and the rows are read in
one repeatable-read transaction, and a book's rows and its config never change
once written (``price_rows`` and ``pricing_configs`` are append-only).

A snapshot is a generated billing export: it never goes in the repository, and
the writers here refuse a destination inside it. Write one with the admin route
(``GET /api/admin/billing/snapshot``) or the CLI::

    python -m billing.snapshot_contract --out FILE

``contracts/billing-snapshot/v1.schema.json`` is generated from
:class:`BillingSnapshot` (``--schema``); a test fails while the two differ.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr
from pydantic import ValidationError, model_validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
SCHEMA_ID = "https://xcelsior.ca/contracts/billing-snapshot/v1.schema.json"
SCHEMA_FILE = ROOT / "contracts" / "billing-snapshot" / "v1.schema.json"

#: The book's tiers (``price_book.TIERS``; migration 212's ``ck_price_rows_tier``).
Tier = Literal["community", "standard", "pro", "secure"]
TIER_NAMES: tuple[str, ...] = get_args(Tier)
#: The GPU form factors (migration 212's ``ck_gpu_types_form_factor``).
FormFactor = Literal["PCIe", "SXM", "OAM"]
#: Why a feature is not live. ``unbuilt``: not built yet. ``retired``: built
#: once and taken away. ``off``: built, and switched off by a setting.
Status = Literal["live", "unbuilt", "retired", "off"]
NOT_LIVE: tuple[str, ...] = tuple(status for status in get_args(Status) if status != "live")
#: Pricing modes a launch may not name, and why: Queue and Reserved are billing
#: phase 8, not built; Spot was retired by migration 204 (a running job is never
#: preempted). A mode in ``LAUNCH_PRICING_MODES`` is live whatever this says.
PRICING_MODES_NOT_SOLD: dict[str, Literal["unbuilt", "retired"]] = {
    "queue": "unbuilt",
    "reserved": "unbuilt",
    "spot": "retired",
}
_UTC_INSTANT = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$"

# Integers as the database holds them. A row the database accepts, the contract
# accepts, and the reverse (tests/test_the_database_and_the_snapshot_contract_accept_the_same_rows.py).
INT64_MIN, INT64_MAX, INT32_MAX = -(2**63), 2**63 - 1, 2**31 - 1
Int64 = Annotated[StrictInt, Field(ge=INT64_MIN, le=INT64_MAX)]
#: An identity column: generated from 1 upward.
Version = Annotated[StrictInt, Field(ge=1, le=INT64_MAX)]
#: Money in whole cents, as micros (``ck_price_rows_whole_cents``, ``ck_price_rows_topup``).
PositiveCents = Annotated[StrictInt, Field(ge=10_000, le=INT64_MAX, multiple_of=10_000)]
Cents = Annotated[StrictInt, Field(ge=0, le=INT64_MAX, multiple_of=10_000)]
Text = Annotated[StrictStr, Field(min_length=1)]
Name = Annotated[StrictStr, Field(min_length=1, max_length=200)]
Identifier = Annotated[StrictStr, Field(pattern=r"^[a-z][a-z0-9_]{0,99}$")]


class BillingSnapshotError(ValueError):
    """A snapshot that is not a billing snapshot this code reads."""


class _Strict(BaseModel):
    # No coercion, no field the contract does not name, nothing changed after.
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Knob(_Strict):
    """One billing setting in force (``billing/decisions.py``)."""

    setting: Identifier
    #: As its ``pricing_configs`` column holds it: a boolean, an integer of at
    #: most 64 bits, non-empty text, or a table of such integers.
    value: StrictBool | Int64 | Text | dict[Name, Int64]
    unit: Name
    decides: Annotated[StrictStr, Field(min_length=1)]
    #: The on-or-off setting this one applies only while on, or null.
    applies_while: Identifier | None
    #: The on-or-off setting this one applies only while off, or null.
    applies_unless: Identifier | None
    #: True for a table whose keys are tiers, each entry live only with its tier.
    keyed_by_tier: StrictBool


class PriceRow(_Strict):
    """One rate of the live book: a GPU type at a tier, per GPU-hour.

    Each field takes exactly what its ``price_rows`` or ``gpu_types`` column
    takes, so every row the database holds is a valid row here.
    """

    gpu_type_id: Version
    gpu_model: Text
    vram_gb: Annotated[StrictInt, Field(ge=1, le=INT32_MAX)]
    form_factor: FormFactor
    high_frequency: StrictBool
    tier: Tier
    list_rate_micros: PositiveCents
    base_rate_micros: PositiveCents
    payout_topup_micros: Cents
    set_by_hand: StrictBool
    carried_over: StrictBool
    market_ref_micros: Int64 | None
    floor_micros: Int64
    ceiling_micros: Int64 | None
    busy_bp: Annotated[StrictInt, Field(ge=0, le=10_000)] | None

    @model_validator(mode="after")
    def _not_under_its_floor(self) -> PriceRow:
        # ck_price_rows_floor: list_rate_micros >= LEAST(floor, COALESCE(ceiling, floor))
        ceiling = self.floor_micros if self.ceiling_micros is None else self.ceiling_micros
        if self.list_rate_micros < min(self.floor_micros, ceiling):
            raise ValueError("the rate is under both its floor and its ceiling")
        return self


class Feature(_Strict):
    """A pricing mode, a book tier or an on-or-off setting, and whether it is live."""

    name: Identifier
    kind: Literal["pricing_mode", "tier", "switch"]
    live: StrictBool
    status: Status

    @model_validator(mode="after")
    def _status_agrees(self) -> Feature:
        if self.live != (self.status == "live"):
            raise ValueError(f"{self.name}: live and status disagree")
        if self.kind == "switch" and self.status not in ("live", "off"):
            raise ValueError(f"{self.name}: a switch is live or off")
        if self.kind != "switch" and self.status == "off":
            raise ValueError(f"{self.name}: a pricing mode or tier is never off")
        if self.kind == "tier" and self.name not in TIER_NAMES:
            raise ValueError(f"{self.name} is not a tier")
        return self


class Sellable(_Strict):
    """What a customer can buy today, and every mode, tier and switch that is not live."""

    pricing_modes: Annotated[list[Identifier], Field(min_length=1)]
    tiers: Annotated[list[Tier], Field(min_length=1)]
    features: list[Feature]

    @model_validator(mode="after")
    def _lists_agree(self) -> Sellable:
        names = [(f.kind, f.name) for f in self.features]
        if len(names) != len(set(names)):
            raise ValueError("a feature is listed twice")
        for kind, listed in (("pricing_mode", self.pricing_modes), ("tier", self.tiers)):
            live = {f.name for f in self.features if f.kind == kind and f.live}
            if live != set(listed) or len(listed) != len(set(listed)):
                raise ValueError(f"the live {kind}s and the features disagree")
        if {f.name for f in self.features if f.kind == "tier"} != set(TIER_NAMES):
            raise ValueError("every tier is listed as a feature, live or not")
        return self

    def feature(self, kind: str, name: str) -> Feature | None:
        for feature in self.features:
            if feature.kind == kind and feature.name == name:
                return feature
        return None


class BillingSnapshot(_Strict):
    """Billing as it is in force: Contract B, version 1.

    This schema states each field. The rules between fields (each tier listed
    once, a switch agreeing with its knob, a variant under one id, a rate not
    under its floor) are checked by ``billing/snapshot_contract.py``
    (``load_billing_snapshot``); a reader in another language checks them too.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        title="Xcelsior billing snapshot",
        json_schema_extra={"$id": SCHEMA_ID},
    )

    schema_version: Literal[1]
    generated_at: Annotated[StrictStr, Field(pattern=_UTC_INSTANT)]
    config_version: Version
    book_version: Version | None
    currency: Annotated[StrictStr, Field(pattern=r"^[A-Z]{3}$")]
    knobs: Annotated[list[Knob], Field(min_length=1)]
    price_rows: list[PriceRow]
    sellable: Sellable

    @model_validator(mode="after")
    def _consistent(self) -> BillingSnapshot:
        datetime.fromisoformat(self.generated_at.replace("Z", "+00:00"))
        knobs = {knob.setting: knob for knob in self.knobs}
        if len(knobs) != len(self.knobs):
            raise ValueError("a knob is listed twice")
        rows = [(row.gpu_type_id, row.tier) for row in self.price_rows]
        if len(rows) != len(set(rows)):
            raise ValueError("a price row is listed twice")
        variants = {
            row.gpu_type_id: (row.gpu_model, row.vram_gb, row.form_factor, row.high_frequency)
            for row in self.price_rows
        }
        if len(set(variants.values())) != len(variants) or any(
            variants[row.gpu_type_id]
            != (row.gpu_model, row.vram_gb, row.form_factor, row.high_frequency)
            for row in self.price_rows
        ):
            raise ValueError("a GPU variant has two ids, or one id two variants")
        if self.book_version is None and self.price_rows:
            raise ValueError("price rows without the book they belong to")
        for knob in self.knobs:
            if knob.applies_while == knob.setting:
                raise ValueError(f"{knob.setting} applies only while itself is on")
            if knob.applies_unless == knob.setting:
                raise ValueError(f"{knob.setting} applies only while itself is off")
            if knob.applies_while and knob.applies_while == knob.applies_unless:
                raise ValueError(
                    f"{knob.setting} applies only while {knob.applies_while} is on and off"
                )
        switches = {f.name: f for f in self.sellable.features if f.kind == "switch"}
        named = {s for knob in self.knobs for s in (knob.applies_while, knob.applies_unless) if s}
        if set(switches) != named:
            raise ValueError("the switch features are not the settings knobs apply while")
        for name, feature in switches.items():
            switch = knobs.get(name)
            if switch is None or type(switch.value) is not bool:
                raise ValueError(f"{name} is not an on-or-off knob")
            if feature.live != switch.value:
                raise ValueError(f"the {name} feature and its knob disagree")
        for knob in self.knobs:
            if knob.keyed_by_tier and (
                not isinstance(knob.value, dict) or not set(knob.value) <= set(TIER_NAMES)
            ):
                raise ValueError(f"{knob.setting} is keyed by tier, and its keys are not tiers")
        return self

    def knob(self, setting: str) -> Knob:
        for knob in self.knobs:
            if knob.setting == setting:
                return knob
        raise BillingSnapshotError(f"the snapshot has no setting {setting!r}")


# ── Reading ─────────────────────────────────────────────────────────


def _no_repeated_keys(pairs: list[tuple[str, object]]) -> dict:
    repeated = sorted(key for key, count in Counter(key for key, _ in pairs).items() if count > 1)
    if repeated:
        raise BillingSnapshotError(f"a key appears twice in one object: {', '.join(repeated)}")
    return dict(pairs)


def _not_json(constant: str) -> object:
    raise BillingSnapshotError(f"{constant} is not JSON")


def load_billing_snapshot(source: dict | str | bytes | os.PathLike) -> BillingSnapshot:
    """A snapshot from a dict, JSON text or a file, or :class:`BillingSnapshotError`.

    Any ``schema_version`` but :data:`SCHEMA_VERSION` is refused before the rest
    is read: a reader never guesses at a shape it was not written for. JSON that
    names a key twice in one object is refused, since readers disagree on which
    one counts.
    """
    if isinstance(source, os.PathLike):
        try:
            source = Path(source).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise BillingSnapshotError(f"cannot read {source}: {exc}") from exc
    if isinstance(source, (str, bytes)):
        try:
            source = json.loads(
                source, object_pairs_hook=_no_repeated_keys, parse_constant=_not_json
            )
        except BillingSnapshotError:
            raise
        # Not JSON, an integer too long to read, or nesting too deep to read.
        except (ValueError, RecursionError) as exc:
            raise BillingSnapshotError(f"not JSON this code reads: {exc}") from exc
    if not isinstance(source, dict):
        raise BillingSnapshotError("a billing snapshot is a JSON object")
    version = source.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise BillingSnapshotError(
            f"schema_version {version!r} is not {SCHEMA_VERSION}, the one this code reads"
        )
    try:
        return BillingSnapshot.model_validate(source)
    except ValidationError as exc:
        raise BillingSnapshotError(
            f"not a version {SCHEMA_VERSION} billing snapshot: {exc}"
        ) from exc


def json_schema() -> dict:
    """The JSON Schema of :class:`BillingSnapshot`, as the contract file holds it."""
    schema = BillingSnapshot.model_json_schema(mode="validation")
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **schema}


def schema_text() -> str:
    return json.dumps(json_schema(), indent=2, sort_keys=True) + "\n"


# ── Building ────────────────────────────────────────────────────────


def sellable(view: dict) -> dict:
    """The ``sellable`` block: read from the code that refuses what is not on
    sale, and from ``view`` (``price_book.settings_view``) for each switch."""
    import decisions
    from control_plane.contracts import LAUNCH_PRICING_MODES
    from price_book import TIERS
    from rate_quote import RATE_TIER

    modes = list(LAUNCH_PRICING_MODES)
    features = [
        {"name": mode, "kind": "pricing_mode", "live": True, "status": "live"} for mode in modes
    ]
    features += [
        {"name": mode, "kind": "pricing_mode", "live": False, "status": status}
        for mode, status in PRICING_MODES_NOT_SOLD.items()
        if mode not in modes
    ]
    features += [
        {
            "name": tier,
            "kind": "tier",
            "live": tier == RATE_TIER,
            "status": "live" if tier == RATE_TIER else "unbuilt",
        }
        for tier in TIERS
    ]
    named = (s for d in decisions.DECISIONS for s in (d.applies_while, d.applies_unless) if s)
    for switch in dict.fromkeys(named):
        on = view[switch]
        if type(on) is not bool:
            raise BillingSnapshotError(f"{switch} is {on!r}, not on or off")
        features.append(
            {"name": switch, "kind": "switch", "live": on, "status": "live" if on else "off"}
        )
    return {"pricing_modes": modes, "tiers": [RATE_TIER], "features": features}


_ROWS = """
    SELECT r.gpu_type_id, t.gpu_model, t.vram_gb, t.form_factor, t.high_frequency, r.tier,
           r.list_rate_micros, r.base_rate_micros, r.payout_topup_micros, r.set_by_hand,
           r.carried_over, r.market_ref_micros, r.floor_micros, r.ceiling_micros, r.busy_bp
      FROM price_rows r
      JOIN gpu_types t ON t.gpu_type_id = r.gpu_type_id
     WHERE r.book_version = %s
     ORDER BY r.gpu_type_id, array_position(%s::text[], r.tier)
"""
_ROW_FIELDS = tuple(PriceRow.model_fields)


def build_billing_snapshot(conn) -> dict:
    """Billing as it is in force on ``conn``, as a version 1 snapshot (a plain dict).

    Reads only. The live book and its config come from one statement
    (``price_book.in_force``) and the rows are that book's, so the snapshot
    describes one book even while another is published. The result is
    validated against the contract before it is returned.
    """
    import decisions
    from money import CURRENCY
    from price_book import TIERS, in_force, settings_view

    book_version, settings = in_force(conn)
    view = settings_view(settings)
    rows = []
    if book_version is not None:
        rows = [
            dict(zip(_ROW_FIELDS, values))
            for values in conn.execute(_ROWS, (book_version, list(TIERS))).fetchall()
        ]
    # The database's time of the read, so the snapshot says when its data is from.
    instant = conn.execute("SELECT now()").fetchone()[0].astimezone(timezone.utc)
    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": instant.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "config_version": int(settings.config_version),
        "book_version": None if book_version is None else int(book_version),
        "currency": CURRENCY,
        "knobs": [
            {
                "setting": decision.setting,
                "value": view[decision.setting],
                "unit": decision.unit,
                "decides": decision.decides,
                "applies_while": decision.applies_while,
                "applies_unless": decision.applies_unless,
                "keyed_by_tier": decision.keyed_by_tier,
            }
            for decision in decisions.DECISIONS
        ],
        "price_rows": rows,
        "sellable": sellable(view),
    }
    load_billing_snapshot(snapshot)
    return snapshot


def build_in_force() -> dict:
    """A snapshot of the database's billing, read in one read-only, repeatable-read transaction."""
    from db import pg_transaction

    with pg_transaction() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        return build_billing_snapshot(conn)


def snapshot_text(snapshot: dict) -> str:
    return json.dumps(snapshot, indent=2) + "\n"


# ── Writing ─────────────────────────────────────────────────────────


def export_destination(out: str | os.PathLike, *, not_onto: tuple[Path, ...] = ()) -> Path:
    """Where a generated billing export may be written, or :class:`BillingSnapshotError`.

    The path is resolved first (a link is followed to where it points). It may
    not be in this repository, which is public, nor in any other git work tree,
    where one ``git add`` would publish it; nor be a directory; nor be one of
    ``not_onto`` (the files the export was made from), by any name or link.
    """
    path = Path(out).expanduser().resolve()
    if not path.parent.is_dir():
        raise BillingSnapshotError(f"{path.parent} is not a directory")
    if path.is_dir():
        raise BillingSnapshotError(f"{path} is a directory")
    if path == ROOT or ROOT in path.parents:
        raise BillingSnapshotError(
            f"{path} is in the repository, which is public: a billing export never goes there"
        )
    for folder in path.parents:
        if (folder / ".git").exists():
            raise BillingSnapshotError(
                f"{path} is in the git work tree {folder}: a billing export never goes in one"
            )
    for source in not_onto:
        source = Path(source).expanduser()
        if path == source.resolve() or (
            path.exists() and source.exists() and os.path.samefile(path, source)
        ):
            raise BillingSnapshotError(f"{path} is {source}, which it is made from")
    return path


def write_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` whole or not at all, readable by its owner only."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


# ── CLI ─────────────────────────────────────────────────────────────


def _import_path() -> None:
    """The import path pyproject.toml gives the suite, so the app's modules import by name."""
    for name in ("", "archive", "billing", "workers", "auth", "hosts", "privacy", "api", "core"):
        path = str(ROOT / name) if name else str(ROOT)
        if path not in sys.path:
            sys.path.insert(0, path)


_USAGE = (
    "usage: python -m billing.snapshot_contract --out FILE         write the snapshot in force\n"
    "       python -m billing.snapshot_contract --schema [--check]  write or check the schema\n"
)


def main(argv: list[str]) -> int:
    _import_path()
    if argv == ["--schema", "--check"]:
        if not SCHEMA_FILE.is_file():
            print(f"missing: {SCHEMA_FILE.relative_to(ROOT)}; run --schema", file=sys.stderr)
            return 1
        if SCHEMA_FILE.read_text(encoding="utf-8") != schema_text():
            print(f"stale: {SCHEMA_FILE.relative_to(ROOT)}; run --schema", file=sys.stderr)
            return 1
        return 0
    if argv == ["--schema"]:
        SCHEMA_FILE.parent.mkdir(parents=True, exist_ok=True)
        SCHEMA_FILE.write_text(schema_text(), encoding="utf-8")
        print(f"wrote {SCHEMA_FILE.relative_to(ROOT)}")
        return 0
    if len(argv) != 2 or argv[0] != "--out" or not argv[1] or argv[1].startswith("-"):
        sys.stderr.write(_USAGE)
        return 2
    try:
        out = export_destination(argv[1])
    except BillingSnapshotError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    import psycopg

    try:
        snapshot = build_in_force()
        write_atomically(out, snapshot_text(snapshot))
    except (BillingSnapshotError, OSError, psycopg.Error) as exc:
        print(f"refused: {type(exc).__name__}: {exc}".strip(), file=sys.stderr)
        return 1
    print(
        f"wrote {out}: billing snapshot v{SCHEMA_VERSION}, config {snapshot['config_version']}, "
        f"book {snapshot['book_version']}, {len(snapshot['price_rows'])} rows"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
