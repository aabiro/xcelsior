"""What Xcelsior takes from a host's rental: one flat take, or one take per ladder level.

The definitive billing rules, "The take rate and the host ladder" (decided
December 16; the ladder December 19, final). Every part is a setting in the
pricing config (``pricing_configs``, migration 221) that changes without code:

* a switch, ``take_ladder_on``;
* the flat take every host pays while the switch is off, ``take_rate_bp``;
* one take per ladder level (operator, veteran, elite, zenith) that applies
  while it is on, ``take_ladder_json``.

Every take is above 0 and below 10000 basis points, and a higher level is never
taken more than the level below it, so moving up never costs a host money. The
database refuses the same (``pricing_take_ladder_is_valid``).

This module is the part with no database: the terms, their guards, and the
written copy of the terms in force (``core/take_in_force.json``) that copy
which cannot read the database at run time is rendered from: the frontend
build, the wizard, the public docs and ``core/release_facts.py``.
``api/scripts/snapshot_take_in_force.py`` writes that copy from a database,
``tests/test_the_take_rate_and_its_ladder_are_config.py`` fails when it is not
the test database's config in force, and the API's startup check reports when
it is not production's. What a run is taken is decided from the database
(``billing/take_rate.py``), never from this copy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The ladder levels, lowest first: ``hosts/ladder.py`` ``TIER_KEYS``.
LEVELS: tuple[str, ...] = ("operator", "veteran", "elite", "zenith")
BP = 10_000

#: The written copy of the take terms in force.
IN_FORCE_COPY = Path(__file__).resolve().with_name("take_in_force.json")


class TakeTermsError(ValueError):
    """Take terms the rules refuse; the message says which guard."""


def _bp(value: Any, what: str) -> int:
    if type(value) is not int or not 0 < value < BP:
        raise TakeTermsError(
            f"{what} must be a whole number of basis points above 0 and below {BP}"
        )
    return value


@dataclass(frozen=True)
class TakeTerms:
    """One config's take: the flat take, the switch, and one take per level."""

    flat_bp: int
    ladder_on: bool
    ladder_bp: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _bp(self.flat_bp, "the flat take")
        if type(self.ladder_on) is not bool:
            raise TakeTermsError("the ladder switch is on or off")
        if set(self.ladder_bp) != set(LEVELS):
            raise TakeTermsError(f"the ladder names a take for exactly {', '.join(LEVELS)}")
        below = BP
        for level in LEVELS:
            bp = _bp(self.ladder_bp[level], f"the {level} take")
            if bp > below:
                raise TakeTermsError(
                    f"the {level} take is above the level below it: moving up never costs a host"
                )
            below = bp
        object.__setattr__(self, "ladder_bp", {level: self.ladder_bp[level] for level in LEVELS})

    def bp_for(self, level: str | None) -> int:
        """The take a host at ``level`` pays: the flat take while the ladder is off.

        A host with no level recorded is an operator.
        """
        if not self.ladder_on:
            return self.flat_bp
        level = level or LEVELS[0]
        if level not in self.ladder_bp:
            raise TakeTermsError(f"{level!r} is not a ladder level")
        return self.ladder_bp[level]

    def by_level(self) -> dict[str, int]:
        """The take each level pays under these terms."""
        return {level: self.bp_for(level) for level in LEVELS}

    @property
    def single_bp(self) -> int | None:
        """The one take every host pays, or None when the levels pay different takes.

        A single figure ("Xcelsior keeps 20%") is true only while it is the
        same for every host: always with the ladder off, and with it on only
        while every level is set to the same take.
        """
        takes = set(self.by_level().values())
        return takes.pop() if len(takes) == 1 else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "take_rate_bp": self.flat_bp,
            "take_ladder_on": self.ladder_on,
            "take_ladder_bp": dict(self.ladder_bp),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TakeTerms:
        ladder = data.get("take_ladder_bp")
        if not isinstance(ladder, Mapping):
            raise TakeTermsError("the take terms name a take per ladder level")
        return cls(
            flat_bp=data.get("take_rate_bp"),  # type: ignore[arg-type]  # checked
            ladder_on=data.get("take_ladder_on"),  # type: ignore[arg-type]  # checked
            ladder_bp=dict(ladder),
        )


def pct(bp: int) -> int | float:
    """Basis points as a percent: 2000 is 20, 1850 is 18.5."""
    whole, rest = divmod(int(bp), 100)
    return whole if rest == 0 else int(bp) / 100


@dataclass(frozen=True)
class InForceCopy:
    """The written copy: the terms and the config version they were read from."""

    terms: TakeTerms
    config_version: int

    def to_json(self) -> str:
        return (
            json.dumps(
                {
                    "$comment": (
                        "The take terms in force, written by api/scripts/snapshot_take_in_force.py "
                        "from the pricing config the live price book was published with. Copy "
                        "that cannot read the database renders from it. Do not edit: write it "
                        "again from the database."
                    ),
                    "config_version": self.config_version,
                    **self.terms.to_dict(),
                },
                indent=2,
            )
            + "\n"
        )


def load_in_force_copy(path: Path = IN_FORCE_COPY) -> InForceCopy:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("config_version")
    if type(version) is not int or version < 1:
        raise TakeTermsError(f"{path} names no config version")
    return InForceCopy(terms=TakeTerms.from_dict(data), config_version=version)
