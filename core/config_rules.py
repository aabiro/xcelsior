"""The guards on a pricing config, as rules a page can show as well as enforce.

Every guard on a config's settings is a :class:`Rule`: the settings it is about,
the words a refusal says, and either a range in the setting's own unit
(``least``, ``most``, ``step``, of one setting or of one ``entry`` of a table
setting) or a check between settings (``holds``). The code that refuses a
config runs its rules in order and raises the first one that fails, so the
admin page (``GET /api/admin/price-book/config``) shows each setting's allowed
values from the same rule that refuses the others: a limit cannot read one way
on the page and be enforced another.

The rules live beside the settings they guard: the engine's in
``billing/price_book.py``, the take's in ``core/take_terms.py``, the other
billing settings' in ``core/billing_terms.py``. Migrations 212, 216, 217, 221
and 224 put the same guards on the database as CHECKs, and the parity tests
hold the two to the same configs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Rule:
    """One guard on a pricing config's settings."""

    #: The settings it is about, by their config names.
    settings: tuple[str, ...]
    #: What a refusal says.
    says: str
    #: The range of one setting, or of one ``entry`` of a table setting, in its
    #: own unit (micros, seconds, basis points): whole numbers only.
    least: int | None = None
    most: int | None = None
    #: The value is a whole multiple of this (whole cents, whole days).
    step: int | None = None
    entry: str | None = None
    #: A check between settings, given every setting's value by name.
    holds: Callable[[Mapping[str, Any]], bool] | None = None

    def __post_init__(self) -> None:
        ranged = any(bound is not None for bound in (self.least, self.most, self.step))
        if not self.settings or not self.says:
            raise ValueError("a rule names the settings it is about and what it says")
        if ranged == (self.holds is not None):
            raise ValueError(f"{self.says!r}: a rule is a range or a check, not both or neither")
        if self.entry is not None and not ranged:
            raise ValueError(f"{self.says!r}: only a range is about one entry of a table")
        if ranged and len(self.settings) != 1:
            raise ValueError(f"{self.says!r}: a range is about one setting")
        if self.step is not None and self.step < 1:
            raise ValueError(f"{self.says!r}: a step is a whole number above 0")

    def met_by(self, values: Mapping[str, Any]) -> bool:
        """Whether a config whose settings are ``values`` (by name) meets this rule."""
        if self.holds is not None:
            return bool(self.holds(values))
        value = values[self.settings[0]]
        if self.entry is not None:
            if not isinstance(value, Mapping) or self.entry not in value:
                return False
            value = value[self.entry]
        # A range is of whole numbers: True is not 1.
        if type(value) is not int:
            return False
        return (
            (self.least is None or value >= self.least)
            and (self.most is None or value <= self.most)
            and (self.step is None or value % self.step == 0)
        )

    def to_dict(self) -> dict[str, Any]:
        """The rule as the admin page reads it.

        A range gives its bounds; a check (``check``) is code, so the page shows
        only what it says.
        """
        return {
            "settings": list(self.settings),
            "says": self.says,
            "entry": self.entry,
            "least": self.least,
            "most": self.most,
            "step": self.step,
            "check": self.holds is not None,
        }


def first_broken(rules: tuple[Rule, ...], values: Mapping[str, Any]) -> Rule | None:
    """The first of ``rules`` that ``values`` breaks, in order, or None."""
    for rule in rules:
        if not rule.met_by(values):
            return rule
    return None
