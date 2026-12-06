"""The MCP server refuses the same spending limits the API refuses.

``api/mcp/src/lib/spend-cap.ts`` copies two bounds from
:mod:`control_plane.launch.spend_cap` so a tool can refuse an out-of-range limit
before it calls the API. TypeScript cannot import the Python constants, so this
holds the copy to its source: if the server's bound moves, the tool's moves with
it in the same change.
"""

from __future__ import annotations

import re
from pathlib import Path

from control_plane.launch import spend_cap

ROOT = Path(__file__).resolve().parents[1]
MCP_SPEND_CAP = ROOT / "api/mcp/src/lib/spend-cap.ts"


def _ts_constant(name: str) -> int:
    match = re.search(
        rf"^export const {name} = ([0-9_]+);$", MCP_SPEND_CAP.read_text(), re.MULTILINE
    )
    assert match, f"{name} is not a plain integer literal in {MCP_SPEND_CAP}"
    return int(match[1].replace("_", ""))


def test_the_longest_runtime_is_the_servers():
    assert _ts_constant("MAX_RUNTIME_MINUTES") == spend_cap.MAX_RUNTIME_MINUTES


def test_the_largest_amount_is_the_servers():
    assert _ts_constant("MAX_SPEND_CAD") * 1_000_000 == spend_cap.MAX_SPEND_MICROS
