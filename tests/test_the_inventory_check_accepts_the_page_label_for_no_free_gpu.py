"""The synthetic inventory check accepts the label the page shows when no GPU is free.

With no GPU free, /gpu-availability keeps listing the fleet and labels each
GPU with ``gpus.on_request``. The check in api/synthetic/checks/inventory.spec.ts
once accepted only empty-state phrases the page never shows, so a correct
page failed it whenever every GPU was busy. The monitor browses in English,
so the check matches the English label; this test fails when the label
changes and the check does not follow it.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "api" / "synthetic" / "checks" / "inventory.spec.ts"
PAGE = (
    ROOT / "api" / "frontend" / "src" / "app" / "(marketing)" / "gpu-availability" / "content.tsx"
)
LABELS = ROOT / "api" / "frontend" / "src" / "lib" / "i18n" / "en-public.ts"


def _label(key: str) -> str:
    match = re.search(rf'"{re.escape(key)}":\s*"([^"]+)"', LABELS.read_text())
    assert match, f"{key} is missing from {LABELS.name}"
    return match.group(1)


def test_the_page_labels_a_gpu_with_nothing_free_on_request():
    assert 't("gpus.on_request")' in PAGE.read_text()


def test_the_check_matches_the_on_request_label_at_the_start_of_a_line():
    label = _label("gpus.on_request").lower()
    assert f"/^[ \\t]*{label}\\b/im" in CHECK.read_text()


def test_the_check_refuses_the_label_for_a_free_gpu():
    label = _label("gpus.available").lower()
    assert f"/^[ \\t]*[1-9]\\d* {label}\\b/im" in CHECK.read_text()
