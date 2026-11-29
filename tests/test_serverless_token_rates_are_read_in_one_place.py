"""The serverless token rates are read in one place: `serverless.metering`.

The flat per-million input and output rates were read from the environment in
`api/serverless/metering.py` and again in `workers/inference.py`, each with its
own default, and the Stripe seed script spelled them out a third time. Every
reader now takes them from `serverless.metering`, so a changed default or
override reaches all of them.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import inference
from serverless import metering

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ("XCELSIOR_INPUT_TOKEN_PRICE", "XCELSIOR_OUTPUT_TOKEN_PRICE")


def test_only_the_serverless_meter_reads_the_token_rate_settings():
    listed = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    readers = sorted(
        name
        for name in listed
        if not name.startswith("tests/")
        and (ROOT / name).is_file()
        and any(setting in (ROOT / name).read_text(errors="ignore") for setting in SETTINGS)
    )
    assert readers == ["api/serverless/metering.py"]


def test_the_inference_engine_charges_the_serverless_meter_rates():
    assert inference.INPUT_TOKEN_PRICE_CAD_PER_M is metering.INPUT_TOKEN_PRICE_CAD_PER_M
    assert inference.OUTPUT_TOKEN_PRICE_CAD_PER_M is metering.OUTPUT_TOKEN_PRICE_CAD_PER_M
