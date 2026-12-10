"""The PayPal button opens checkout in the mode the server made the order in.

Next.js bakes ``NEXT_PUBLIC_*`` values into the browser bundle while it builds.
docker-compose passed ``NEXT_PUBLIC_PAYPAL_MODE`` to the frontend build, but the
Dockerfile never declared it, so Docker dropped it. The bundle then read an
undefined mode and opened sandbox.paypal.com for live orders, where PayPal says
"Things don't appear to be working at the moment" (2026-12-09).
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "api" / "frontend" / "Dockerfile").read_text()
COMPOSE = (ROOT / "docker-compose.yml").read_text()


def test_the_frontend_build_declares_the_paypal_mode():
    assert re.search(r"^ARG NEXT_PUBLIC_PAYPAL_MODE\b", DOCKERFILE, re.M)
    assert re.search(
        r"^ENV NEXT_PUBLIC_PAYPAL_MODE=\$\{NEXT_PUBLIC_PAYPAL_MODE\}$", DOCKERFILE, re.M
    )


def test_compose_passes_the_paypal_mode_to_the_frontend_build():
    assert re.search(r"^\s+NEXT_PUBLIC_PAYPAL_MODE: \$\{NEXT_PUBLIC_PAYPAL_MODE", COMPOSE, re.M)


def test_the_mode_is_declared_before_the_build_runs():
    declared = DOCKERFILE.index("ENV NEXT_PUBLIC_PAYPAL_MODE=")
    assert declared < DOCKERFILE.index("npm run build")
