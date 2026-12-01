"""The agent gateway's Envoy config renders with a tool its image actually has.

`docker-compose.spire.yml` started the gateway with `envsubst < agent-gateway.yaml`
inside `envoyproxy/envoy`, and CI's compose check did the same. That image ships
perl, sed and awk but has never shipped envsubst, so the gateway could not have
started that way, and the CI check failed with "envsubst: not found" the first
time hosted CI ran it (2026-12-01). Both now use `api/infra/envoy/render-config.pl`.

These tests run the renderer the way the entrypoint does, and keep both callers
on it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RENDER = ROOT / "api" / "infra" / "envoy" / "render-config.pl"
CONFIG = ROOT / "api" / "infra" / "envoy" / "agent-gateway.yaml"
CALLERS = (
    ROOT / "api" / "infra" / "spire" / "docker-compose.spire.yml",
    ROOT / ".github" / "workflows" / "ci.yml",
)

perl = shutil.which("perl")
needs_perl = pytest.mark.skipif(perl is None, reason="perl is not installed")


def _render(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if not k.startswith("XCELSIOR_")}
    return subprocess.run(
        [perl or "perl", str(RENDER)],
        input=CONFIG.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
        env={**clean, **env},
        check=False,
    )


@needs_perl
def test_the_secret_is_rendered_in() -> None:
    result = _render({"XCELSIOR_AGENT_GATEWAY_SECRET": "s3cr/et&\\value"})
    assert result.returncode == 0, result.stderr
    assert '"s3cr/et&\\value"' in result.stdout, "the value must be inserted literally"
    leftover = [
        line
        for line in result.stdout.splitlines()
        if "${XCELSIOR_" in line and not line.lstrip().startswith("#")
    ]
    assert not leftover, f"unrendered placeholders: {leftover}"


@needs_perl
def test_an_unset_secret_is_refused_not_rendered_empty() -> None:
    result = _render({})
    assert result.returncode != 0
    assert "XCELSIOR_AGENT_GATEWAY_SECRET is not set" in result.stderr


@pytest.mark.parametrize("path", CALLERS, ids=lambda p: p.name)
def test_every_caller_uses_the_renderer(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "render-config.pl" in text, f"{path.name} no longer renders with render-config.pl"
    commands = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    assert not any(
        "envsubst" in line for line in commands
    ), f"{path.name} calls envsubst, which the envoy image does not have"
