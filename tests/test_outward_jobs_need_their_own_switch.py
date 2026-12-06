"""A job that reaches outside this repository has its own switch, not just the hosted one.

`vars.HOSTED_ACTIONS` is the hosted-runner kill switch. While the account's
Actions billing was locked (about 2026-07-21 to 2026-12-01) it gated every
hosted job at once, publishing and mirroring included, so turning hosted CI
back on would also have turned on: PyPI, GHCR and npm publishing on the next
`v*` or `mcp-v*` tag, a force-push of main into the public `xcelsior-gpu`
mirror on every push, a daily probe that registers OAuth clients on production,
and a desktop release that copies binaries onto the downloads host.

None of those had ever completed a run. So each now also needs a switch of its
own, unset until the owner decides, and this test keeps it that way: a new job
that publishes, pushes, releases, copies to a host or probes production must
name one of `OUTWARD_SWITCHES` in its `if:`.

Deliberately not counted as outward: `ci.yml`'s cosign keyless signature of the
worker agent on pushes to main. It writes only a workflow artifact and a public
transparency-log entry about a file that is already public.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"

OUTWARD_SWITCHES = (
    "vars.PUBLISH_FROM_ACTIONS == 'enabled'",
    "vars.ORG_MIRROR_SYNC == 'enabled'",
    "vars.PROD_CONFORMANCE_PROBE == 'enabled'",
    "vars.SYNTHETIC_MONITOR == 'enabled'",
)

#: Actions whose only purpose is to publish or release.
OUTWARD_ACTIONS = (
    "pypa/gh-action-pypi-publish",
    "softprops/action-gh-release",
    "docker/login-action",
)

#: Shell that publishes, pushes, copies to a host, or probes production.
OUTWARD_COMMANDS = (
    "npm publish",
    "git push",
    "--group publish",
    "scp ",
    "gx0_conformance.py",
    "synthetic_alerts.py",
)

#: Every outward job that exists today. The scan must find at least these, or it
#: is looking in the wrong place and passing for the wrong reason.
KNOWN_OUTWARD = {
    ("publish.yml", "pypi"),
    ("publish.yml", "docker"),
    ("publish.yml", "sdk"),
    ("mcp-publish.yml", "publish"),
    ("desktop-release.yml", "release"),
    ("sync-to-org.yml", "sync"),
    ("mcp-conformance.yml", "gx0"),
    ("synthetic.yml", "monitor"),
}


def _jobs():
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        if path.name.startswith("._"):
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for name, job in (data.get("jobs") or {}).items():
            if isinstance(job, dict):
                yield path.name, name, job


def _why_outward(job: dict) -> list[str]:
    reasons: list[str] = []
    permissions = job.get("permissions") or {}
    if isinstance(permissions, dict):
        for scope in ("packages", "contents"):
            if permissions.get(scope) == "write":
                reasons.append(f"permissions.{scope}: write")
    for step in job.get("steps") or []:
        if not isinstance(step, dict):
            continue
        uses = str(step.get("uses", ""))
        run = str(step.get("run", ""))
        with_ = step.get("with") or {}
        reasons += [f"uses {a}" for a in OUTWARD_ACTIONS if uses.startswith(a)]
        if uses.startswith("docker/build-push-action") and str(with_.get("push")).lower() == "true":
            reasons.append("docker/build-push-action with push: true")
        reasons += [f"runs `{c.strip()}`" for c in OUTWARD_COMMANDS if c in run]
    return reasons


def _outward_jobs() -> dict[tuple[str, str], tuple[dict, list[str]]]:
    found = {}
    for file, name, job in _jobs():
        reasons = _why_outward(job)
        if reasons:
            found[(file, name)] = (job, reasons)
    return found


def test_the_scan_finds_every_known_outward_job() -> None:
    missing = KNOWN_OUTWARD - set(_outward_jobs())
    assert not missing, (
        "the scan no longer recognises these as outward, so the rule below would "
        f"pass without checking them: {sorted(missing)}"
    )


@pytest.mark.parametrize("key", sorted(_outward_jobs()), ids=lambda k: f"{k[0]}:{k[1]}")
def test_outward_job_needs_its_own_switch(key: tuple[str, str]) -> None:
    job, reasons = _outward_jobs()[key]
    condition = " ".join(str(job.get("if", "")).split())
    assert any(switch in condition for switch in OUTWARD_SWITCHES), (
        f"{key[0]} job {key[1]!r} reaches outside the repository "
        f"({'; '.join(reasons)}) but its `if:` names none of {OUTWARD_SWITCHES}. "
        "The hosted kill switch alone would start it the moment hosted CI is on."
    )
    assert "vars.HOSTED_ACTIONS == 'enabled'" in condition, (
        f"{key[0]} job {key[1]!r} must also keep the hosted kill switch, so "
        "unsetting HOSTED_ACTIONS still stops every hosted job at once"
    )
