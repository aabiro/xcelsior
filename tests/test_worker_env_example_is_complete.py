"""`.env.worker.example` must document every variable the agent reads.

A worker env template is the only description of the agent's interface that a
host operator ever sees. When it drifts, the failure is silent in the worst
direction: the agent reads an unset variable, takes a default nobody chose, and
reports healthy.

**Derived, not hand-maintained.** The required set comes from `worker_agent.py`
itself, so a new `os.environ.get` cannot ship without appearing in the template.
Two lists in two files, with a test on only one of them, is the drift vector
this exists to close.

**AST, not a source grep.** A textual search matches the variable name in a
comment or a docstring and reports coverage that isn't there — the same defect
that made the A0 boundary test match the word "report" in its own prose. This
walks actual attribute calls and subscripts.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
AGENT = REPO / "workers" / "worker_agent.py"
EXAMPLE = REPO / ".env.worker.example"


#: Modules the agent **ships to the host and imports**, which read env vars of
#: their own. Walking `worker_agent.py` alone understates the interface: it
#: misses `XCELSIOR_IMAGE_CACHE_MAX_GB` and `XCELSIOR_IMAGE_CACHE_EVICT_LOW_GB`,
#: which are unambiguously worker config — an operator sizing a host's image
#: cache sets exactly those — and which this test would therefore have called
#: undocumented in one direction and stale in the other.
#:
#: Derived from the agent's own shipped-file list rather than typed here, so a
#: module split out of `worker_agent.py` tomorrow is covered without an edit.
def _shipped_modules() -> list[Path]:
    """Every `.py` the agent lists as part of itself, that exists in the repo."""
    import re as _re

    source = AGENT.read_text(encoding="utf-8")
    names = set(_re.findall(r'"([a-z_][a-z0-9_]*\.py)"', source))
    resolved: set[Path] = {AGENT}
    for n in names:
        for sub in ("workers", "auth", "hosts", "core", ""):
            cand = (REPO / sub / n) if sub else (REPO / n)
            if cand.is_file():
                resolved.add(cand)
                break
    return sorted(resolved, key=lambda p: p.name)


#: Read by the agent but deliberately absent from the template.
#:
#: `XCELSIOR_AGENT_PUBLIC_INGRESS` is control-plane configuration. It decides
#: whether the *server* refuses public worker ingress; a worker setting it
#: changes nothing. It appears in a real `.env.worker` on this machine because
#: server config was pasted in, which is exactly what the template exists to
#: stop — a worker env file is copied onto rented machines the operator does
#: not control.
NOT_WORKER_CONFIG = frozenset(
    {
        "XCELSIOR_AGENT_PUBLIC_INGRESS",
        # Set *by the worker*, for the container, when it execs the P7
        # fingerprint collector — `docker exec -e XCELSIOR_IMAGE_DIGEST=…`. A
        # container cannot see the digest it was created from, so the value is
        # passed in; an operator never sets it, and documenting it in the
        # template would invite someone to.
        "XCELSIOR_IMAGE_DIGEST",
        # Issued for one claimed attempt and injected into its container.
        # Operators must never configure a reusable host-wide callback token.
        "XCELSIOR_WORKER_CALLBACK_TOKEN",
        # Set only by the test suite's conftest, so that importing the agent
        # does not load the developer's own `.env`. An operator setting it on a
        # rented machine would switch off the worker's env loading entirely.
        "XCELSIOR_SKIP_DOTENV",
        # systemd sets this from StateDirectory= on the unit. An operator
        # does not put it in the worker env file; documenting it would invite
        # a value that fights the unit.
        "STATE_DIRECTORY",
        # Read by xcelsior_bench.py as the default for `--advertised-vram-gb`,
        # for a renter running the file by hand. The agent never relies on it:
        # the server judges allocatable VRAM against the listing's VRAM, so a
        # value an operator set would change nothing.
        "XCELSIOR_BENCH_ADVERTISED_VRAM_GB",
        # The docker CLI's own variable. The agent sets it to its private
        # config directory at start and only reads it to leave an existing
        # value alone; the worker needs nothing configured for it.
        "DOCKER_CONFIG",
        # Unset resolves to production, which is the safe default on a rented
        # machine. A worker env file is disclosed to the host operator, and a
        # value of dev or test lets the shipped security helper use its
        # hardcoded development key. Operators do not set this here.
        "XCELSIOR_ENV",
        # The control plane's key for user secrets, read by security.py, which
        # ships with the agent for its container arguments. The worker never
        # encrypts or decrypts a secret, and a worker env file is disclosed to
        # the host operator: the key must never be written into one.
        "XCELSIOR_SECRETS_KEY",
        # Keys of the environment security.py builds for the container, not
        # variables read from the host. The worker chooses them per job.
        "NVIDIA_DRIVER_CAPABILITIES",
        "NVIDIA_VISIBLE_DEVICES",
        # Read at import by security.py, used by nothing the agent runs:
        # build_bandwidth_limit_commands is not called (the agent's upload cap
        # is XCELSIOR_MINING_THROTTLE_MBPS) and MINING_DURATION_THRESHOLD is
        # read by no code. Documenting them would promise an effect.
        "XCELSIOR_CONTAINER_BW_MBPS",
        "XCELSIOR_MINING_DURATION_SEC",
        # Set *by the worker* for one benchmark process (_bench_card): the card
        # it measures and the host-wide PCIe lock file the parallel benches
        # share. The agent chooses both per card; an operator value would be
        # overwritten, and a host-wide CUDA_VISIBLE_DEVICES would hide cards.
        "CUDA_VISIBLE_DEVICES",
        "XCELSIOR_BENCH_PCIE_LOCK",
    }
)


def _is_os_environ(node: ast.AST) -> bool:
    """True for the ``os.environ`` attribute itself."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _is_process_environ(node: ast.AST) -> bool:
    """True for ``os.environ.get`` / ``os.getenv``.

    A SHOUT_CASE key on any other dict — privileged.conf, a container
    environment being built — is not a variable the host operator sets.
    """
    if not isinstance(node, ast.Attribute):
        return False
    if node.attr == "getenv" and isinstance(node.value, ast.Name) and node.value.id == "os":
        return True
    if node.attr != "get":
        return False
    # `from os import environ` is how worker_image_cache.py reads its sizes.
    if isinstance(node.value, ast.Name) and node.value.id == "environ":
        return True
    return _is_os_environ(node.value)


def _env_names_read_by(path: Path) -> set[str]:
    """Every literal env var name the module reads, via AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()

    def _literal(node: ast.AST) -> str | None:
        return (
            node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None
        )

    for node in ast.walk(tree):
        # os.environ.get("X") / os.getenv("X")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("get", "getenv") and node.args and _is_process_environ(node.func):
                name = _literal(node.args[0])
                if name and name.isupper() and "_" in name:
                    found.add(name)
        # os.environ["X"]
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and _is_os_environ(node.value)
        ):
            name = _literal(node.slice)
            if name and name.isupper() and "_" in name:
                found.add(name)

    return found


def _names_declared_in(path: Path) -> set[str]:
    """Keys declared in an env template, ignoring comments and blanks."""
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        names.add(line.split("=", 1)[0].strip())
    return names


def _required_names() -> set[str]:
    """Union across everything the agent ships, not just its entry point."""
    found: set[str] = set()
    for module in _shipped_modules():
        found |= _env_names_read_by(module)
    return found


def test_the_derivation_spans_more_than_the_entry_point():
    """The gap this closed, asserted so it cannot quietly reopen.

    `worker_image_cache.py` is split out of the agent and shipped with it, and
    it reads two cache-sizing variables an operator must set. Walking only
    `worker_agent.py` reported them as both undocumented and stale — the same
    variable failing two tests in opposite directions, which is the signature
    of a derivation that is looking in too few places.
    """
    modules = {p.name for p in _shipped_modules()}
    assert "worker_agent.py" in modules
    assert len(modules) > 1, (
        "the derivation is back to a single file; a variable read by a shipped "
        "helper would be reported as undocumented and as stale at once"
    )
    names = _required_names()
    assert "XCELSIOR_IMAGE_CACHE_MAX_GB" in names, (
        "the image-cache sizing variables are no longer being found; they are "
        "worker configuration read by a module the agent ships"
    )


def test_example_documents_every_variable_the_agent_reads():
    required = _required_names() - NOT_WORKER_CONFIG
    documented = _names_declared_in(EXAMPLE)

    missing = sorted(required - documented)
    assert not missing, (
        "`.env.worker.example` does not document variables `worker_agent.py` "
        f"reads: {missing}. An operator setting up a host cannot know to set "
        "them, so the agent will take an unchosen default and report healthy. "
        "Add them to the template, or to NOT_WORKER_CONFIG with the reason."
    )


def test_example_declares_nothing_the_worker_or_installer_does_not_read():
    """The other direction: a stale entry is a documented lie."""
    required = _required_names()
    documented = _names_declared_in(EXAMPLE)
    # Some options move into root-owned helper configuration at installation
    # rather than being read by the unprivileged agent. Derive those consumers
    # from the installer so their documented interface is not deleted as stale.
    installer = (REPO / "api" / "scripts" / "install.sh").read_text(encoding="utf-8")
    installer_reads = set(re.findall(r"_env_value\s+(XCELSIOR_[A-Z0-9_]+)", installer))

    extra = sorted(documented - required - installer_reads)
    assert not extra, (
        f"`.env.worker.example` documents variables the worker and installer never "
        f"reads: {extra}. Setting one has no effect, which is worse than it "
        "being absent — the operator believes they configured something."
    )


def test_the_template_carries_no_values():
    """A template with a value in it is a secret waiting to be committed."""
    offenders = []
    for lineno, line in enumerate(EXAMPLE.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        if stripped.split("=", 1)[1].strip():
            offenders.append(f"{lineno}: {stripped.split('=', 1)[0]}")
    assert not offenders, (
        f"`.env.worker.example` has values, not placeholders: {offenders}. "
        "This file is tracked; the real one is not."
    )


@pytest.mark.parametrize("path", [AGENT, EXAMPLE])
def test_the_inputs_exist(path: Path):
    """Both halves must be present, or the tests above pass vacuously."""
    assert path.is_file(), f"{path} is missing, so the comparison proves nothing"
