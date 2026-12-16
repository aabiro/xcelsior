"""The public repository names no host on the private mesh.

The repository is public. Docs, scripts, configs and tests named the mesh
(Headscale) address of each of the owner's machines: the production server, the
Mac, the tower and the laptop, often beside the machine's name and its SSH user.
That is a map of the private network for anyone who reads the code.

A tracked file may name the mesh range itself (`100.64.0.0/10`, which a config or
firewall rule needs), its network address `100.64.0.0`, and Tailscale's fixed
resolver `100.100.100.100`, which is the same on every tailnet. A host address is
written as a placeholder (`<prod-mesh-ip>`) or read from a setting
(`XCELSIOR_NFS_SERVER`, `SPIRE_BIND_ADDRESS`).

Tests and examples that need a host on the mesh use `100.127.0.0/16`, the top of
the range. Headscale hands addresses out sequentially from the bottom
(`allocation: sequential` in api/infra/headscale/config.yaml), so no real node
has one.
"""

from __future__ import annotations

import ipaddress
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MESH = ipaddress.ip_network("100.64.0.0/10")
EXAMPLES = ipaddress.ip_network("100.127.0.0/16")
NAMES_NO_HOST = {
    ipaddress.ip_address("100.64.0.0"),  # the network address
    ipaddress.ip_address("100.100.100.100"),  # Tailscale's resolver, on every tailnet
}
MESH_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")

_V4 = re.compile(r"(?<![\d.])100\.\d{1,3}\.\d{1,3}\.\d{1,3}(?!\.?\d)")
_V6 = re.compile(r"(?<![\w:])fd7a:115c:a1e0:[0-9a-fA-F:]*(?![\w:/])")


def _named_hosts(text: str) -> list[str]:
    found: list[str] = []
    for match in _V4.finditer(text):
        try:
            address = ipaddress.ip_address(match.group(0))
        except ValueError:
            continue
        if address in MESH and address not in EXAMPLES and address not in NAMES_NO_HOST:
            found.append(match.group(0))
    for match in _V6.finditer(text):
        try:
            address = ipaddress.ip_address(match.group(0))
        except ValueError:
            continue
        if address in MESH_V6 and address != MESH_V6.network_address:
            found.append(match.group(0))
    return found


def _tracked_lines_naming_the_mesh() -> list[str]:
    out = subprocess.run(
        ["git", "grep", "-nIE", r"100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.|fd7a:115c:a1e0:"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.splitlines()


def test_no_tracked_file_names_a_mesh_host_address():
    offending = []
    for line in _tracked_lines_naming_the_mesh():
        path, _, rest = line.partition(":")
        _, _, text = rest.partition(":")
        hosts = _named_hosts(text)
        if hosts:
            offending.append(f"{path}:{rest.partition(':')[0]}: {', '.join(hosts)}")
    assert not offending, (
        "these lines name a host on the private mesh; write a placeholder or read a "
        "setting, and use 100.127.0.0/16 in tests:\n" + "\n".join(offending[:40])
    )


def test_the_range_the_resolver_and_the_example_block_are_allowed():
    assert _named_hosts("prefixes: v4: 100.64.0.0/10") == []
    assert _named_hosts("nameserver 100.100.100.100") == []
    assert _named_hosts("host_ip: 100.127.0.9") == []
    assert _named_hosts("tailscale IPv6 fd7a:115c:a1e0::/48") == []


def test_a_mesh_host_address_is_caught():
    host = str(MESH[1])
    assert _named_hosts(f"XCELSIOR_NFS_SERVER={host}") == [host]
    assert _named_hosts(f"ssh someone@{host}") == [host]
    assert _named_hosts(f"{host}:/exports/volumes") == [host]
    assert _named_hosts(f"the server binds {host}.") == [host]
    assert _named_hosts(f"allow {MESH[6]}/32") == [str(MESH[6])]
    v6 = str(MESH_V6[6])
    assert _named_hosts(f"ipv6='{v6}'") == [v6]


def test_addresses_outside_the_mesh_are_not_this_tests_business():
    assert _named_hosts("100.63.255.255 100.128.0.0 100.200.1.1 10.0.0.5") == []
