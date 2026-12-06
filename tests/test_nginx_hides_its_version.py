"""No public nginx server names its version, and the MCP host says nosniff.

The synthetic monitor's hardening check found `Server: nginx/1.28.3` on
mcp.xcelsior.ca and docs.xcelsior.ca on 2026-12-06 (xcelsior.ca is behind
Cloudflare, which replaces the header, but its origin answered the same).
The host's nginx.conf is not in this repository, so every server block here
turns the version off itself.
"""

from pathlib import Path
import re

NGINX = Path(__file__).resolve().parents[1] / "api" / "nginx"


def _server_blocks(text: str) -> list[str]:
    blocks, depth, start = [], 0, None
    for match in re.finditer(r"^server \{|\{|\}", text, re.M):
        token = match.group(0)
        if token == "server {" and depth == 0:
            start, depth = match.start(), 1
        elif token == "{" and start is not None:
            depth += 1
        elif token == "}" and start is not None:
            depth -= 1
            if depth == 0:
                blocks.append(text[start : match.end()])
                start = None
    return blocks


def test_every_http_server_block_turns_server_tokens_off():
    for conf in sorted(NGINX.glob("*.conf")):
        if conf.name == "stream-tls-router.conf":  # stream context: no HTTP headers
            continue
        blocks = _server_blocks(conf.read_text(encoding="utf-8"))
        assert blocks, conf.name
        for block in blocks:
            assert re.search(
                r"^    server_tokens off;", block, re.M
            ), f"{conf.name}: a server block names nginx's version"


def test_the_mcp_host_says_nosniff_everywhere_it_sets_headers():
    text = (NGINX / "mcp-xcelsior.conf").read_text(encoding="utf-8")
    # A location with its own add_header inherits none from the server, so
    # each place that adds headers must add nosniff itself.
    places = [m.start() for m in re.finditer(r"Strict-Transport-Security", text)]
    assert len(places) >= 2
    assert text.count("add_header X-Content-Type-Options nosniff always;") == len(places)
