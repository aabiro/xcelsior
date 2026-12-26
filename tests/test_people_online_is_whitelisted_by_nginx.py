"""Only a whitelisted address reads the people-online count, on a real nginx.

Cloudflare fronts the site, so nginx's peer is a Cloudflare edge for almost
everyone. A plain `allow` list would compare that edge: it would refuse the
owner, and listing the edge would admit every visitor behind it. The config
reads the visitor from CF-Connecting-IP, and only when the peer is an edge.

The API's own admin check stands behind this and has its own tests.
"""

from __future__ import annotations

import http.server
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "api" / "nginx" / "xcelsior.conf"
EXAMPLE = ROOT / "api" / "nginx" / "snippets" / "xcelsior-online-allow.conf.example"
SNIPPETS = "/etc/nginx/snippets/xcelsior-online-allow*.conf"

EDGE = "172.69.130.143"
OWNER = "203.0.113.10"
STRANGER = "198.51.100.7"


def _section(conf: str, start: str) -> str:
    """The block opened by ``start``, brace-matched."""
    at = conf.index(start)
    depth = 0
    for i in range(conf.index("{", at), len(conf)):
        depth += {"{": 1, "}": -1}.get(conf[i], 0)
        if depth == 0:
            return conf[at : i + 1]
    raise AssertionError(f"unbalanced braces after {start}")


def test_the_edge_ranges_are_the_ones_gunicorn_trusts():
    listed = re.search(
        r"CLOUDFLARE_EDGE_RANGES = \((.*?)\n\)", (ROOT / "gunicorn.conf.py").read_text(), re.S
    )
    assert listed
    trusted = re.findall(r'"([^"]+)"', listed[1])
    geo = _section(SITE.read_text(encoding="utf-8"), "geo $xcelsior_from_cloudflare")
    assert re.findall(r"^\s*([0-9a-f.:]+/\d+) 1;", geo, re.M) == trusted


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def edge(tmp_path):
    """Run the repo's whitelist on nginx; yields ask(peer, visitor, path) -> status."""
    nginx = shutil.which("nginx")
    if not nginx:
        pytest.skip("needs the nginx binary")

    class Api(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args):
            pass

    api = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=api.serve_forever, daemon=True).start()
    port = _free_port()
    conf = SITE.read_text(encoding="utf-8")
    parts = [
        _section(conf, "geo $xcelsior_from_cloudflare"),
        _section(conf, "map $xcelsior_from_cloudflare $xcelsior_visitor_ip"),
        _section(conf, "map $xcelsior_visitor_ip $xcelsior_online_allowed"),
    ]
    assert SNIPPETS in parts[2]
    (tmp_path / "nginx.conf").write_text(f"""pid {tmp_path}/nginx.pid;
error_log {tmp_path}/error.log;
events {{}}
http {{
  access_log off;
  limit_req_zone $binary_remote_addr zone=xcelsior_limit:1m rate=30r/s;
  upstream xcelsior_api {{ server 127.0.0.1:{api.server_port}; }}
  {parts[0]}
  {parts[1]}
  {parts[2].replace(SNIPPETS, f"{tmp_path}/xcelsior-online-allow*.conf")}
  server {{
    listen 127.0.0.1:{port} proxy_protocol;
    set_real_ip_from 127.0.0.1;
    real_ip_header proxy_protocol;
    {_section(conf, "location = /api/admin/online")}
    {_section(conf, "location /api/ {")}
  }}
}}
""")
    command = [nginx, "-p", str(tmp_path), "-c", str(tmp_path / "nginx.conf")]

    def ask(peer: str, visitor: str | None = None, path: str = "/api/admin/online") -> int:
        family = "TCP6" if ":" in peer else "TCP4"
        here = "::1" if ":" in peer else "127.0.0.1"
        claimed = f"CF-Connecting-IP: {visitor}\r\n" if visitor else ""
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
            conn.sendall(
                f"PROXY {family} {peer} {here} 40000 443\r\n"
                f"GET {path} HTTP/1.1\r\nHost: x\r\n{claimed}Connection: close\r\n\r\n".encode()
            )
            return int(conn.makefile("rb").readline().split()[1])

    def start(allow: str | None):
        if allow is not None:
            (tmp_path / "xcelsior-online-allow.conf").write_text(allow)
        ran = subprocess.run(command, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                return ask
            except OSError:
                time.sleep(0.05)
        raise AssertionError("nginx did not start listening")

    yield start
    subprocess.run([*command, "-s", "stop"], capture_output=True)
    api.shutdown()


def test_the_example_list_admits_its_addresses_and_nobody_else(edge):
    ask = edge(EXAMPLE.read_text(encoding="utf-8"))
    assert ask(EDGE, OWNER) == 200
    assert ask("2606:4700::6810:84e5", "2001:db8:1:2:aaaa::9") == 200, "an IPv6 prefix is a range"
    assert ask(OWNER) == 200, "nginx may already hold the visitor, with no edge in front"
    assert ask(EDGE, STRANGER) == 403
    assert ask(EDGE, "2001:db8:1:3::9") == 403
    assert ask(EDGE) == 403


def test_an_address_cannot_be_claimed_from_outside_cloudflare(edge):
    ask = edge(EXAMPLE.read_text(encoding="utf-8"))
    assert ask(STRANGER, OWNER) == 403


def test_with_no_list_installed_nobody_is_admitted_and_nginx_still_starts(edge):
    ask = edge(None)
    assert ask(EDGE, OWNER) == 403


def test_the_whitelist_covers_this_one_route_and_not_the_rest_of_the_site(edge):
    ask = edge(None)
    assert ask(EDGE, STRANGER, "/api/admin/overview") == 200
    assert ask(EDGE, STRANGER, "/api/presence/beat") == 200
