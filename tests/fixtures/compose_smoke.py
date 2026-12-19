"""Build the current tracked source and boot Compose without deployment access."""

import json
import os
from pathlib import Path
import subprocess
import tarfile
import time
import uuid

from psycopg.conninfo import conninfo_to_dict, make_conninfo

#: Run inside the stack's API container, which ships no tests/: price RTX 4090
#: (an invented rate) through the price book's admin calls, as
#: tests._db_helpers.publish_test_rates does, and publish the current slot.
_PUBLISH_RTX_4090 = """
from datetime import datetime, timedelta, timezone

import price_book
from db import pg_transaction

with pg_transaction() as conn:
    settings = price_book.settings_for_next_publish(conn)
slot = price_book.slot_on_or_before(datetime.now(timezone.utc), settings)
gpu = price_book.add_gpu_type("RTX 4090", 24, "PCIe", by="compose-smoke")
price_book.set_price_floor(gpu, price_book.MICROS_PER_CENT, by="compose-smoke")
price_book.record_market_reference(
    gpu,
    provider="compose-smoke",
    price_micros=490000,
    observed_on=slot.date() - timedelta(days=1),
    source_url="https://example.com/compose-smoke",
    by="compose-smoke",
)
for tier in price_book.TIERS:
    price_book.add_override(
        gpu,
        tier,
        "pin",
        490000,
        starts_at=slot - timedelta(days=1),
        expires_at=slot + timedelta(days=1),
        reason="compose smoke rate",
        by="compose-smoke",
    )
assert price_book.publish_slot(slot, published_by="compose-smoke")["published"]
"""


def run_compose_smoke(root: Path, scratch: Path, dsn: str) -> None:
    config = conninfo_to_dict(dsn)
    socket = Path(config["host"])
    # Only the security runner's disposable socket is mountable. No TCP DSN,
    # deployment environment, project volume or host Docker socket enters it.
    assert socket.is_absolute() and socket.parent.name.startswith("xcl-sec-pg-")
    assert config["dbname"].startswith("bootstrap_empty_")
    original_mode = socket.stat().st_mode & 0o777
    project = "xcelsior-smoke-" + uuid.uuid4().hex[:12]
    image = project + ":test"
    context = scratch / "context"
    context.mkdir()
    archive = scratch / "source.tar"
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    with tarfile.open(archive, "w") as stream:
        for name in filter(None, names):
            path = Path(name)
            if path.name.startswith(".env") or path.name == "agent-signing.key":
                continue
            source = root / path
            assert source.resolve().is_relative_to(root.resolve())
            stream.add(source, arcname=name, recursive=False)
    with tarfile.open(archive) as stream:
        stream.extractall(context, filter="data")
    config["host"] = "/acceptance-db"
    isolated_dsn = make_conninfo(**config)
    environment = {
        "CI": "1",
        "PYTHON_DOTENV_DISABLED": "1",
        "XCELSIOR_SKIP_DOTENV": "1",
        "XCELSIOR_ENV": "test",
        "XCELSIOR_DB_BACKEND": "postgres",
        "XCELSIOR_POSTGRES_DSN": isolated_dsn,
        "XCELSIOR_PG_DSN": isolated_dsn,
        "DATABASE_URL": isolated_dsn,
        "XCELSIOR_BG_TASKS": "false",
        "GUNICORN_WORKERS": "2",
        "XCELSIOR_API_TOKEN": "isolated-compose-token",
        "XCELSIOR_AUTH_CACHE_BACKEND": "memory",
        "XCELSIOR_NFS_REQUIRED": "false",
        "XCELSIOR_ALLOW_UNAUTH_AGENT": "0",
        # As in production: paid launches need the native scheduler to own the
        # queue, and the unset default is `paused`.
        "XCELSIOR_SCHEDULER_MODE": "active",
    }
    manifest = {
        "services": {
            "api": {
                "build": {"context": str(context)},
                "image": image,
                "network_mode": "none",
                "read_only": True,
                "cap_drop": ["ALL"],
                "security_opt": ["no-new-privileges:true"],
                "pids_limit": 256,
                "mem_limit": "1g",
                "cpus": 2,
                "environment": environment,
                "tmpfs": [
                    "/tmp:rw,nosuid,noexec,size=64m",
                    "/data:rw,nosuid,noexec,size=16m,uid=10001,gid=10001",
                ],
                "volumes": [
                    {
                        "type": "bind",
                        "source": str(socket),
                        "target": "/acceptance-db",
                        "read_only": True,
                    }
                ],
            }
        }
    }
    compose_file = scratch / "compose.json"
    compose_file.write_text(json.dumps(manifest))
    compose_file.chmod(0o600)
    # A fresh process environment also prevents COMPOSE_FILE/DOCKER_HOST and
    # interpolation from redirecting this smoke test to a deployment stack.
    child_env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}
    # A Docker client config with no login: the build pulls only public images,
    # and the operator's credential store is never read (a desktop one needs a
    # session bus this environment does not carry, and fails the build). A
    # config with no credential settings at all makes the CLI pick the
    # platform's store itself; naming an empty helper for one registry stops
    # that, and every registry then reads this file, which holds nothing.
    docker_config = scratch / "docker-config"
    docker_config.mkdir(mode=0o700)
    (docker_config / "config.json").write_text(json.dumps({"credHelpers": {"docker.io": ""}}))
    child_env["DOCKER_CONFIG"] = str(docker_config)
    base = ["docker", "compose", "--project-name", project, "-f", str(compose_file)]

    def command(*args, check=True, timeout=60):
        result = subprocess.run(
            list(args), cwd=scratch, env=child_env, capture_output=True, text=True, timeout=timeout
        )
        if check:
            assert result.returncode == 0, (result.stdout + result.stderr)[-6000:]
        return result

    try:
        command(*base, "build", timeout=480)
        socket.chmod(0o711)
        command(*base, "up", "-d", "--no-build", "--no-deps")
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            result = command(
                *base,
                "exec",
                "-T",
                "api",
                "curl",
                "-sf",
                "--max-time",
                "2",
                "http://127.0.0.1:9500/readyz",
                check=False,
            )
            if result.returncode == 0:
                break
            time.sleep(0.5)
        else:
            raise AssertionError(command(*base, "logs", check=False).stdout[-6000:])
        assert json.loads(result.stdout)["ok"]
        # Every customer launch is priced from the live price book, so this
        # stack prices the GPU it launches the way an admin does: a GPU type,
        # a floor, a market reference (an invented rate) and a publish.
        command(
            *base,
            "exec",
            "-T",
            "api",
            "python",
            "-c",
            _PUBLISH_RTX_4090,
        )
        command(
            *base,
            "exec",
            "-T",
            "api",
            "python",
            "-c",
            "from billing import get_billing_engine; "
            "get_billing_engine().deposit('anonymous', 10, description='Isolated Compose smoke')",
        )
        response = command(
            *base,
            "exec",
            "-T",
            "api",
            "curl",
            "-s",
            "--max-time",
            "15",
            "-w",
            "\n%{http_code}",
            "-H",
            "Content-Type: application/json",
            "-d",
            json.dumps({"name": project, "vram_needed_gb": 4, "gpu_model": "RTX 4090"}),
            "http://127.0.0.1:9500/instance",
        )
        body, _, status = response.stdout.rpartition("\n")
        assert status == "200", f"POST /instance answered {status}: {body[-2000:]}"
        job_id = json.loads(body)["instance"]["job_id"]
        import psycopg
        from control_plane.job_specs import validate_execution_spec

        with psycopg.connect(dsn) as conn:
            row = conn.execute(
                "SELECT phase,active_attempt_id,spec,spec_hash FROM jobs WHERE job_id=%s", (job_id,)
            ).fetchone()
        assert row and row[0] == "pending" and row[1] is None
        validate_execution_spec(row[2], row[3], require_admission=True)
    finally:
        try:
            command(*base, "down", "--volumes", "--remove-orphans")
            assert not command(*base, "ps", "--all", "--quiet").stdout.strip()
        finally:
            socket.chmod(original_mode)
            command("docker", "image", "rm", image, check=False)
