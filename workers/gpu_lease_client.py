"""Lease a shared GPU from the host's Xcelsior GPU broker.

One file, standard library only, so a provider's own services can copy it in.
The rules the broker applies are in ``api/docs/shared-gpu-scheduler.md``.

    from gpu_lease_client import gpu_lease

    with gpu_lease("batch", vram_mb=6000, holder="render:job-123") as lease:
        for frame in frames:
            if lease.should_yield():
                break            # stop at a clean point; requeue the rest
            render(frame)

A resident service declares its fixed share once and keeps the connection open:

    reservation = reserve(vram_mb=2200, holder="inference-service")

If the broker is not running (a host without the Xcelsior agent, or an older
agent), the lease is *unmanaged*: it is granted at once and never asked to
yield, and the agent, if any, sees the process as outside use. Set
``XCELSIOR_GPU_BROKER_REQUIRED=1`` to fail instead.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import time
from typing import Any, Iterator

log = logging.getLogger("gpu_lease_client")

SOCKET_PATH = os.environ.get("XCELSIOR_GPU_BROKER_SOCKET", "/run/xcelsior/gpu-broker.sock")


class LeaseError(RuntimeError):
    pass


class Lease:
    def __init__(self, sock: socket.socket | None, reply: dict[str, Any]) -> None:
        self._sock = sock
        self._file = sock.makefile("rwb") if sock else None
        self.reply = reply
        self.lease_id = reply.get("lease_id")
        self.managed = sock is not None

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        if not self._file:
            return {"ok": True, "state": "granted", "should_yield": False}
        self._file.write((json.dumps(request) + "\n").encode())
        self._file.flush()
        line = self._file.readline()
        if not line:
            raise LeaseError("the GPU broker closed the connection")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise LeaseError(reply.get("error") or "GPU broker refused the request")
        self.reply = reply
        return reply

    @property
    def state(self) -> str:
        return str(self.reply.get("state") or "")

    def poll(self) -> dict[str, Any]:
        return self._call({"op": "poll", "lease_id": self.lease_id})

    def should_yield(self) -> bool:
        """True once the broker asks for the GPU back. Stop at the next clean point.

        If the broker goes away mid-lease (the agent restarted), the work goes
        on unmanaged rather than failing; the next lease is managed again.
        """
        if not self.managed:
            return False
        try:
            return bool(self.poll().get("should_yield"))
        except (OSError, LeaseError, ValueError) as exc:
            log.warning("GPU broker lost mid-lease (%s); continuing unmanaged", exc)
            self.close()
            self.managed = False
            return False

    def wait_granted(self, timeout_s: float | None = None, interval_s: float = 1.0) -> None:
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        last_note = 0.0
        while self.state == "waiting":
            if deadline is not None and time.monotonic() >= deadline:
                raise LeaseError(f"GPU not granted within {timeout_s:.0f} s: {self.reply}")
            now = time.monotonic()
            if now - last_note >= 60:
                log.info(
                    "waiting for the GPU (%s, waited %s s)",
                    self.reply.get("class"),
                    self.reply.get("waited_s"),
                )
                last_note = now
            time.sleep(interval_s)
            self.poll()

    def release(self) -> None:
        if self._file and self.lease_id:
            try:
                self._call({"op": "release", "lease_id": self.lease_id})
            except (OSError, LeaseError, ValueError):
                pass
        self.close()

    def close(self) -> None:
        for closer in (self._file, self._sock):
            if closer is not None:
                with contextlib.suppress(OSError):
                    closer.close()
        self._file = None
        self._sock = None


def _connect() -> socket.socket | None:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(SOCKET_PATH)
        return sock
    except OSError as exc:
        sock.close()
        if os.environ.get("XCELSIOR_GPU_BROKER_REQUIRED", "").lower() in ("1", "true", "yes"):
            raise LeaseError(f"GPU broker unavailable at {SOCKET_PATH}: {exc}") from exc
        log.warning("GPU broker unavailable at %s (%s); running unmanaged", SOCKET_PATH, exc)
        return None


def _open(request: dict[str, Any]) -> Lease:
    sock = _connect()
    lease = Lease(sock, {"state": "granted", "should_yield": False})
    if sock is None:
        return lease
    reply = lease._call(request)
    lease.lease_id = reply.get("lease_id")
    return lease


def acquire(
    cls: str,
    *,
    vram_mb: int,
    holder: str,
    exclusive: bool = False,
    yieldable: bool = True,
    max_hold_s: float | None = None,
    container_ids: list[str] | None = None,
    wait: bool = True,
    timeout_s: float | None = None,
) -> Lease:
    lease = _open(
        {
            "op": "acquire",
            "class": cls,
            "vram_mb": int(vram_mb),
            "holder": holder,
            "exclusive": exclusive,
            "yieldable": yieldable,
            "max_hold_s": max_hold_s,
            "container_ids": container_ids or [],
        }
    )
    if wait:
        try:
            lease.wait_granted(timeout_s)
        except BaseException:
            lease.release()
            raise
    return lease


def reserve(*, vram_mb: int, holder: str, container_ids: list[str] | None = None) -> Lease:
    return _open(
        {
            "op": "reserve",
            "vram_mb": int(vram_mb),
            "holder": holder,
            "container_ids": container_ids or [],
        }
    )


@contextlib.contextmanager
def gpu_lease(cls: str, *, vram_mb: int, holder: str, **kwargs: Any) -> Iterator[Lease]:
    lease = acquire(cls, vram_mb=vram_mb, holder=holder, **kwargs)
    try:
        yield lease
    finally:
        lease.release()


def status() -> dict[str, Any] | None:
    sock = _connect()
    if sock is None:
        return None
    lease = Lease(sock, {})
    try:
        return lease._call({"op": "status"})
    finally:
        lease.close()
