"""GPU broker: the one scheduler that owns a shared GPU on a host.

Every workload on a shared card holds a lease from this broker while it uses
the GPU: the provider's own services and jobs, and Xcelsior's. The rules are in
``api/docs/shared-gpu-scheduler.md``; this module is their single
implementation. `GpuBroker` is the policy (pure, clock injected, no I/O);
`BrokerServer` serves it on a Unix socket so provider processes can lease
through ``gpu_lease_client.py``.

A process inside a granted lease is a host workload, not outside use. A compute
process with no lease is still outside use and still withholds the device.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import socket
import socketserver
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger("xcelsior.gpu_broker")

SOCKET_PATH = os.environ.get("XCELSIOR_GPU_BROKER_SOCKET", "/run/xcelsior/gpu-broker.sock")

CLASS_RANK = {"spot": 0, "batch": 1, "interactive": 2, "committed": 3}
# Seconds a lease has to give the GPU back once asked. Committed leases are
# never asked.
YIELD_GRACE_S = {"spot": 30.0, "batch": 120.0, "interactive": 30.0, "committed": 0.0}
# Aging lifts a waiting request at most to this rank: provider work that has
# waited long enough outranks serverless, never a renter's paid instance.
AGING_RANK_CAP = CLASS_RANK["interactive"]

PROVIDER = "provider"
XCELSIOR = "xcelsior"

WAITING = "waiting"
GRANTED = "granted"
YIELDING = "yielding"
OVERDUE = "overdue"
RELEASED = "released"
HOLDING = (GRANTED, YIELDING, OVERDUE)


class BrokerError(ValueError):
    """A request the broker refuses outright (bad arguments, reservation cap)."""


@dataclass
class Lease:
    lease_id: str
    holder: str
    kind: str  # "reservation" or "work"
    cls: str
    vram_mb: int
    side: str
    exclusive: bool = False
    yieldable: bool = True
    max_hold_s: float | None = None
    requested_at: float = 0.0
    granted_at: float | None = None
    yield_requested_at: float | None = None
    yield_reason: str = ""
    state: str = WAITING
    pids: set[int] = field(default_factory=set)
    container_ids: set[str] = field(default_factory=set)
    warned_steps: int = 0

    @property
    def rank(self) -> int:
        return CLASS_RANK[self.cls]

    def public(self, now: float) -> dict[str, Any]:
        out: dict[str, Any] = {
            "lease_id": self.lease_id,
            "holder": self.holder,
            "kind": self.kind,
            "class": self.cls,
            "side": self.side,
            "vram_mb": self.vram_mb,
            "exclusive": self.exclusive,
            "yieldable": self.yieldable,
            "state": self.state,
        }
        if self.state == WAITING:
            out["waited_s"] = round(now - self.requested_at, 1)
        if self.granted_at is not None and self.state in HOLDING:
            out["held_s"] = round(now - self.granted_at, 1)
        if self.yield_requested_at is not None and self.state in (YIELDING, OVERDUE):
            out["yield_deadline_s"] = round(
                self.yield_requested_at + YIELD_GRACE_S[self.cls] - now, 1
            )
            out["yield_reason"] = self.yield_reason
        return out


@dataclass(frozen=True)
class Action:
    """Something the broker decided that its host must carry out or record."""

    kind: str  # "grant", "yield", "overdue", "stop", "starving"
    lease_id: str
    holder: str
    side: str
    detail: str = ""


class GpuBroker:
    """The sharing rules for one GPU. Not thread-safe; the server serialises calls."""

    def __init__(
        self,
        total_vram_mb: int,
        *,
        max_reserved_fraction: float = 0.30,
        aging_s: float = 600.0,
        batch_max_hold_s: float = 5400.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if total_vram_mb <= 0:
            raise BrokerError("total_vram_mb must be positive")
        if not 0 <= max_reserved_fraction < 1:
            raise BrokerError("max_reserved_fraction must be in [0, 1)")
        self.total_vram_mb = int(total_vram_mb)
        self.max_reserved_mb = int(total_vram_mb * max_reserved_fraction)
        self.aging_s = float(aging_s)
        self.batch_max_hold_s = float(batch_max_hold_s)
        self.clock = clock
        self.draining = False
        self.leases: dict[str, Lease] = {}
        self._ids = itertools.count(1)

    # ── Requests ──────────────────────────────────────────────────────

    def reserve(self, holder: str, vram_mb: int, *, side: str = PROVIDER) -> Lease:
        """A resident service's fixed share. Granted at once or refused, never queued."""
        vram_mb = self._vram(vram_mb)
        reserved = self.reserved_mb()
        if reserved + vram_mb > self.max_reserved_mb:
            raise BrokerError(
                f"reservation of {vram_mb} MiB would bring reservations to "
                f"{reserved + vram_mb} MiB, over the {self.max_reserved_mb} MiB cap"
            )
        now = self.clock()
        lease = Lease(
            lease_id=self._next_id(),
            holder=holder,
            kind="reservation",
            cls="committed",
            vram_mb=vram_mb,
            side=side,
            yieldable=False,
            requested_at=now,
            granted_at=now,
            state=GRANTED,
        )
        self.leases[lease.lease_id] = lease
        return lease

    def request(
        self,
        holder: str,
        cls: str,
        vram_mb: int,
        *,
        side: str = PROVIDER,
        exclusive: bool = False,
        yieldable: bool = True,
        max_hold_s: float | None = None,
    ) -> Lease:
        """Ask for work time on the GPU. The lease waits until `tick` grants it."""
        if cls not in CLASS_RANK:
            raise BrokerError(f"unknown class {cls!r}; one of {sorted(CLASS_RANK)}")
        if side not in (PROVIDER, XCELSIOR):
            raise BrokerError(f"unknown side {side!r}")
        vram_mb = self._vram(vram_mb)
        if vram_mb > self.claimable_vram_mb():
            raise BrokerError(
                f"{vram_mb} MiB is more than this GPU can ever give work "
                f"({self.claimable_vram_mb()} MiB after reservations)"
            )
        if cls == "batch" and max_hold_s is None:
            max_hold_s = self.batch_max_hold_s
        if not yieldable and max_hold_s is None:
            raise BrokerError("a lease that cannot yield must declare max_hold_s")
        lease = Lease(
            lease_id=self._next_id(),
            holder=holder,
            kind="work",
            cls=cls,
            vram_mb=vram_mb,
            side=side,
            exclusive=bool(exclusive),
            yieldable=bool(yieldable),
            max_hold_s=max_hold_s,
            requested_at=self.clock(),
        )
        self.leases[lease.lease_id] = lease
        return lease

    def release(self, lease_id: str) -> bool:
        lease = self.leases.pop(lease_id, None)
        if lease is None:
            return False
        lease.state = RELEASED
        return True

    def should_yield(self, lease_id: str) -> bool:
        lease = self.leases.get(lease_id)
        return bool(lease and lease.state in (YIELDING, OVERDUE))

    def set_draining(self, draining: bool) -> None:
        """Provider takes the card back from committed work by not admitting more."""
        self.draining = bool(draining)

    # ── Accounting ────────────────────────────────────────────────────

    def reserved_mb(self) -> int:
        return sum(lease.vram_mb for lease in self._held() if lease.kind == "reservation")

    def claimable_vram_mb(self) -> int:
        """What work leases may ever use: the card minus its reservations."""
        return self.total_vram_mb - self.reserved_mb()

    def used_mb(self) -> int:
        return sum(lease.vram_mb for lease in self._held())

    def owner_busy(self) -> bool:
        """A provider lease ignored a request to yield; new Xcelsior work stays away."""
        return any(
            lease.state == OVERDUE and lease.side == PROVIDER for lease in self.leases.values()
        )

    def effective_rank(self, lease: Lease, now: float | None = None) -> int:
        if lease.state != WAITING or self.aging_s <= 0:
            return lease.rank
        now = self.clock() if now is None else now
        steps = int((now - lease.requested_at) // self.aging_s)
        if lease.rank >= AGING_RANK_CAP:
            return lease.rank
        return min(lease.rank + steps, AGING_RANK_CAP)

    def holder_of_pid(self, pid: int) -> Lease | None:
        for lease in self._held():
            if pid in lease.pids:
                return lease
        return None

    def holder_of_container(self, container_id: str) -> Lease | None:
        for lease in self._held():
            if any(
                container_id.startswith(c) or c.startswith(container_id)
                for c in lease.container_ids
            ):
                return lease
        return None

    # ── The scheduling step ───────────────────────────────────────────

    def tick(self) -> list[Action]:
        """Apply the rules once: expire holds, mark overdue yields, grant or preempt."""
        now = self.clock()
        actions: list[Action] = []
        actions += self._expire_holds(now)
        actions += self._mark_overdue(now)
        actions += self._schedule(now)
        actions += self._starvation_warnings(now)
        return actions

    def _expire_holds(self, now: float) -> list[Action]:
        out = []
        for lease in self._held():
            if (
                lease.kind == "work"
                and lease.state == GRANTED
                and lease.max_hold_s is not None
                and lease.granted_at is not None
                and now - lease.granted_at >= lease.max_hold_s
            ):
                out.append(self._ask_to_yield(lease, now, "maximum hold reached; request again"))
        return out

    def _mark_overdue(self, now: float) -> list[Action]:
        out = []
        for lease in list(self.leases.values()):
            if lease.state != YIELDING or lease.yield_requested_at is None:
                continue
            if now - lease.yield_requested_at < YIELD_GRACE_S[lease.cls]:
                continue
            lease.state = OVERDUE
            if lease.side == XCELSIOR:
                # Xcelsior's own container: the agent stops it, as for spot.
                out.append(Action("stop", lease.lease_id, lease.holder, lease.side))
            else:
                # Provider work is never killed; the device reads owner_busy.
                out.append(
                    Action(
                        "overdue",
                        lease.lease_id,
                        lease.holder,
                        lease.side,
                        f"did not yield within {YIELD_GRACE_S[lease.cls]:.0f} s",
                    )
                )
        return out

    def _waiting(self, now: float) -> list[Lease]:
        waiting = [lease for lease in self.leases.values() if lease.state == WAITING]
        waiting.sort(key=lambda lease: (-self.effective_rank(lease, now), lease.requested_at))
        return waiting

    def _fits(self, lease: Lease, without: set[str] = frozenset()) -> bool:  # type: ignore[assignment]
        holding = [h for h in self._held() if h.lease_id not in without]
        work = [h for h in holding if h.kind == "work"]
        if lease.exclusive and work:
            return False
        if any(h.exclusive for h in work):
            return False
        used = sum(h.vram_mb for h in holding)
        return used + lease.vram_mb <= self.total_vram_mb

    def _admissible(self, lease: Lease) -> bool:
        # Draining refuses new committed work; everything else may still run.
        return not (self.draining and lease.cls == "committed")

    def _victims(self, lease: Lease, rank: int) -> list[Lease] | None:
        """The fewest lower-ranked yieldable leases whose departure lets `lease` fit."""
        candidates = [
            h
            for h in self._held()
            if h.kind == "work"
            and h.yieldable
            and h.cls != "committed"
            and h.rank < rank
            and h.state in (GRANTED, YIELDING)
        ]
        # Lowest rank first, then the newest grant (ties: the later request).
        candidates.sort(key=lambda h: (h.rank, -(h.granted_at or 0.0), -int(h.lease_id[3:])))
        chosen: set[str] = set()
        if self._fits(lease):
            return []
        for victim in candidates:
            chosen.add(victim.lease_id)
            if self._fits(lease, chosen):
                return [h for h in candidates if h.lease_id in chosen]
        return None

    def _schedule(self, now: float) -> list[Action]:
        out: list[Action] = []
        head_rank: int | None = None
        for lease in self._waiting(now):
            rank = self.effective_rank(lease, now)
            if not self._admissible(lease):
                continue
            if head_rank is not None and lease.rank >= head_rank:
                # No backfill that the blocked head could not later preempt.
                continue
            if self._fits(lease):
                lease.state = GRANTED
                lease.granted_at = now
                out.append(Action("grant", lease.lease_id, lease.holder, lease.side))
                continue
            victims = self._victims(lease, rank)
            if victims:
                for victim in victims:
                    if victim.state == GRANTED:
                        out.append(self._ask_to_yield(victim, now, f"needed by {lease.holder}"))
                # What the victims free is this request's; nothing backfills it.
                break
            if head_rank is None:
                head_rank = rank
        return out

    def _starvation_warnings(self, now: float) -> list[Action]:
        out = []
        if self.aging_s <= 0:
            return out
        for lease in self.leases.values():
            if lease.state != WAITING:
                continue
            steps = int((now - lease.requested_at) // self.aging_s)
            if steps > lease.warned_steps:
                lease.warned_steps = steps
                blockers = ", ".join(
                    f"{h.holder} ({h.cls}, {h.state})" for h in self._held() if h.kind == "work"
                )
                out.append(
                    Action(
                        "starving",
                        lease.lease_id,
                        lease.holder,
                        lease.side,
                        f"waited {now - lease.requested_at:.0f} s; holding: {blockers or 'reservations only'}",
                    )
                )
        return out

    def _ask_to_yield(self, lease: Lease, now: float, reason: str) -> Action:
        lease.state = YIELDING
        lease.yield_requested_at = now
        lease.yield_reason = reason
        return Action("yield", lease.lease_id, lease.holder, lease.side, reason)

    # ── Reporting ─────────────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        now = self.clock()
        held = self._held()
        return {
            "total_vram_mb": self.total_vram_mb,
            "reserved_mb": self.reserved_mb(),
            "claimable_vram_mb": self.claimable_vram_mb(),
            "used_mb": self.used_mb(),
            "draining": self.draining,
            "owner_busy": self.owner_busy(),
            "leases": [lease.public(now) for lease in held],
            "waiting": [
                {**lease.public(now), "effective_rank": self.effective_rank(lease, now)}
                for lease in self._waiting(now)
            ],
        }

    def host_workloads(self) -> dict[str, Any]:
        """The per-device summary the agent reports with each observation."""
        held = [lease for lease in self._held() if lease.side == PROVIDER]
        return {
            "leases": len(held),
            "vram_mb": sum(lease.vram_mb for lease in held),
            "reserved_mb": self.reserved_mb(),
            "owner_busy": self.owner_busy(),
            "draining": self.draining,
        }

    # ── Helpers ───────────────────────────────────────────────────────

    def _held(self) -> list[Lease]:
        return [lease for lease in self.leases.values() if lease.state in HOLDING]

    def _next_id(self) -> str:
        return f"gl-{next(self._ids)}"

    @staticmethod
    def _vram(vram_mb: Any) -> int:
        try:
            value = int(vram_mb)
        except (TypeError, ValueError):
            raise BrokerError("vram_mb must be an integer") from None
        if value <= 0:
            raise BrokerError("vram_mb must be positive")
        return value


# ── Socket server ─────────────────────────────────────────────────────


def _peer_pid(sock: socket.socket) -> int | None:
    try:
        creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        pid, _uid, _gid = struct.unpack("3i", creds)
        return pid
    except (OSError, AttributeError):
        return None


class _Handler(socketserver.StreamRequestHandler):
    server: "BrokerServer"

    def handle(self) -> None:
        mine: set[str] = set()
        pid = _peer_pid(self.request)
        try:
            for raw in self.rfile:
                try:
                    request = json.loads(raw)
                    if not isinstance(request, dict):
                        raise BrokerError("request must be a JSON object")
                    reply = self.server.dispatch(request, pid, mine)
                except (BrokerError, ValueError, KeyError) as exc:
                    reply = {"ok": False, "error": str(exc)}
                self.wfile.write((json.dumps(reply) + "\n").encode())
                self.wfile.flush()
        finally:
            # A lease lives as long as the connection that took it.
            with self.server.lock:
                for lease_id in mine:
                    self.server.broker.release(lease_id)
                self.server.broker.tick()


class BrokerServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        broker: GpuBroker,
        path: str = SOCKET_PATH,
        *,
        on_action: Callable[[Action], None] | None = None,
        group_gid: int | None = None,
    ) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        self.broker = broker
        self.lock = threading.RLock()
        self.on_action = on_action or (lambda action: None)
        super().__init__(path, _Handler)
        os.chmod(path, 0o660)
        if group_gid is not None:
            os.chown(path, -1, group_gid)
        self.path = path

    def step(self) -> list[Action]:
        with self.lock:
            actions = self.broker.tick()
        for action in actions:
            log.info(
                "gpu broker %s %s (%s) %s", action.kind, action.holder, action.side, action.detail
            )
            self.on_action(action)
        return actions

    def dispatch(self, request: dict, pid: int | None, mine: set[str]) -> dict:
        op = request.get("op")
        with self.lock:
            broker = self.broker
            if op == "status":
                return {"ok": True, **broker.status()}
            if op == "reserve":
                lease = broker.reserve(str(request["holder"]), request["vram_mb"])
            elif op == "acquire":
                lease = broker.request(
                    str(request["holder"]),
                    str(request.get("class") or "batch"),
                    request["vram_mb"],
                    exclusive=bool(request.get("exclusive", False)),
                    yieldable=bool(request.get("yieldable", True)),
                    max_hold_s=request.get("max_hold_s"),
                )
            elif op in ("poll", "release"):
                lease_id = str(request["lease_id"])
                if lease_id not in mine:
                    raise BrokerError("not your lease")
                if op == "release":
                    mine.discard(lease_id)
                    broker.release(lease_id)
                    broker.tick()
                    return {"ok": True, "state": RELEASED}
                lease = broker.leases.get(lease_id)
                if lease is None:
                    raise BrokerError("lease ended")
            else:
                raise BrokerError(f"unknown op {op!r}")
            if op in ("reserve", "acquire"):
                mine.add(lease.lease_id)
                if pid:
                    lease.pids.add(pid)
                for cid in request.get("container_ids") or []:
                    lease.container_ids.add(str(cid))
            broker.tick()
            now = broker.clock()
            reply = {
                "ok": True,
                **lease.public(now),
                "should_yield": broker.should_yield(lease.lease_id),
            }
            if lease.state == WAITING:
                reply["effective_rank"] = broker.effective_rank(lease, now)
            return reply

    def serve_in_background(self, tick_s: float = 1.0) -> threading.Thread:
        def ticker() -> None:
            while True:
                time.sleep(tick_s)
                try:
                    self.step()
                except Exception:  # noqa: BLE001 - the broker must keep ticking
                    log.exception("gpu broker tick failed")

        threading.Thread(target=ticker, name="gpu-broker-tick", daemon=True).start()
        thread = threading.Thread(target=self.serve_forever, name="gpu-broker", daemon=True)
        thread.start()
        return thread
