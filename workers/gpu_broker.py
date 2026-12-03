"""GPU broker: the one scheduler that owns a shared GPU on a host.

Every workload on a shared card holds a lease from this broker while it uses
the GPU: the provider's own services and jobs, and Xcelsior's. The rules are in
``api/docs/shared-gpu-scheduler.md``; this module is their single
implementation. `GpuBroker` is the policy (pure, clock injected, no I/O);
`BrokerServer` serves it on a Unix socket so provider processes can lease
through ``gpu_lease_client.py``; `HostBroker` is what the worker agent runs:
the host's declared workloads, process attribution and Xcelsior's own leases.

A process inside a granted lease is a host workload, not outside use. A compute
process with no lease is still outside use and still withholds the device.
"""

from __future__ import annotations

import grp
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
from typing import Any, Callable, Iterable

log = logging.getLogger("xcelsior.gpu_broker")

SOCKET_PATH = os.environ.get("XCELSIOR_GPU_BROKER_SOCKET", "/run/xcelsior/gpu-broker.sock")

CLASS_RANK = {"spot": 0, "batch": 1, "interactive": 2, "committed": 3}
# Seconds a lease has to give the GPU back once asked. Committed leases are
# never asked.
YIELD_GRACE_S = {"spot": 30.0, "batch": 120.0, "interactive": 30.0, "committed": 0.0}
# Aging lifts a waiting request at most to this rank: provider work that has
# waited long enough outranks serverless, never a renter's paid instance.
AGING_RANK_CAP = CLASS_RANK["interactive"]
# How long a granted lease keeps the rank it was granted at, by class, unless
# the request names its own ``max_hold_s``. Batch: the render chunk bound.
# Interactive: a serverless worker that never scales to zero still rotates.
# Spot: aging got it the card; it keeps it this long, then it is spot again.
DEFAULT_HOLD_S = {"batch": 5400.0, "interactive": 1800.0}

PROVIDER = "provider"
XCELSIOR = "xcelsior"

WAITING = "waiting"
GRANTED = "granted"
YIELDING = "yielding"
OVERDUE = "overdue"
RELEASED = "released"
HOLDING = (GRANTED, YIELDING, OVERDUE)


# A host may reserve at most this share of a card for its resident services:
# what is left is what it sells, and a card that is mostly reserved is not shared.
MAX_RESERVED_FRACTION_LIMIT = 0.75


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
    granted_rank: int | None = None
    # What the processes attributed to it hold now (reservations and observed
    # work); None until the agent has listed the GPU's processes.
    observed_mb: int | None = None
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
        if self.observed_mb is not None:
            out["observed_mb"] = self.observed_mb
        return out

    @property
    def is_work(self) -> bool:
        """Work time on the card: a leased request, or a declared workload seen running."""
        return self.kind in ("work", "observed")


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
        batch_max_hold_s: float = DEFAULT_HOLD_S["batch"],
        interactive_max_hold_s: float = DEFAULT_HOLD_S["interactive"],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if total_vram_mb <= 0:
            raise BrokerError("total_vram_mb must be positive")
        if not 0 <= max_reserved_fraction <= MAX_RESERVED_FRACTION_LIMIT:
            raise BrokerError(
                f"max_reserved_fraction must be in [0, {MAX_RESERVED_FRACTION_LIMIT}]"
            )
        self.total_vram_mb = int(total_vram_mb)
        self.max_reserved_mb = int(total_vram_mb * max_reserved_fraction)
        self.aging_s = float(aging_s)
        self.batch_max_hold_s = float(batch_max_hold_s)
        self.interactive_max_hold_s = float(interactive_max_hold_s)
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
        if max_hold_s is None and yieldable:
            max_hold_s = {
                "batch": self.batch_max_hold_s,
                "interactive": self.interactive_max_hold_s,
                "spot": self.aging_s,
            }.get(cls)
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

    def adopt(
        self, holder: str, cls: str, vram_mb: int, *, side: str = XCELSIOR, exclusive: bool = False
    ) -> Lease:
        """Record work that is already running (an agent restart), granted as it stands."""
        lease = self.request(holder, cls, vram_mb, side=side, exclusive=exclusive)
        lease.state = GRANTED
        lease.granted_at = self.clock()
        lease.granted_rank = lease.rank
        return lease

    def sync_observed(self, active: dict[str, int]) -> None:
        """Declared provider workloads seen running now, by holder, with the VRAM they hold.

        A declared workload does not lease for itself: the broker cannot ask it
        to yield, so it is work that is never preempted, counted at what it
        holds, for as long as it is seen. Work that leases does better.
        """
        now = self.clock()
        current = {
            lease.holder: lease for lease in self.leases.values() if lease.kind == "observed"
        }
        for holder, lease in current.items():
            if holder not in active:
                self.release(lease.lease_id)
        for holder, vram_mb in active.items():
            lease = current.get(holder)
            if lease is None:
                lease = Lease(
                    lease_id=self._next_id(),
                    holder=holder,
                    kind="observed",
                    cls="batch",
                    vram_mb=max(1, int(vram_mb)),
                    side=PROVIDER,
                    yieldable=False,
                    requested_at=now,
                    granted_at=now,
                    granted_rank=CLASS_RANK["batch"],
                    state=GRANTED,
                )
                self.leases[lease.lease_id] = lease
            lease.vram_mb = max(1, int(vram_mb))
            lease.observed_mb = int(vram_mb)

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
        """New Xcelsior work stays away: a provider lease ignored a request to
        yield or outran its declared hold, or a resident service holds more than
        it reserved."""
        return any(
            (lease.state == OVERDUE and lease.side == PROVIDER)
            or (
                lease.kind == "reservation"
                and lease.observed_mb is not None
                and lease.observed_mb > lease.vram_mb
            )
            for lease in self.leases.values()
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
        """A lease that cannot yield and outruns the hold it declared is overdue.

        A yieldable lease past its hold is not asked to stop: it loses the rank
        it was granted at, and yields to the next request that needs the card
        (`_preemptible`).
        """
        out = []
        for lease in self._held():
            if (
                lease.kind == "work"
                and not lease.yieldable
                and lease.state == GRANTED
                and lease.max_hold_s is not None
                and lease.granted_at is not None
                and now - lease.granted_at >= lease.max_hold_s
            ):
                lease.state = OVERDUE
                detail = f"held past its declared {lease.max_hold_s:.0f} s"
                kind = "stop" if lease.side == XCELSIOR else "overdue"
                out.append(Action(kind, lease.lease_id, lease.holder, lease.side, detail))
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
        work = [h for h in holding if h.is_work]
        if lease.exclusive and work:
            return False
        if any(h.exclusive for h in work):
            return False
        used = sum(h.vram_mb for h in holding)
        return used + lease.vram_mb <= self.total_vram_mb

    def _admissible(self, lease: Lease) -> bool:
        # Draining refuses new committed work; everything else may still run.
        return not (self.draining and lease.cls == "committed")

    def _protected(self, lease: Lease, now: float) -> bool:
        """Whether a granted lease still holds the rank it was granted at."""
        if lease.max_hold_s is None or lease.granted_at is None:
            return True
        return now - lease.granted_at < lease.max_hold_s

    def _preemptible(self, victim: Lease, requester: Lease, rank: int, now: float) -> bool:
        """Rule 3 with rules 4 and 5: who may ask whom to yield.

        Within its hold a lease yields only to a request that outranks the rank
        it was granted at, and aging lifts a request over another class only, so
        two renders never take turns every `aging_s`. Past its hold a lease
        yields to any request at least its class's rank, which is how a waiting
        render and a serverless worker that never scales to zero take turns.
        """
        if not (
            victim.kind == "work"
            and victim.yieldable
            and victim.cls != "committed"
            and victim.state in (GRANTED, YIELDING)
        ):
            return False
        if self._protected(victim, now):
            granted = victim.granted_rank if victim.granted_rank is not None else victim.rank
            return rank > granted and requester.cls != victim.cls
        return rank >= victim.rank

    def _victims(self, lease: Lease, rank: int) -> list[Lease] | None:
        """The fewest yieldable leases, lowest rank first, whose departure lets `lease` fit."""
        now = self.clock()
        candidates = [h for h in self._held() if self._preemptible(h, lease, rank, now)]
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
                lease.granted_rank = rank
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
                    f"{h.holder} ({h.kind}, {h.cls}, {h.state})" for h in self._held() if h.is_work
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
            # Provider work running that the broker cannot ask to yield: an
            # exclusive start would only wait on it.
            "unyielding_mb": sum(
                lease.vram_mb for lease in held if lease.is_work and not lease.yieldable
            ),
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
                self.server.tick_locked()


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
            try:
                os.chown(path, -1, group_gid)
            except PermissionError:
                # The service user is not in the group: only it and root may
                # lease, which is safe, and the host can be fixed while it runs.
                log.warning(
                    "cannot give %s to gid %d: add the service user to that group", path, group_gid
                )
        self.path = path

    def step(self) -> list[Action]:
        with self.lock:
            return self.tick_locked()

    def tick_locked(self) -> list[Action]:
        """One scheduling step; the caller holds `lock`. Every decision reaches `on_action`,
        which must not block: it runs under the lock."""
        actions = self.broker.tick()
        for action in actions:
            log.log(
                logging.DEBUG if action.kind == "grant" else logging.INFO,
                "gpu broker %s %s (%s) %s",
                action.kind,
                action.holder,
                action.side,
                action.detail,
            )
            try:
                self.on_action(action)
            except Exception:  # noqa: BLE001 - a failed handler must not stall scheduling
                log.exception("gpu broker action handler failed for %s", action)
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
                    self.tick_locked()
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
            self.tick_locked()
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


# ── The host side: what the worker agent runs ─────────────────────────

#: The host's sharing contract, written by the host's owner.
HOST_CONFIG_PATH = "/etc/xcelsior/gpu-broker.json"
#: Members of this group may lease; the socket is not world-writable.
SOCKET_GROUP = "xcelsior-gpu"
_MATCH_KEYS = ("container_name", "comm", "argv0_prefix")
_CONFIG_KEYS = {
    "max_reserved_fraction",
    "aging_s",
    "batch_max_hold_s",
    "interactive_max_hold_s",
    "draining",
    "declared",
}


@dataclass(frozen=True)
class Declared:
    """A provider workload named in the host config, recognised by its processes.

    ``reservation``: a resident service, counted at ``vram_mb`` always. ``work``:
    a provider job that does not lease for itself, counted at what it holds
    while it runs and never preempted (the broker has no way to ask it).
    """

    holder: str
    kind: str
    vram_mb: int
    container_name: str = ""
    comm: str = ""
    argv0_prefix: str = ""

    def matches(self, proc: "ProcessFacts") -> bool:
        if self.container_name:
            return proc.container_name == self.container_name
        if self.comm:
            return proc.container_id == "" and proc.comm == self.comm
        return proc.container_id == "" and proc.argv0.startswith(self.argv0_prefix)


@dataclass(frozen=True)
class ProcessFacts:
    """One compute process on the GPU, as the agent read it from /proc and Docker."""

    pid: int
    vram_mb: int
    container_id: str = ""
    container_name: str = ""
    comm: str = ""
    argv0: str = ""
    ancestors: tuple[int, ...] = ()


def load_host_config(path: str = HOST_CONFIG_PATH) -> dict[str, Any]:
    """The host's sharing contract. Missing file: no declared workloads, default rules."""
    try:
        with open(path) as fh:
            raw = json.load(fh)
    except FileNotFoundError:
        return {"declared": []}
    except (OSError, ValueError) as exc:
        raise BrokerError(f"{path} is unreadable: {exc}") from exc
    return parse_host_config(raw)


def parse_host_config(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) - _CONFIG_KEYS:
        raise BrokerError(f"host config keys must be among {sorted(_CONFIG_KEYS)}")
    declared: list[Declared] = []
    holders: set[str] = set()
    for entry in raw.get("declared") or []:
        if not isinstance(entry, dict):
            raise BrokerError("each declared workload is an object")
        holder = str(entry.get("holder") or "").strip()
        kind = entry.get("kind", "reservation")
        match = entry.get("match")
        if (
            not holder
            or holder in holders
            or kind not in ("reservation", "work")
            or not isinstance(match, dict)
            or len(match) != 1
            or next(iter(match)) not in _MATCH_KEYS
            or not str(next(iter(match.values())) or "").strip()
        ):
            raise BrokerError(
                f"declared workload {holder or entry!r}: needs a unique holder, kind "
                f"reservation|work and exactly one match of {_MATCH_KEYS}"
            )
        vram_mb = entry.get("vram_mb", 0)
        if type(vram_mb) is not int or vram_mb < (1 if kind == "reservation" else 0):
            raise BrokerError(f"declared workload {holder!r}: vram_mb must be an integer")
        key, value = next(iter(match.items()))
        declared.append(Declared(holder=holder, kind=kind, vram_mb=vram_mb, **{key: str(value)}))
        holders.add(holder)
    config: dict[str, Any] = {"declared": declared, "draining": bool(raw.get("draining", False))}
    for key in ("max_reserved_fraction", "aging_s", "batch_max_hold_s", "interactive_max_hold_s"):
        if key in raw:
            value = raw[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise BrokerError(f"{key} must be a non-negative number")
            config[key] = float(value)
    return config


class HostBroker:
    """The broker for one GPU on this host, as the worker agent runs it.

    Owns the policy (`GpuBroker`), the socket provider processes lease through
    (`BrokerServer`), the host's declared workloads, and Xcelsior's own leases,
    one per job. `classify` is the attribution `gpu_outside_use` relies on.
    """

    def __init__(
        self,
        *,
        gpu_uuid: str,
        total_vram_mb: int,
        config: dict[str, Any],
        socket_path: str = SOCKET_PATH,
        on_action: Callable[[Action], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        serve: bool = True,
    ) -> None:
        self.gpu_uuid = gpu_uuid
        rules = {
            key: config[key]
            for key in (
                "max_reserved_fraction",
                "aging_s",
                "batch_max_hold_s",
                "interactive_max_hold_s",
            )
            if key in config
        }
        self.broker = GpuBroker(total_vram_mb, clock=clock, **rules)
        self.broker.set_draining(bool(config.get("draining")))
        self.declared: list[Declared] = list(config.get("declared") or [])
        self._reservations: dict[str, str] = {}
        for item in self.declared:
            if item.kind == "reservation":
                self._reservations[item.holder] = self.broker.reserve(
                    item.holder, item.vram_mb
                ).lease_id
        self._jobs: dict[str, str] = {}
        self._on_action = on_action or (lambda action: None)
        self.server: BrokerServer | None = None
        self.lock = threading.RLock()
        if serve:
            gid = None
            try:
                gid = grp.getgrnam(SOCKET_GROUP).gr_gid
            except KeyError:
                log.warning("group %s does not exist; only root may lease", SOCKET_GROUP)
            self.server = BrokerServer(
                self.broker, socket_path, on_action=self._on_action, group_gid=gid
            )
            self.lock = self.server.lock

    def start(self, tick_s: float = 1.0) -> None:
        if self.server is not None:
            self.server.serve_in_background(tick_s)

    def tick(self) -> list[Action]:
        with self.lock:
            if self.server is not None:
                return self.server.tick_locked()
            actions = self.broker.tick()
            for action in actions:
                self._on_action(action)
            return actions

    # ── Attribution ───────────────────────────────────────────────────

    def classify(
        self, processes: Iterable[ProcessFacts]
    ) -> tuple[list[ProcessFacts], dict[str, list[ProcessFacts]]]:
        """Split GPU processes the agent did not start into outside use and host workloads.

        A process belongs to a granted lease when it, or an ancestor, took the
        lease over the socket, or runs in a container the lease names; or to a
        declared workload whose match it meets. Anything else is outside use,
        and so is declared work running beside an exclusive Xcelsior lease: the
        renter was promised the card less its reservations. Declared work seen
        running is recorded as observed work, at the VRAM it holds.
        """
        outside: list[ProcessFacts] = []
        attributed: dict[str, list[ProcessFacts]] = {}
        observed: dict[str, int] = {}
        with self.lock:
            held = [
                lease
                for lease in self.broker.leases.values()
                if lease.state in HOLDING and lease.kind != "observed"
            ]
            exclusive_xcelsior = any(lease.exclusive and lease.side == XCELSIOR for lease in held)
            for proc in processes:
                lease = self._leased(proc, held)
                if lease is not None:
                    attributed.setdefault(lease.holder, []).append(proc)
                    continue
                item = next((d for d in self.declared if d.matches(proc)), None)
                if item is None or (item.kind == "work" and exclusive_xcelsior):
                    outside.append(proc)
                    continue
                attributed.setdefault(item.holder, []).append(proc)
                if item.kind == "work":
                    observed[item.holder] = observed.get(item.holder, 0) + proc.vram_mb
            self.broker.sync_observed(observed)
            for holder, lease_id in self._reservations.items():
                lease = self.broker.leases.get(lease_id)
                if lease is not None:
                    lease.observed_mb = sum(p.vram_mb for p in attributed.get(holder, []))
        return outside, attributed

    @staticmethod
    def _leased(proc: ProcessFacts, held: list[Lease]) -> Lease | None:
        lineage = {proc.pid, *proc.ancestors}
        for lease in held:
            if lease.pids & lineage:
                return lease
            if proc.container_id and any(
                proc.container_id.startswith(c) or c.startswith(proc.container_id)
                for c in lease.container_ids
                if c
            ):
                return lease
        return None

    # ── Xcelsior's own leases ─────────────────────────────────────────

    def acquire_for_job(
        self,
        job_id: str,
        *,
        cls: str,
        vram_mb: int | None,
        exclusive: bool,
        timeout_s: float,
        cancelled: Callable[[], bool] = lambda: False,
        poll_s: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Lease:
        """Queue a lease for an Xcelsior job and wait until it is granted.

        An exclusive lease asks for everything work may use; a shared one for
        the VRAM its engine is told to stay within. Raises BrokerError when the
        broker refuses it or it is not granted within `timeout_s`; the request
        is withdrawn then, so it does not hold a place it will not use.
        """
        holder = f"xcelsior:{job_id}"
        with self.lock:
            self._release_job_locked(job_id)
            size = self.broker.claimable_vram_mb() if exclusive or not vram_mb else int(vram_mb)
            # Committed leases are never asked to yield (rule 3); the rest stop when asked.
            lease = self.broker.request(holder, cls, size, side=XCELSIOR, exclusive=exclusive)
            self._jobs[job_id] = lease.lease_id
            self._tick_locked()
        waited = 0.0
        while True:
            with self.lock:
                if lease.state in HOLDING:
                    return lease
                if lease.lease_id not in self.broker.leases:
                    raise BrokerError("the lease was withdrawn while waiting")
                if waited >= timeout_s or cancelled():
                    self._release_job_locked(job_id)
                    self._tick_locked()
                    raise BrokerError(
                        f"GPU not granted within {waited:.0f} s; holding it: "
                        + (
                            ", ".join(
                                f"{h.holder} ({h.cls}, {h.state})"
                                for h in self.broker.leases.values()
                                if h.state in HOLDING and h.is_work
                            )
                            or "reservations only"
                        )
                    )
            sleep(poll_s)
            waited += poll_s
            if self.server is None:
                self.tick()

    def attach_container(self, job_id: str, container_id: str) -> None:
        with self.lock:
            lease = self.broker.leases.get(self._jobs.get(job_id, ""))
            if lease is not None and container_id:
                lease.container_ids.add(container_id)

    def release_job(self, job_id: str) -> bool:
        with self.lock:
            released = self._release_job_locked(job_id)
            if released:
                self._tick_locked()
            return released

    def job_of(self, lease_id: str) -> str | None:
        with self.lock:
            return next((job for job, lid in self._jobs.items() if lid == lease_id), None)

    def sync_jobs(self, running: dict[str, dict[str, Any]], keep: Iterable[str] = ()) -> None:
        """Match Xcelsior's leases to the jobs the agent holds authority for.

        A job that ended (or was forgotten) gives its lease back. A running job
        with no lease (the agent restarted) is recorded as granted as it stands,
        exclusive unless it says otherwise. `keep` names jobs still starting.
        """
        keep = set(keep)
        with self.lock:
            for job_id in [j for j in self._jobs if j not in running and j not in keep]:
                self._release_job_locked(job_id)
            for job_id, share in running.items():
                lease_id = self._jobs.get(job_id)
                if lease_id and lease_id in self.broker.leases:
                    continue
                exclusive = bool(share.get("exclusive", True))
                size = (
                    self.broker.claimable_vram_mb()
                    if exclusive or not share.get("vram_mb")
                    else int(share["vram_mb"])
                )
                lease = self.broker.adopt(
                    f"xcelsior:{job_id}",
                    str(share.get("class") or "committed"),
                    min(size, self.broker.claimable_vram_mb()),
                    exclusive=exclusive,
                )
                self._jobs[job_id] = lease.lease_id
            self._tick_locked()

    def _release_job_locked(self, job_id: str) -> bool:
        lease_id = self._jobs.pop(job_id, None)
        return bool(lease_id) and self.broker.release(lease_id)

    def _tick_locked(self) -> None:
        if self.server is not None:
            self.server.tick_locked()
        else:
            for action in self.broker.tick():
                self._on_action(action)

    # ── Reporting ─────────────────────────────────────────────────────

    def host_workloads(self) -> dict[str, Any]:
        with self.lock:
            return self.broker.host_workloads()

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {"gpu_uuid": self.gpu_uuid, **self.broker.status()}
