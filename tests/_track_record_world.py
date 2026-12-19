"""Host accounts with a history the track record tests state day by day.

Rows go straight into the tables the platform writes (hosts, admission
decisions, liveness, attempts, meters, the failure log), so the rollup, the
ladder and the badges read them exactly as they read production's. Money goes
through the ledger's own writer (``tests/_ledger.py``), under renter ids no
other run uses. Every other row a world creates is removed by
:meth:`World.cleanup`; ledger rows are append-only and stay.
"""

from __future__ import annotations

import os

os.environ.setdefault("XCELSIOR_ENV", "test")

import datetime as dt
import json
import uuid
from typing import Any

from psycopg.rows import dict_row
from tests._db_helpers import insert_host_row
from tests._ledger import charge as ledger_charge
from tests._ledger import fund as ledger_fund

DAY = 86_400
UTC = dt.timezone.utc
#: What a charged test job costs its renter: $1.
CHARGE_MICROS = 1_000_000


def midnight(days_ago: int, now: float) -> float:
    """Start of the UTC day ``days_ago`` days before ``now``'s."""
    today = dt.datetime.fromtimestamp(now, UTC).date()
    day = today - dt.timedelta(days=days_ago)
    return dt.datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()


def pool():
    from db import _get_pg_pool

    return _get_pg_pool()


class World:
    def __init__(self, now: float) -> None:
        self.now = now
        self.tag = uuid.uuid4().hex[:10]
        self.users: list[str] = []
        self.hosts: list[str] = []
        self.jobs: list[str] = []
        self.customers: list[str] = []
        self.providers: list[str] = []
        self._n = 0

    def _id(self, kind: str) -> str:
        self._n += 1
        return f"tr-{kind}-{self.tag}-{self._n}"

    def sql(self, query: str, params: Any = None) -> list[dict]:
        with pool().connection() as conn:
            conn.row_factory = dict_row
            cur = conn.execute(query, params)
            rows = [dict(r) for r in cur.fetchall()] if cur.description else []
            conn.commit()
        return rows

    def cursor_call(self, fn, *args, **kwargs):
        """Run ``fn(cur, ...)`` on a dict-row cursor and commit."""
        with pool().connection() as conn:
            conn.row_factory = dict_row
            cur = conn.cursor()
            try:
                result = fn(cur, *args, **kwargs)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return result

    # ── People ───────────────────────────────────────────────────────

    def person(self, *, email: str | None = None, admin: bool = False, verified=True) -> dict:
        user_id = self._id("user")
        email = email or f"{user_id}@example.com"
        self.sql(
            """INSERT INTO users (email, user_id, created_at, role, is_admin, email_verified,
                                  customer_id, provider_id)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                email,
                user_id,
                self.now - 900 * DAY,
                "admin" if admin else "user",
                int(admin),
                int(verified),
                f"cust-{user_id}",
                f"prov-{user_id}",
            ),
        )
        self.users.append(user_id)
        return self.sql("SELECT * FROM users WHERE user_id = %s", (user_id,))[0]

    def renter(self) -> str:
        """A paying renter's customer id (an ordinary account)."""
        return self.person()["customer_id"]

    def provider_account(self, person: dict, *, auto_withdraw: bool = False) -> str:
        """A CAD provider account for ``person``, so its hosts' jobs accrue."""
        provider_id = person["provider_id"]
        self.sql(
            """INSERT INTO provider_accounts (provider_id, provider_type, status, email,
                   created_at, default_currency, province, country, auto_withdraw,
                   payout_method, stripe_account_id)
               VALUES (%s, 'individual', 'active', %s, %s, 'CAD', 'ON', 'CA', %s, %s, %s)""",
            (
                provider_id,
                person["email"],
                self.now,
                auto_withdraw,
                "stripe" if auto_withdraw else "",
                f"acct_test_{self.tag}",
            ),
        )
        self.providers.append(provider_id)
        return provider_id

    def tier(self, person: dict, tier: str, at: float, reason: str = "promoted") -> None:
        """A ladder row, as ``ladder.evaluate`` writes one."""
        self.sql(
            """INSERT INTO provider_tier_history (user_id, tier, reason, facts, effective_at)
               VALUES (%s, %s, %s, '{}'::jsonb, to_timestamp(%s))""",
            (person["user_id"], tier, reason, at),
        )

    # ── Hosts ────────────────────────────────────────────────────────

    def host(self, owner: dict, *, admitted_days_ago: int, watched_days_ago: int | None = None):
        host_id = self._id("host")
        admitted = midnight(admitted_days_ago, self.now)
        with pool().connection() as conn:
            insert_host_row(
                conn,
                host_id,
                registered_at=admitted,
                payload={"owner": owner["user_id"]},
                owner_id=owner["user_id"],
                provider_id=owner["provider_id"],
                country="CA",
                province="ON",
                admission_state="admitted",
                admitted_at=dt.datetime.fromtimestamp(admitted, dt.timezone.utc),
                owner_user_id=owner["user_id"],
            )
        self.sql(
            """INSERT INTO host_admission_decisions (tenant_id, host_id, decision_version, action,
                   previous_state, resulting_state, actor_principal, reason, idempotency_key,
                   created_at)
               VALUES ('default', %s, 1, 'admit', 'pending', 'admitted', 'test', 'test', %s,
                       to_timestamp(%s))""",
            (host_id, f"admit-{host_id}", admitted),
        )
        watched = midnight(
            admitted_days_ago if watched_days_ago is None else watched_days_ago, self.now
        )
        self.sql(
            """INSERT INTO sla_downtime (host_id, start_ts, end_ts, reason, resolved, created_at)
               VALUES (%s, %s, %s, 'monitoring_started', 1, %s)""",
            (host_id, watched, watched, watched),
        )
        self.hosts.append(host_id)
        return host_id

    def gpu(self, host_id: str, *, racked_by: dict | None = None, bay: int = 0) -> str:
        """A physical GPU the worker reported on ``host_id``, racked when ``racked_by``."""
        [row] = self.sql(
            """INSERT INTO host_gpu_devices (host_id, gpu_uuid, model, total_vram_mb,
                   allocatable_vram_mb, health)
               VALUES (%s, %s, 'RTX 4090', 24576, 24000, 'healthy')
               RETURNING gpu_device_id::text AS id""",
            (host_id, f"GPU-{uuid.uuid4()}"),
        )
        if racked_by is not None:
            self.sql(
                "INSERT INTO gpu_rack_bays (gpu_device_id, user_id, bay) VALUES (%s, %s, %s)",
                (row["id"], racked_by["user_id"], bay),
            )
        return row["id"]

    def verified(
        self,
        host_id: str,
        *,
        state: str = "verified",
        checks: list[dict] | None = None,
        checked_ago: float = 3600,
    ) -> None:
        """A verification record, checked ``checked_ago`` seconds ago and due a day later."""
        last = self.now - checked_ago
        self.sql(
            """INSERT INTO host_verifications (host_id, verification_id, state, checks,
                   last_check_at, next_check_at, updated_at)
               VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s)""",
            (
                host_id,
                uuid.uuid4().hex[:12],
                state,
                json.dumps(checks or []),
                last,
                last + DAY,
                last,
            ),
        )

    def seen(self, host_id: str, seconds_ago: float) -> None:
        """The worker's last accepted report, as the observation path stamps it."""
        self.sql(
            "UPDATE hosts SET last_observed_at = to_timestamp(%s) WHERE host_id = %s",
            (self.now - seconds_ago, host_id),
        )

    def outage(self, host_id: str, start: float, end: float | None) -> None:
        self.sql(
            """INSERT INTO sla_downtime (host_id, start_ts, end_ts, reason, resolved, created_at)
               VALUES (%s, %s, %s, 'heartbeat_miss', %s, %s)""",
            (host_id, start, end, 1 if end is not None else 0, start),
        )

    # ── Jobs ─────────────────────────────────────────────────────────

    def job(
        self,
        host_id: str,
        renter: str,
        *,
        start: float,
        seconds: float,
        status: str = "succeeded",
        failure: str | None = None,
        gpus: int = 1,
        charge: str | None = None,
        rate_micros: int | None = None,
    ) -> str:
        """One renter job on ``host_id`` that ran ``seconds`` from ``start``.

        ``failure``: a host-fault code; the job fails and the failure log
        records it against the host, as ``failure_fault`` does.
        ``charge``: ``"paid"`` or ``"free"``: a charge on the job, after a card
        deposit or spending unfunded credit (an admin or test grant).
        ``rate_micros``: the rate per GPU-hour the attempt was placed at. It
        defaults to the rate the job's $1 charge is for, so the run's meter,
        charge and frozen rates agree; the host rate is that less the take a
        placement at ``start`` freezes (``take_rate.take_for`` for the host's
        owner under the config in force), rounded down, with its switch and
        level.
        """
        from control_plane.attempt_billing import host_rate_micros
        from take_rate import take_for, terms_in_force

        job_id = self._id("job")
        end = start + seconds
        attempt = str(uuid.uuid4())
        if rate_micros is None:
            gpu_seconds = max(float(seconds) * gpus, 1.0)
            rate_micros = max(1, round(CHARGE_MICROS * 3600 / gpu_seconds))
        [placed_on] = self.sql("SELECT owner_user_id FROM hosts WHERE host_id = %s", (host_id,))
        take, ladder_on, level = take_for(None, placed_on["owner_user_id"], terms_in_force(), start)
        job_status = "completed" if status == "succeeded" else "failed"
        self.sql(
            """INSERT INTO jobs (job_id, status, priority, submitted_at, host_id, payload,
                                 tenant_id, owner_id, desired_state, phase, effective_priority)
               VALUES (%s, %s, 0, %s, %s, %s::jsonb, %s, %s, 'stopped', %s, 0)""",
            (
                job_id,
                job_status,
                start - 30,
                host_id,
                json.dumps({"owner": renter}),
                renter,
                renter,
                status,
            ),
        )
        self.sql(
            """INSERT INTO job_attempts (attempt_id, job_id, attempt_number, status, host_id,
                   fencing_token, failure_code, failure_details, started_at, ended_at,
                   billed_gpu_count, max_rate_micros, customer_rate_micros, list_rate_micros,
                   host_rate_micros, payout_topup_micros, take_rate_bp, take_ladder_on,
                   take_level)
               VALUES (%s, %s, 1, %s, %s, %s, %s, %s::jsonb, to_timestamp(%s),
                       to_timestamp(%s), %s, %s, %s, %s, %s, 0, %s, %s, %s)""",
            (
                attempt,
                job_id,
                "failed" if failure else status,
                host_id,
                uuid.uuid4().int % 2**62,
                failure,
                json.dumps({"error": failure} if failure else {}),
                start,
                end,
                gpus,
                rate_micros,
                rate_micros,
                rate_micros,
                host_rate_micros(rate_micros, take),
                take,
                ladder_on,
                level,
            ),
        )
        self.sql(
            """INSERT INTO usage_meters (meter_id, job_id, host_id, owner, started_at,
                   completed_at, duration_sec, gpu_seconds, attempt_id, created_at,
                   pricing_snapshot, total_cost_micros)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)""",
            (
                f"meter-{job_id}",
                job_id,
                host_id,
                renter,
                start,
                end,
                seconds,
                seconds * gpus,
                attempt,
                start,
                json.dumps({"num_gpus": gpus}),
                CHARGE_MICROS if charge else 0,
            ),
        )
        if failure:
            self.sql(
                "INSERT INTO job_failure_log (host_id, job_id, failed_at, reason) "
                "VALUES (%s, %s, %s, %s)",
                (host_id, job_id, end, f"{failure}: test"),
            )
        if charge:
            if charge == "paid":
                self.fund(renter, 10_000_000, kind="paid", at=start - 60)
            else:
                self.fund(renter, CHARGE_MICROS, kind="unfunded", at=start - 60)
            self.charge(renter, job_id, CHARGE_MICROS, at=end)
        self.jobs.append(job_id)
        return job_id

    # ── Money ────────────────────────────────────────────────────────

    def fund(self, renter: str, micros: int, *, kind: str, at: float) -> None:
        """Credit of one kind (``paid``, ``platform`` or ``unfunded``) into a wallet."""
        with pool().connection() as conn:
            ledger_fund(conn, renter, micros, kind=kind, now=at)
            conn.commit()
        self.customers.append(renter)

    def charge(self, renter: str, job_id: str, micros: int, *, at: float) -> None:
        """One charge on ``job_id``, spent from what the renter's wallet holds."""
        with pool().connection() as conn:
            ledger_charge(conn, renter, micros, job_id=job_id, now=at)
            conn.commit()
        self.customers.append(renter)

    # ── Cleanup ──────────────────────────────────────────────────────

    def cleanup(self) -> None:
        from track_record import clear_cache

        clear_cache()
        hosts, jobs, users = self.hosts, self.jobs, self.users
        for query, params in (
            ("DELETE FROM payout_splits WHERE job_id = ANY(%s)", (jobs,)),
            ("DELETE FROM job_failure_log WHERE job_id = ANY(%s)", (jobs,)),
            ("DELETE FROM usage_meters WHERE job_id = ANY(%s)", (jobs,)),
            ("DELETE FROM jobs WHERE job_id = ANY(%s)", (jobs,)),
            ("DELETE FROM sla_downtime WHERE host_id = ANY(%s)", (hosts,)),
            ("DELETE FROM host_verifications WHERE host_id = ANY(%s)", (hosts,)),
            ("DELETE FROM pod_events WHERE user_id = ANY(%s)", (users,)),
            (
                "DELETE FROM gpu_rent_pauses WHERE gpu_device_id IN "
                "(SELECT gpu_device_id FROM host_gpu_devices WHERE host_id = ANY(%s))",
                (hosts,),
            ),
            (
                "DELETE FROM gpu_rack_bays WHERE gpu_device_id IN "
                "(SELECT gpu_device_id FROM host_gpu_devices WHERE host_id = ANY(%s))",
                (hosts,),
            ),
            ("DELETE FROM host_gpu_devices WHERE host_id = ANY(%s)", (hosts,)),
            ("DELETE FROM provider_wise_recipients WHERE provider_id = ANY(%s)", (self.providers,)),
            ("DELETE FROM host_daily_facts WHERE host_id = ANY(%s)", (hosts,)),
            ("DELETE FROM hosts WHERE host_id = ANY(%s)", (hosts,)),
            ("DELETE FROM user_badges WHERE user_id = ANY(%s)", (users,)),
            ("DELETE FROM provider_tier_history WHERE user_id = ANY(%s)", (users,)),
            ("DELETE FROM provider_withdrawals WHERE provider_id = ANY(%s)", (self.providers,)),
            ("DELETE FROM provider_accounts WHERE provider_id = ANY(%s)", (self.providers,)),
            ("DELETE FROM users WHERE user_id = ANY(%s)", (users,)),
        ):
            self.sql(query, params)


# ── Histories built by hand, for rules that read one ────────────────


def history_of(
    user_id: str,
    now: float,
    *,
    hosted_days: int = 0,
    drops: dict[int, int] | None = None,
    down: dict[int, int] | None = None,
    jobs: list | None = None,
    served_per_day: int = 0,
):
    """A ``track_record.History`` whose last ``hosted_days`` days were hosted.

    ``drops`` and ``down`` map days ago to that day's drops and down seconds;
    ``jobs`` are ``track_record.Job`` rows (their drops are not added to days).
    Days with a drop also count one ended job, so success is defined.
    """
    from track_record import DayFacts, History

    drops = drops or {}
    down = down or {}
    today = dt.datetime.fromtimestamp(now, UTC).date()
    days = []
    for ago in range(hosted_days - 1, -1, -1):
        day = today - dt.timedelta(days=ago)
        observed = DAY if ago else int(now - midnight(0, now))
        days.append(
            DayFacts(
                day=day,
                observed=observed,
                down=min(observed, down.get(ago, 0)),
                served=served_per_day,
                ended=drops.get(ago, 0),
                completed=0,
                drops=drops.get(ago, 0),
            )
        )
    for job in jobs or []:
        day = dt.datetime.fromtimestamp(job.ended, UTC).date()
        for d in days:
            if d.day == day:
                d.ended += 1
                d.completed += job.outcome == "completed"
                d.drops += job.outcome == "drop"
    return History(
        user_id=user_id,
        host_ids=[],
        now=now,
        days=days,
        jobs=sorted(jobs or [], key=lambda j: j.ended),
        spans=[],
        admitted_at=midnight(hosted_days, now) if hosted_days else None,
    )


def jobs_of(
    now: float, renters: int, per_renter: int, *, seconds: float = 3600, outcome="completed"
):
    """``per_renter`` ended jobs from each of ``renters`` renters, spread over the last days."""
    from track_record import Job

    out = []
    n = 0
    for r in range(renters):
        for k in range(per_renter):
            n += 1
            ended = now - 3600 - (n % 25) * DAY - k
            out.append(
                Job(
                    job_id=f"j{n}",
                    host_id="h",
                    renter=f"renter-{r}",
                    started=ended - seconds,
                    ended=ended,
                    run_seconds=seconds,
                    outcome=outcome,
                )
            )
    return out
