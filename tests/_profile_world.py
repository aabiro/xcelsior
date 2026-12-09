"""A small world of people, hosts and jobs for the profile tests.

Accounts are inserted directly and signed in with a real session, so the tests
exercise the routes end to end without depending on how sign-up asks for a
username. The track record (builder C's ``hosts/track_record.py``) is replaced
by :class:`FakeTrackRecord` so each test states the facts it needs; the
profile rules under test are the ones in ``core/profiles.py``.

Everything a test creates is removed by :meth:`World.cleanup`.
"""

from __future__ import annotations

import os
import secrets
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

os.environ.setdefault("XCELSIOR_ENV", "test")
os.environ.setdefault("XCELSIOR_RATE_LIMIT_REQUESTS", "5000")
os.environ.setdefault("XCELSIOR_AUTH_RATE_LIMIT_REQUESTS", "5000")

from fastapi.testclient import TestClient  # noqa: E402

from api import app  # noqa: E402

client = TestClient(app)


def admin_headers() -> dict:
    token = os.environ.get("XCELSIOR_API_TOKEN") or "test-token-not-for-production"
    return {"Authorization": f"Bearer {token}"}


class FakeTrackRecord:
    """Stands in for ``hosts/track_record.py`` with facts set per account."""

    def __init__(self) -> None:
        self.tiers: dict[str, tuple[str, int]] = {}
        self.badges: dict[str, list[dict]] = {}
        self.hosts: dict[str, dict] = {}
        self.uptime: dict[str, float] = {}
        #: Counted renter jobs on each host owner's hosts, as ``history().jobs``.
        self.jobs: dict[str, list[SimpleNamespace]] = {}

    def history(self, cur, user, *, now=None, fresh=False):
        return SimpleNamespace(jobs=list(self.jobs.get(user["user_id"], [])))

    def profile_stats(self, cur, user, *, include_earnings):
        return {
            "uptime_30d_pct": self.uptime.get(user["user_id"], 99.7),
            "sla_target_pct": 99.5,
            "job_success_pct": 99.1,
            "success_top_pct": None,
            "hours_served": 3412,
            "hours_served_7d": 64,
            "earned_micros": 1_819_000_000 if include_earnings else None,
            "earned_7d_micros": 35_000_000 if include_earnings else None,
            "clean_streak_days": 47,
            "best_streak_days": 82,
            "renters": 0,
            "repeat_renters": 0,
            "jobs_run": 0,
            "jobs_7d": 0,
        }

    def profile_record(self, cur, user, *, days=245):
        return {
            "days": [],
            "months": [],
            "job_lengths": {"under_1h": 0, "h1_to_8": 0, "h8_to_24": 0, "multi_day": 0},
        }

    def host_status(self, cur, user):
        return self.hosts.get(user["user_id"])

    def ladder_of(self, cur, user):
        held = self.tiers.get(user["user_id"])
        return {"current": held[0], "steps": []} if held else None

    def badges_of(self, cur, user):
        return list(self.badges.get(user["user_id"], []))

    def current_tier(self, cur, user_id):
        return self.tiers.get(user_id)

    def profile_facts(self, cur, user):
        return {
            "location": None,
            "joined_at": "2026-04-14T00:00:00Z",
            "founding": False,
            "sla_tier": None,
            "sla_target_pct": None,
            "identity_verified": False,
            "payouts_verified": False,
            "gpus_verified": 3,
            "gpus_total": 4,
        }

    def protection_of(self, cur, user):
        return None


def badge(key: str, status: str = "earned") -> dict:
    return {
        "key": key,
        "status": status,
        "earned_at": "2026-06-10T00:00:00Z" if status == "earned" else None,
        "progress": None,
        "rarity": "rare",
        "held_by_pct": None,
        "requirement": None,
    }


def _cur():
    import profiles

    return profiles.cursor()


class World:
    def __init__(self, monkeypatch, *, real_track_record: bool = False) -> None:
        """With ``real_track_record`` the profile reads ``hosts/track_record.py``
        itself; otherwise :class:`FakeTrackRecord` states the facts."""
        import profiles

        self.fake = FakeTrackRecord()
        if real_track_record:
            import track_record

            track_record.clear_cache()
        else:
            monkeypatch.setattr(profiles, "_track_record", lambda: self.fake)
        profiles.clear_cache()
        self.users: list[str] = []
        self.hosts: list[str] = []
        self.host_owner: dict[str, str] = {}
        self.jobs: list[str] = []
        self.teams: list[str] = []

    # ── people ──

    def person(
        self,
        handle: str | None = "auto",
        *,
        name: str = "Test Person",
        public: bool | None = None,
        account_type: str = "",
        business_display_name: str = "",
        is_admin: int = 0,
    ) -> dict:
        from routes._deps import _create_session

        tag = uuid.uuid4().hex[:10]
        uid = f"u-prof-{tag}"
        email = f"prof-{tag}@xcelsior.ca"
        username = f"t-{tag}" if handle == "auto" else handle
        with _cur() as cur:
            cur.execute(
                """
                INSERT INTO users (email, user_id, name, customer_id, created_at, username,
                                   account_type, business_display_name, is_admin)
                VALUES (%(e)s, %(u)s, %(n)s, %(c)s, %(t)s, %(h)s, %(a)s, %(b)s, %(adm)s)
                """,
                {
                    "e": email,
                    "u": uid,
                    "n": name,
                    "c": f"cus-{tag}",
                    "t": time.time(),
                    "h": username,
                    "a": account_type,
                    "b": business_display_name,
                    "adm": is_admin,
                },
            )
        self.users.append(uid)
        session = _create_session(email, {"user_id": uid, "name": name, "is_admin": is_admin})
        person = {
            "user_id": uid,
            "email": email,
            "handle": username,
            "customer_id": f"cus-{tag}",
            "headers": {"Authorization": f"Bearer {session['token']}"},
        }
        if public is not None:
            with _cur() as cur:
                cur.execute(
                    "INSERT INTO user_profiles (user_id, is_public) VALUES (%(u)s, %(p)s)",
                    {"u": uid, "p": public},
                )
        return person

    def sql(self, query: str, params: dict | None = None) -> list[dict]:
        with _cur() as cur:
            cur.execute(query, params or {})
            return [dict(r) for r in cur.fetchall()] if cur.description else []

    def earn(self, person: dict, *keys: str) -> None:
        """Badges the catalog reports as earned, and recorded as earned."""
        for key in keys:
            self.sql(
                """
                INSERT INTO user_badges (user_id, badge_key, earned_at)
                VALUES (%(u)s, %(k)s, now()) ON CONFLICT DO NOTHING
                """,
                {"u": person["user_id"], "k": key},
            )
        listed = {b["key"] for b in self.fake.badges.get(person["user_id"], [])}
        self.fake.badges.setdefault(person["user_id"], []).extend(
            badge(k) for k in keys if k not in listed
        )

    # ── hosts and jobs ──

    def host(self, person: dict, *, gpu_model: str = "RTX 4090", pod_count: int = 1) -> str:
        host_id = f"h-prof-{uuid.uuid4().hex[:10]}"
        self.sql(
            """
            INSERT INTO hosts (host_id, status, registered_at, payload, owner_id)
            VALUES (%(h)s, 'active', %(t)s, jsonb_build_object('gpu_model', %(m)s::text), %(o)s)
            """,
            {"h": host_id, "t": time.time(), "m": gpu_model, "o": person["user_id"]},
        )
        self.hosts.append(host_id)
        self.host_owner[host_id] = person["user_id"]
        self.fake.hosts[person["user_id"]] = {
            "online": True,
            "last_report_at": None,
            "hold": False,
            "free_gpus": 1,
            "pod_count": pod_count,
        }
        return host_id

    def job(
        self,
        renter: dict,
        host_id: str,
        *,
        seconds: int = 3600,
        ended_ago: timedelta = timedelta(days=1),
        phase: str = "succeeded",
        owner_id: str | None = None,
        counted: bool = True,
    ) -> str:
        """A job *renter* ran on *host_id*. ``counted`` is whether the track
        record counts it as a renter's job (an ended job a customer paid for)."""
        job_id = f"j-prof-{uuid.uuid4().hex[:12]}"
        ended = datetime.now(timezone.utc) - ended_ago
        started = ended - timedelta(seconds=seconds)
        renter_key = owner_id or renter["customer_id"]
        if counted and phase in ("succeeded", "failed", "stopped"):
            self.fake.jobs.setdefault(self.host_owner[host_id], []).append(
                SimpleNamespace(
                    job_id=job_id,
                    host_id=host_id,
                    renter=renter_key,
                    started=started.timestamp(),
                    ended=ended.timestamp(),
                    run_seconds=float(seconds),
                    outcome="completed",
                )
            )
        self.sql(
            """
            INSERT INTO jobs (job_id, status, priority, submitted_at, host_id, payload,
                              owner_id, desired_state, phase)
            VALUES (%(j)s, 'completed', 0, %(s)s, %(h)s, '{}'::jsonb, %(o)s, 'stopped', %(p)s)
            """,
            {
                "j": job_id,
                "s": started.timestamp(),
                "h": host_id,
                "o": renter_key,
                "p": phase,
            },
        )
        self.sql(
            """
            INSERT INTO job_attempts (job_id, attempt_number, status, host_id, fencing_token,
                                      started_at, ended_at)
            VALUES (%(j)s, 1, 'succeeded', %(h)s, %(f)s, %(a)s, %(b)s)
            """,
            {
                "j": job_id,
                "h": host_id,
                "f": secrets.randbelow(2**52) + 10**12,
                "a": started,
                "b": ended,
            },
        )
        self.jobs.append(job_id)
        return job_id

    def team(self, owner: dict, *members: tuple[dict, str]) -> str:
        """A team *owner* owns, with each (person, role) as a member."""
        team_id = f"team-prof-{uuid.uuid4().hex[:10]}"
        self.sql(
            """
            INSERT INTO teams (team_id, name, created_at, owner_user_id)
            VALUES (%(t)s, 'Profile test team', %(at)s, %(o)s)
            """,
            {"t": team_id, "at": time.time(), "o": owner["user_id"]},
        )
        for person, role in ((owner, "owner"), *members):
            self.sql(
                """
                INSERT INTO team_members (team_id, user_id, role, joined_at)
                VALUES (%(t)s, %(u)s, %(r)s, %(at)s)
                """,
                {"t": team_id, "u": person["user_id"], "r": role, "at": time.time()},
            )
        self.teams.append(team_id)
        return team_id

    def cleanup(self) -> None:
        import profiles

        if self.teams:
            self.sql("DELETE FROM team_members WHERE team_id = ANY(%(t)s)", {"t": self.teams})
            self.sql("DELETE FROM teams WHERE team_id = ANY(%(t)s)", {"t": self.teams})
        if self.jobs:
            self.sql("DELETE FROM jobs WHERE job_id = ANY(%(j)s)", {"j": self.jobs})
        if self.hosts:
            self.sql("DELETE FROM hosts WHERE host_id = ANY(%(h)s)", {"h": self.hosts})
        if self.users:
            self.sql("DELETE FROM username_history WHERE user_id = ANY(%(u)s)", {"u": self.users})
            self.sql("DELETE FROM notifications WHERE user_id = ANY(%(u)s)", {"u": self.users})
            self.sql("DELETE FROM users WHERE user_id = ANY(%(u)s)", {"u": self.users})
        profiles.clear_cache()
