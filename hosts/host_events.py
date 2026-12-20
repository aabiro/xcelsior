"""The host panel's live log, and the installs a host starts from it.

A host used to learn what its machine was doing only by reading the worker's
journal on the machine itself, and what the platform decided about it not at
all. Every line a host should see is now a row in ``host_events``
(migration 222): what the worker checked and measured, what the server
decided, what the installer is doing, and what the owner asked for. A line
that is a problem names its ``hosts/host_issues.py`` code, so the panel shows
the fix beside it.

Writers never fail the thing they describe: :func:`record` logs and returns
None on any error. Text from a machine is untrusted and may carry a secret a
command printed, so it is cleaned (:func:`clean_text`) before it is stored.

**The push.** A page that polled for new lines learnt of a failed check up to
a poll late, and the dashboard's counts and Xcel AI's alert a minute late.
Every insert now also sends :data:`STREAM_EVENT` on the dashboard's live
stream (``GET /api/stream``), in the same transaction, so it goes out when the
lines commit and never for lines rolled back. It names the machine (or the
install session), the newest line's id and the kinds written, never a line's
text: the owner's open pages read the lines through their own authorised
routes, in their own language. Only the owner's dashboards receive it
(:func:`owned_by`, ``routes.health._dashboard_event_visible``).

**Install sessions.** An install the owner starts from the panel gets a
session and a token. The copied command carries the token; the installer
posts its steps with it, and the panel follows the session's events. Only the
token's SHA-256 is stored, the token expires, and it can do nothing but post
that session's steps.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping

log = logging.getLogger("xcelsior.host_events")

SOURCES = ("agent", "server", "install", "owner")
LEVELS = ("info", "warn", "error")
MAX_MESSAGE = 2000
MAX_KIND = 64
#: The largest ``data`` kept for one event, as JSON.
MAX_DATA_BYTES = 8192
#: One request from a machine carries at most this many events.
MAX_BATCH = 50
#: How long a line stays on the panel.
RETENTION_DAYS = 30
#: An install session's token works this long after the owner copies it.
SESSION_TTL = timedelta(hours=24)
SESSION_PREFIX = "xcs_"
#: The name new lines are announced under on ``GET /api/stream``.
STREAM_EVENT = "host_event"
#: The Postgres channel every API worker relays into its stream
#: (``db.start_pg_listen``; the default of ``db.PgEventBus``).
STREAM_CHANNEL = "xcelsior_events"
#: A push names at most this many kinds (a full batch is fifty lines).
STREAM_KINDS = 12
_LEVEL_RANK = {level: n for n, level in enumerate(LEVELS)}

# Terminal escape sequences first, so an ESC is not stripped alone and its
# "[31m" left behind; then the other control characters.
_CONTROL = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|[\x00-\x08\x0b-\x1f\x7f]")
_SECRETS = (
    # "Authorization: Bearer abc": the token after Bearer, wherever it appears.
    (re.compile(r"(?i)\b(bearer)\s+[^\s\"']+"), r"\1 [redacted]"),
    # "token=abc", "api_key: abc", "password abc"; a value already redacted is left.
    (
        re.compile(
            r"(?i)\b(token|api[_-]?key|secret|password|passwd|authorization)"
            r"(\s*[:=]\s*|\s+)(\"?)(?!\[redacted\])(?!bearer\b)[^\s\"'&]+"
        ),
        r"\1\2\3[redacted]",
    ),
    # A signed URL's query.
    (re.compile(r"(?i)([?&](?:sig|signature|token|key|x-amz-[a-z-]+)=)[^&\s]+"), r"\1[redacted]"),
    # Our own setup tokens.
    (re.compile(r"xcs_[A-Za-z0-9_-]{8,}"), "[redacted]"),
)
#: Any long url-safe run is taken for a secret (API keys are 43 characters),
#: except what a machine log names on purpose: a GPU or MIG UUID, a UUID, a
#: hex digest.
_LONG_RUN = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{40,}(?![A-Za-z0-9_-])")
_NAMED = re.compile(r"(?:GPU-|MIG-)?[0-9A-Fa-f-]+")


def _long_run(match: re.Match) -> str:
    text = match.group(0)
    return text if _NAMED.fullmatch(text) else "[redacted]"


def clean_text(value: Any, limit: int = MAX_MESSAGE) -> str:
    """Text from a machine, safe to store and show: no terminal codes, no secrets."""
    text = _CONTROL.sub("", str(value or ""))
    for pattern, replacement in _SECRETS:
        text = pattern.sub(replacement, text)
    text = _LONG_RUN.sub(_long_run, text).strip()
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def _clean_data(data: Mapping[str, Any] | None) -> dict[str, Any]:
    if not data:
        return {}

    def walk(value: Any, depth: int = 0) -> Any:
        if depth > 4:
            return None
        if isinstance(value, Mapping):
            return {clean_text(k, 64): walk(v, depth + 1) for k, v in list(value.items())[:40]}
        if isinstance(value, (list, tuple)):
            return [walk(v, depth + 1) for v in list(value)[:40]]
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, float)):
            return value if value == value and abs(value) < 1e15 else None
        return clean_text(value, 500)

    cleaned = walk(dict(data))
    if len(json.dumps(cleaned, default=str)) > MAX_DATA_BYTES:
        return {"truncated": True}
    return cleaned


def _kind(value: Any) -> str:
    kind = re.sub(r"[^a-z0-9_.:-]", "", str(value or "").lower())[:MAX_KIND]
    return kind or "note"


def _row(row: Any) -> dict[str, Any]:
    if isinstance(row, Mapping):
        out = dict(row)
    else:
        keys = (
            "event_id",
            "host_id",
            "session_id",
            "at",
            "source",
            "kind",
            "level",
            "message",
            "issue_code",
            "data",
        )
        out = dict(zip(keys, row))
    at = out.get("at")
    if isinstance(at, datetime):
        out["at"] = at.timestamp()
    out["event_id"] = int(out["event_id"])
    if isinstance(out.get("data"), str):
        try:
            out["data"] = json.loads(out["data"])
        except ValueError:
            out["data"] = {}
    return out


_COLUMNS = "event_id, host_id, session_id, at, source, kind, level, message, issue_code, data"


def record(
    host_id: str | None,
    kind: str,
    message: str,
    *,
    source: str = "server",
    level: str = "info",
    issue_code: str | None = None,
    data: Mapping[str, Any] | None = None,
    session_id: str | None = None,
    at: float | None = None,
    conn: Any = None,
) -> int | None:
    """Add one line to a host's (or an install session's) log. Never raises."""
    try:
        return _insert(
            conn,
            [
                {
                    "host_id": host_id,
                    "session_id": session_id,
                    "kind": kind,
                    "message": message,
                    "source": source,
                    "level": level,
                    "issue_code": issue_code,
                    "data": data,
                    "at": at,
                }
            ],
        )[0]
    except Exception:
        log.warning("host event %s for %s was not recorded", kind, host_id, exc_info=True)
        return None


def record_many(events: Iterable[Mapping[str, Any]], *, conn: Any = None) -> list[int]:
    """Add several lines at once (a machine's batch). Raises on a database error."""
    return _insert(conn, list(events)[:MAX_BATCH])


def _insert(conn: Any, events: list[Mapping[str, Any]]) -> list[int]:
    from psycopg.types.json import Jsonb

    from host_issues import KINDS

    rows = []
    now = datetime.now(timezone.utc)
    for event in events:
        host_id = str(event.get("host_id") or "") or None
        session_id = str(event.get("session_id") or "") or None
        if host_id is None and session_id is None:
            raise ValueError("an event belongs to a host or an install session")
        source = str(event.get("source") or "server")
        if source not in SOURCES:
            raise ValueError(f"unknown event source {source!r}")
        level = str(event.get("level") or "info")
        level = level if level in LEVELS else "info"
        code = str(event.get("issue_code") or "") or None
        if code is not None and code not in KINDS:
            code = None
        at_value = event.get("at")
        at = now
        if isinstance(at_value, (int, float)) and not isinstance(at_value, bool):
            # A machine's clock may be off; never let it date a line into the
            # future or far into the past.
            candidate = datetime.fromtimestamp(float(at_value), timezone.utc)
            if now - timedelta(days=1) <= candidate <= now + timedelta(minutes=1):
                at = candidate
        rows.append(
            (
                host_id,
                session_id,
                at,
                source,
                _kind(event.get("kind")),
                level,
                clean_text(event.get("message")),
                code,
                Jsonb(_clean_data(event.get("data"))),
            )
        )
    if not rows:
        return []

    def run(c) -> list[int]:
        ids = []
        for values in rows:
            got = c.execute(
                "INSERT INTO host_events (host_id, session_id, at, source, kind, level,"
                " message, issue_code, data) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
                " RETURNING event_id",
                values,
            ).fetchone()
            ids.append(int(got[0] if not isinstance(got, Mapping) else got["event_id"]))
        for payload in _pushes(rows, ids):
            # NOTIFY inside the writer's transaction: Postgres delivers it on
            # commit and drops it on rollback.
            c.execute("SELECT pg_notify(%s, %s)", (STREAM_CHANNEL, payload))
        return ids

    if conn is not None:
        return run(conn)
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as c:
        return run(c)


def _pushes(rows: list[tuple], ids: list[int]) -> list[str]:
    """One stream payload per machine (or install session) the new lines belong to."""
    groups: dict[tuple[str | None, str | None], dict[str, Any]] = {}
    for values, event_id in zip(rows, ids):
        host_id, session_id, _at, _source, kind, level = values[:6]
        code = values[7]
        group = groups.setdefault(
            (host_id, session_id),
            {
                "host_id": host_id,
                "session_id": session_id,
                "event_id": event_id,
                "kinds": [],
                "level": "info",
                "issue_code": None,
            },
        )
        group["event_id"] = max(group["event_id"], event_id)
        if kind not in group["kinds"] and len(group["kinds"]) < STREAM_KINDS:
            group["kinds"].append(kind)
        if _LEVEL_RANK.get(level, 0) > _LEVEL_RANK[group["level"]]:
            group["level"] = level
        group["issue_code"] = code or group["issue_code"]
    return [
        json.dumps({"type": STREAM_EVENT, "data": data, "ts": time.time()})
        for data in groups.values()
    ]


#: (account, host, session) -> (owned, until): the stream asks once per push
#: per open dashboard, and a machine's owner does not change minute to minute.
#: A "no" is kept for less time, in case it was asked a moment before the
#: machine was registered to the account.
_OWNED: dict[tuple[str, str, str], tuple[bool, float]] = {}
_OWNED_TTL_SEC = 60.0
_NOT_OWNED_TTL_SEC = 15.0
_OWNED_MAX = 4096


def owned_by(user_id: str | None, *, host_id: Any = None, session_id: Any = None) -> bool:
    """Whether a pushed line's machine, or its install session, is ``user_id``'s."""
    account = str(user_id or "").strip()
    host = str(host_id or "").strip()
    session = str(session_id or "").strip()
    if not account or not (host or session):
        return False
    key = (account, host, session)
    now = time.monotonic()
    cached = _OWNED.get(key)
    if cached and cached[1] > now:
        return cached[0]
    from control_plane.db import control_plane_transaction

    owned = False
    with control_plane_transaction() as conn:
        if host:
            owned = (
                conn.execute(
                    "SELECT 1 FROM hosts WHERE host_id = %s AND owner_user_id = %s",
                    (host, account),
                ).fetchone()
                is not None
            )
        if not owned and session:
            owned = (
                conn.execute(
                    "SELECT 1 FROM host_setup_sessions WHERE session_id = %s AND user_id = %s",
                    (session, account),
                ).fetchone()
                is not None
            )
    if len(_OWNED) >= _OWNED_MAX:
        _OWNED.clear()
    _OWNED[key] = (owned, now + (_OWNED_TTL_SEC if owned else _NOT_OWNED_TTL_SEC))
    return owned


def list_events(
    host_id: str,
    *,
    after_id: int = 0,
    limit: int = 200,
    conn: Any = None,
) -> list[dict[str, Any]]:
    """A host's lines after ``after_id``, oldest first; the newest ``limit`` on a first load."""
    limit = max(1, min(int(limit), 500))

    def run(c) -> list[dict[str, Any]]:
        if after_id > 0:
            rows = c.execute(
                f"SELECT {_COLUMNS} FROM host_events WHERE host_id = %s AND event_id > %s"
                " ORDER BY event_id LIMIT %s",
                (host_id, int(after_id), limit),
            ).fetchall()
            return [_row(r) for r in rows]
        rows = c.execute(
            f"SELECT {_COLUMNS} FROM host_events WHERE host_id = %s"
            " ORDER BY event_id DESC LIMIT %s",
            (host_id, limit),
        ).fetchall()
        return [_row(r) for r in reversed(rows)]

    return _read(conn, run)


def last_event(host_id: str, kinds: Iterable[str], *, conn: Any = None) -> dict | None:
    """The newest of a host's lines with one of ``kinds``."""
    wanted = list(kinds)

    def run(c):
        row = c.execute(
            f"SELECT {_COLUMNS} FROM host_events WHERE host_id = %s AND kind = ANY(%s)"
            " ORDER BY event_id DESC LIMIT 1",
            (host_id, wanted),
        ).fetchone()
        return _row(row) if row else None

    return _read(conn, run)


def recent_events(
    host_id: str, kinds: Iterable[str], since: float, *, limit: int = 100, conn: Any = None
) -> list[dict[str, Any]]:
    """A host's lines with one of ``kinds`` written since ``since`` (epoch), newest first."""
    wanted = list(kinds)

    def run(c) -> list[dict[str, Any]]:
        rows = c.execute(
            f"SELECT {_COLUMNS} FROM host_events WHERE host_id = %s AND kind = ANY(%s)"
            " AND at >= %s ORDER BY event_id DESC LIMIT %s",
            (host_id, wanted, datetime.fromtimestamp(since, timezone.utc), max(1, int(limit))),
        ).fetchall()
        return [_row(r) for r in rows]

    return _read(conn, run)


def count_since(host_id: str, kind: str, since: float, *, source: str | None = None) -> int:
    """How many of a host's ``kind`` lines were written since ``since`` (epoch)."""

    def run(c) -> int:
        sql = "SELECT count(*) FROM host_events WHERE host_id = %s AND kind = %s AND at >= %s"
        params: list[Any] = [host_id, kind, datetime.fromtimestamp(since, timezone.utc)]
        if source:
            sql += " AND source = %s"
            params.append(source)
        row = c.execute(sql, params).fetchone()
        return int(row[0] if not isinstance(row, Mapping) else next(iter(row.values())))

    return _read(None, run)


def _read(conn: Any, run):
    if conn is not None:
        return run(conn)
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as c:
        return run(c)


def prune(now: datetime | None = None, *, days: int = RETENTION_DAYS) -> dict[str, int]:
    """Drop lines older than the retention, and install sessions that ended long ago."""
    from control_plane.db import control_plane_transaction

    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)
    with control_plane_transaction() as conn:
        events = conn.execute("DELETE FROM host_events WHERE at < %s", (cutoff,)).rowcount
        sessions = conn.execute(
            "DELETE FROM host_setup_sessions WHERE expires_at < %s", (cutoff,)
        ).rowcount
    return {"events": int(events or 0), "sessions": int(sessions or 0)}


# ── Install sessions ─────────────────────────────────────────────────


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id: str, *, now: datetime | None = None) -> dict[str, Any]:
    """A new install session for ``user_id``: its id, its token, and when it expires.

    The token is returned once, here, and never stored.
    """
    from control_plane.db import control_plane_transaction

    if not user_id:
        raise ValueError("an install session belongs to an account")
    created = now or datetime.now(timezone.utc)
    session_id = f"setup-{secrets.token_hex(8)}"
    token = f"{SESSION_PREFIX}{secrets.token_urlsafe(24)}"
    expires = created + SESSION_TTL
    with control_plane_transaction() as conn:
        conn.execute(
            "INSERT INTO host_setup_sessions (session_id, token_sha256, user_id, created_at,"
            " expires_at) VALUES (%s, %s, %s, %s, %s)",
            (session_id, _hash(token), user_id, created, expires),
        )
    return {"session_id": session_id, "token": token, "expires_at": expires.timestamp()}


def session_for_token(token: str, *, now: datetime | None = None) -> dict[str, Any] | None:
    """The live session a token opens, or None (unknown, malformed or expired)."""
    from control_plane.db import control_plane_transaction

    token = str(token or "").strip()
    if not token.startswith(SESSION_PREFIX) or len(token) > 128:
        return None
    with control_plane_transaction() as conn:
        row = conn.execute(
            "SELECT session_id, user_id, host_id, state, expires_at FROM host_setup_sessions"
            " WHERE token_sha256 = %s",
            (_hash(token),),
        ).fetchone()
    if row is None:
        return None
    session = dict(
        row
        if isinstance(row, Mapping)
        else zip(("session_id", "user_id", "host_id", "state", "expires_at"), row)
    )
    if session["expires_at"] <= (now or datetime.now(timezone.utc)):
        return None
    return session


def get_session(session_id: str, user_id: str) -> dict[str, Any] | None:
    """An install session, only for the account that started it."""
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        row = conn.execute(
            "SELECT session_id, user_id, host_id, state, created_at, expires_at, last_event_at"
            " FROM host_setup_sessions WHERE session_id = %s AND user_id = %s",
            (session_id, user_id),
        ).fetchone()
    if row is None:
        return None
    keys = (
        "session_id",
        "user_id",
        "host_id",
        "state",
        "created_at",
        "expires_at",
        "last_event_at",
    )
    session = dict(row if isinstance(row, Mapping) else zip(keys, row))
    for key in ("created_at", "expires_at", "last_event_at"):
        if isinstance(session.get(key), datetime):
            session[key] = session[key].timestamp()
    return session


def note_session_step(
    session: Mapping[str, Any],
    *,
    state: str,
    host_id: str | None,
    conn: Any,
) -> str | None:
    """Move a session along as its installer reports, and bind it to its host once known.

    A host is bound only when the session's own account owns it, so a token
    cannot write into someone else's machine log. Returns the bound host.
    """
    bound = session.get("host_id")
    if host_id and not bound:
        owned = conn.execute(
            "SELECT 1 FROM hosts WHERE host_id = %s AND owner_user_id = %s",
            (host_id, session["user_id"]),
        ).fetchone()
        bound = host_id if owned else None
    conn.execute(
        "UPDATE host_setup_sessions SET state = %s, host_id = COALESCE(host_id, %s),"
        " last_event_at = clock_timestamp() WHERE session_id = %s",
        (state, bound, session["session_id"]),
    )
    return bound


def session_events(session_id: str, *, after_id: int = 0, limit: int = 200) -> list[dict[str, Any]]:
    """An install session's lines after ``after_id``, oldest first."""
    from control_plane.db import control_plane_transaction

    with control_plane_transaction() as conn:
        rows = conn.execute(
            f"SELECT {_COLUMNS} FROM host_events WHERE session_id = %s AND event_id > %s"
            " ORDER BY event_id LIMIT %s",
            (session_id, int(after_id), max(1, min(int(limit), 500))),
        ).fetchall()
    return [_row(r) for r in rows]
