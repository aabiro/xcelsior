"""One-to-one messages between people, and blocks.

Lean by design (migration 183): two people per conversation, plain text, no
attachments, no group threads.

* **A pair has one conversation.** ``dm_conversations`` stores the pair
  ordered (``user_low < user_high``) under a unique constraint, so two people
  opening a conversation at the same moment get the same row: the insert that
  loses the race finds the winner's.
* **Only the two people in it can see it.** Every read checks membership and
  answers "not found" otherwise, the same answer as for a conversation that
  does not exist. There is no admin view of anyone's messages.
* **A handle is the identity.** Starting a conversation or sending needs a
  username, because the other person is shown who wrote to them by handle.
* **A block stops messaging both ways** and says so to nobody: the refusal is
  the same whichever of the two blocked the other.
* **Read markers only move forward**, and only as far as a message that exists
  in the conversation, so a client cannot mark future messages read.
* **Archiving hides a conversation** until a new message arrives in it.
* **Presence is not handed to strangers.** The other person's online state
  and last-seen time appear only when their profile is public (where it is
  shown anyway) or once they have written in the conversation, and never when
  they turned presence off.
* **One notification per unread conversation.** A message notifies the
  recipient only when no unread message notification for that conversation is
  waiting; reading the conversation, or replying in it, clears it.

The functions take a psycopg cursor with ``dict_row`` rows (from
``db.auth_connection()``: these tables are in the identity domain) and leave
commit to the caller. Rate limits and live delivery live in
``routes/messages.py``.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import usernames

#: Longest message, in characters. ``ck_dm_messages_body`` (migration 183)
#: holds the same bound; ``tests/test_messages_body_limits.py`` fails if they part.
MAX_BODY_CHARS = 4000
#: Characters of a message shown in a list row, an event or a notification.
PREVIEW_CHARS = 140
PAGE_MESSAGES = 50
PAGE_CONVERSATIONS = 30
PAGE_BLOCKS = 100

#: Anti-spam: messages a person may send a minute, and conversations they may
#: start a day.
SENDS_PER_MINUTE = 30
NEW_CONVERSATIONS_PER_DAY = 20

#: Live events. These are addressed to people, not to a job or a host: the
#: stream delivers one only to the user ids in ``RECIPIENTS_KEY``.
EVENT_MESSAGE = "dm.message"
EVENT_READ = "dm.read"
USER_TARGETED_EVENTS = frozenset({EVENT_MESSAGE, EVENT_READ})
RECIPIENTS_KEY = "recipient_user_ids"

#: ``notifications.entity_type`` of a message notification.
NOTIFICATION_ENTITY = "dm_conversation"
NOTIFICATION_TYPE = "message"

#: Kept out of a stored message: control characters other than tab and newline
#: (NUL cannot be stored at all), so plain text stays plain text.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class MessagingError(Exception):
    """A refusal the API answers with ``status`` and the machine-readable ``code``."""

    def __init__(self, code: str, status: int, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message
        self.extra = extra


def _not_found() -> MessagingError:
    return MessagingError("not_found", 404, "Conversation not found")


def _cannot_message() -> MessagingError:
    # One answer for both directions: neither side learns who blocked whom.
    return MessagingError("cannot_message", 403, "You can't message this person.")


def _username_required() -> MessagingError:
    return MessagingError("username_required", 409, "Choose a username before sending messages.")


# ── Shapes ──────────────────────────────────────────────────────────────


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def presence(
    last_seen_at: datetime | None, show_presence: bool | None, *, now: datetime | None = None
) -> dict:
    """``{state: online|offline|hidden, last_seen_at}`` as the profile contract shapes it.

    A person who turned presence off is ``hidden`` with no time at all. Online
    means seen within ``profiles.ONLINE_WINDOW_SEC``, the profile page's rule.
    """
    from profiles import ONLINE_WINDOW_SEC

    if show_presence is False:
        return {"state": "hidden", "last_seen_at": None}
    if last_seen_at is None:
        return {"state": "offline", "last_seen_at": None}
    if last_seen_at.tzinfo is None:
        last_seen_at = last_seen_at.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    online = (current - last_seen_at).total_seconds() <= ONLINE_WINDOW_SEC
    return {"state": "online" if online else "offline", "last_seen_at": _iso(last_seen_at)}


def preview(body: str) -> str:
    """The start of a message on one line, for lists, events and notifications."""
    flat = " ".join(str(body or "").split())
    if len(flat) <= PREVIEW_CHARS:
        return flat
    return flat[: PREVIEW_CHARS - 1].rstrip() + "…"


def _face(row: dict, prefix: str) -> tuple[str, str, str | None]:
    """``(handle, display_name, avatar_url)`` of a person in a row of columns named ``{prefix}*``.

    A name and a photo are shown only for someone who published a profile
    (``profiles.display_name`` and the public avatar route, which answers only
    for a visible profile); everyone else is their handle and initials.
    Messaging is not a way to learn a private person's name or face.
    """
    from profiles import avatar_path, display_name

    handle = str(row[f"{prefix}username"] or "")
    if not row.get(f"{prefix}is_public"):
        return handle, handle, None
    name = display_name(
        {
            "username": handle,
            "name": row.get(f"{prefix}name"),
            "account_type": row.get(f"{prefix}account_type"),
            "business_display_name": row.get(f"{prefix}business_display_name"),
        }
    )
    return handle, name or handle, avatar_path(handle, row.get(f"{prefix}avatar_version"))


def _peer(row: dict) -> dict:
    handle, name, avatar = _face(row, "peer_")
    # Presence reaches the other person only from someone who published a
    # profile (which shows it anyway) or who has written in this conversation.
    # Opening a conversation sends nothing and is never seen by the person it
    # names, so otherwise anyone could watch when a private account is online.
    engaged = bool(row.get("peer_is_public")) or bool(row.get("peer_has_written"))
    return {
        "handle": handle,
        "display_name": name,
        "avatar_url": avatar,
        # Whether ``/@handle`` shows them; a private profile is a 404 to others.
        "public_profile": bool(row.get("peer_is_public")),
        "presence": (
            presence(row.get("peer_last_seen_at"), row.get("peer_show_presence"))
            if engaged
            else {"state": "hidden", "last_seen_at": None}
        ),
    }


def _summary(row: dict, me: str) -> dict:
    last = None
    if row.get("last_message_id") is not None:
        last = {
            "message_id": int(row["last_message_id"]),
            "from_me": row["last_sender_id"] == me,
            "preview": preview(row["last_body"]),
            "created_at": _iso(row["last_created_at"]),
        }
    return {
        "conversation_id": str(row["conversation_id"]),
        "peer": _peer(row),
        "last_message": last,
        "unread_count": int(row["unread_count"] or 0),
        "last_read_message_id": int(row["last_read_message_id"] or 0),
        "archived": row["archived_at"] is not None,
        "blocked_by_me": bool(row["blocked_by_me"]),
    }


def clean_body(raw: Any) -> str:
    """The stored form of a message: plain text, trimmed, within the limit."""
    text = str(raw or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text).strip()
    if not 1 <= len(text) <= MAX_BODY_CHARS:
        raise MessagingError(
            "body_length",
            422,
            f"A message is 1 to {MAX_BODY_CHARS} characters.",
            max=MAX_BODY_CHARS,
        )
    return text


# ── Lookups ─────────────────────────────────────────────────────────────

_SUMMARY_SELECT = """
SELECT c.conversation_id,
       peer.user_id        AS peer_id,
       peer.username       AS peer_username,
       peer.name           AS peer_name,
       peer.account_type   AS peer_account_type,
       peer.business_display_name AS peer_business_display_name,
       peer.last_seen_at   AS peer_last_seen_at,
       p.is_public         AS peer_is_public,
       p.show_presence     AS peer_show_presence,
       av.updated_at       AS peer_avatar_version,
       lm.message_id       AS last_message_id,
       lm.sender_id        AS last_sender_id,
       lm.body             AS last_body,
       lm.created_at       AS last_created_at,
       COALESCE(rs.last_read_message_id, 0) AS last_read_message_id,
       rs.archived_at,
       (SELECT count(*) FROM dm_messages x
         WHERE x.conversation_id = c.conversation_id
           AND x.message_id > COALESCE(rs.last_read_message_id, 0)
           AND x.sender_id <> %(me)s) AS unread_count,
       EXISTS (SELECT 1 FROM user_blocks b
                WHERE b.blocker_id = %(me)s AND b.blocked_id = peer.user_id) AS blocked_by_me,
       EXISTS (SELECT 1 FROM dm_messages pm
                WHERE pm.conversation_id = c.conversation_id
                  AND pm.sender_id = peer.user_id) AS peer_has_written
  FROM dm_conversations c
  JOIN users peer
    ON peer.user_id = CASE WHEN c.user_low = %(me)s THEN c.user_high ELSE c.user_low END
  LEFT JOIN user_profiles p ON p.user_id = peer.user_id
  LEFT JOIN user_avatars av ON av.user_id = peer.user_id
  LEFT JOIN dm_read_state rs
    ON rs.conversation_id = c.conversation_id AND rs.user_id = %(me)s
  LEFT JOIN LATERAL (
        SELECT m.message_id, m.sender_id, left(m.body, %(preview)s) AS body, m.created_at
          FROM dm_messages m
         WHERE m.conversation_id = c.conversation_id
         ORDER BY m.message_id DESC
         LIMIT 1
  ) lm ON true
 WHERE (c.user_low = %(me)s OR c.user_high = %(me)s)
"""


def _conversation_uuid(raw: Any) -> str:
    try:
        return str(uuid.UUID(str(raw)))
    except (ValueError, TypeError, AttributeError):
        raise _not_found() from None


def _membership(cur: Any, me: str, conversation_id: Any, *, lock: bool = False) -> dict:
    """The conversation's pair, or not-found for anyone outside it."""
    cid = _conversation_uuid(conversation_id)
    row = cur.execute(
        "SELECT conversation_id, user_low, user_high FROM dm_conversations "
        "WHERE conversation_id = %s AND (user_low = %s OR user_high = %s)"
        + (" FOR UPDATE" if lock else ""),
        (cid, me, me),
    ).fetchone()
    if row is None:
        raise _not_found()
    peer = row["user_high"] if row["user_low"] == me else row["user_low"]
    return {"conversation_id": str(row["conversation_id"]), "peer_id": peer}


def blocked_between(cur: Any, a: str, b: str) -> bool:
    """Either of the two has blocked the other."""
    row = cur.execute(
        "SELECT 1 FROM user_blocks WHERE (blocker_id = %s AND blocked_id = %s) "
        "OR (blocker_id = %s AND blocked_id = %s) LIMIT 1",
        (a, b, b, a),
    ).fetchone()
    return row is not None


def summary(cur: Any, me: str, conversation_id: Any) -> dict:
    """One conversation as the inbox shows it; not-found unless *me* is in it."""
    cid = _conversation_uuid(conversation_id)
    row = cur.execute(
        _SUMMARY_SELECT + " AND c.conversation_id = %(cid)s",
        {"me": me, "cid": cid, "preview": PREVIEW_CHARS * 2},
    ).fetchone()
    if row is None:
        raise _not_found()
    return _summary(row, me)


def list_conversations(
    cur: Any, me: str, *, archived: bool = False, cursor: int | None = None
) -> dict:
    """The person's conversations with at least one message, newest activity first.

    ``archived`` lists the archived ones instead. ``cursor`` is the
    ``next_cursor`` of the previous page (the last row's newest message id).
    """
    sql = _SUMMARY_SELECT + " AND lm.message_id IS NOT NULL"
    sql += " AND rs.archived_at IS NOT NULL" if archived else " AND rs.archived_at IS NULL"
    params: dict[str, Any] = {
        "me": me,
        "preview": PREVIEW_CHARS * 2,
        "limit": PAGE_CONVERSATIONS + 1,
    }
    if cursor is not None:
        sql += " AND lm.message_id < %(cursor)s"
        params["cursor"] = int(cursor)
    sql += " ORDER BY lm.message_id DESC LIMIT %(limit)s"
    rows = cur.execute(sql, params).fetchall()
    more = len(rows) > PAGE_CONVERSATIONS
    rows = rows[:PAGE_CONVERSATIONS]
    return {
        "items": [_summary(r, me) for r in rows],
        "next_cursor": str(rows[-1]["last_message_id"]) if more and rows else None,
    }


def unread_count(cur: Any, me: str) -> dict:
    """Unread messages, and the conversations holding them, outside the archive."""
    row = cur.execute(
        """
        SELECT count(m.message_id) AS messages,
               count(DISTINCT m.conversation_id) AS conversations
          FROM dm_conversations c
          LEFT JOIN dm_read_state rs
            ON rs.conversation_id = c.conversation_id AND rs.user_id = %(me)s
          JOIN dm_messages m
            ON m.conversation_id = c.conversation_id
           AND m.message_id > COALESCE(rs.last_read_message_id, 0)
           AND m.sender_id <> %(me)s
         WHERE (c.user_low = %(me)s OR c.user_high = %(me)s)
           AND rs.archived_at IS NULL
        """,
        {"me": me},
    ).fetchone()
    return {
        "messages": int(row["messages"] or 0),
        "conversations": int(row["conversations"] or 0),
    }


def messages_page(cur: Any, me: str, conversation_id: Any, *, before: int | None = None) -> dict:
    """Up to ``PAGE_MESSAGES`` messages older than ``before``, oldest first."""
    pair = _membership(cur, me, conversation_id)
    params: list[Any] = [pair["conversation_id"]]
    sql = (
        "SELECT message_id, sender_id, body, created_at FROM dm_messages WHERE conversation_id = %s"
    )
    if before is not None:
        sql += " AND message_id < %s"
        params.append(int(before))
    sql += " ORDER BY message_id DESC LIMIT %s"
    params.append(PAGE_MESSAGES + 1)
    rows = cur.execute(sql, params).fetchall()
    more = len(rows) > PAGE_MESSAGES
    rows = rows[:PAGE_MESSAGES]
    rows.reverse()
    return {
        "conversation": summary(cur, me, pair["conversation_id"]),
        "items": [
            {
                "message_id": int(r["message_id"]),
                "from_me": r["sender_id"] == me,
                "body": r["body"],
                "created_at": _iso(r["created_at"]),
            }
            for r in rows
        ],
        "next_before": str(rows[0]["message_id"]) if more and rows else None,
    }


# ── Changes ─────────────────────────────────────────────────────────────


def _require_handle(my_username: str | None) -> None:
    if not (my_username or "").strip():
        raise _username_required()


def open_conversation(
    cur: Any,
    me: str,
    my_username: str | None,
    handle: str,
    *,
    before_create: Callable[[], None] = lambda: None,
) -> tuple[dict, bool]:
    """Get or create the conversation with *handle*; ``(summary, created)``.

    ``before_create`` runs only when a new conversation is about to be made
    (the daily limit on new conversations raises from it).
    """
    _require_handle(my_username)
    found = usernames.resolve(cur, handle)
    if found is None:
        raise MessagingError("not_found", 404, "No one has that username.")
    peer = found[0]
    if peer == me:
        raise MessagingError("self", 400, "You can't message yourself.")
    if blocked_between(cur, me, peer):
        raise _cannot_message()
    low, high = sorted((me, peer))
    row = cur.execute(
        "SELECT conversation_id FROM dm_conversations WHERE user_low = %s AND user_high = %s",
        (low, high),
    ).fetchone()
    created = False
    if row is None:
        before_create()
        row = cur.execute(
            "INSERT INTO dm_conversations (user_low, user_high) VALUES (%s, %s) "
            "ON CONFLICT (user_low, user_high) DO NOTHING RETURNING conversation_id",
            (low, high),
        ).fetchone()
        created = row is not None
        if row is None:
            # The other person (or another tab) created it first: the unique
            # pair decided the race, so take theirs.
            row = cur.execute(
                "SELECT conversation_id FROM dm_conversations "
                "WHERE user_low = %s AND user_high = %s",
                (low, high),
            ).fetchone()
    return summary(cur, me, row["conversation_id"]), created


def send(
    cur: Any,
    me: str,
    my_username: str | None,
    conversation_id: Any,
    raw_body: Any,
    *,
    before_insert: Callable[[], None] = lambda: None,
) -> dict:
    """Store a message and bring the conversation back for both people.

    Returns ``{message, peer_id, notification_id}``; ``notification_id`` is the
    notice created for the recipient (None when one is already waiting or
    they turned notifications off), to be delivered after commit.
    """
    _require_handle(my_username)
    body = clean_body(raw_body)
    # The row lock serialises sends in one conversation, so the check for a
    # waiting notification and the insert of a new one cannot interleave.
    pair = _membership(cur, me, conversation_id, lock=True)
    cid, peer = pair["conversation_id"], pair["peer_id"]
    if blocked_between(cur, me, peer):
        raise _cannot_message()
    before_insert()
    msg = cur.execute(
        "INSERT INTO dm_messages (conversation_id, sender_id, body) VALUES (%s, %s, %s) "
        "RETURNING message_id, created_at",
        (cid, me, body),
    ).fetchone()
    message_id = int(msg["message_id"])
    # The sender has read their own message; a new message un-archives the
    # conversation for both people.
    cur.execute(
        """
        INSERT INTO dm_read_state (conversation_id, user_id, last_read_message_id, archived_at)
        VALUES (%(cid)s, %(me)s, %(mid)s, NULL), (%(cid)s, %(peer)s, 0, NULL)
        ON CONFLICT (conversation_id, user_id) DO UPDATE
           SET archived_at = NULL,
               last_read_message_id = CASE
                   WHEN dm_read_state.user_id = %(me)s
                   THEN GREATEST(dm_read_state.last_read_message_id, EXCLUDED.last_read_message_id)
                   ELSE dm_read_state.last_read_message_id END
        """,
        {"cid": cid, "me": me, "peer": peer, "mid": message_id},
    )
    # Replying reads the conversation, so it reads the sender's waiting notice
    # too; left unread, it would collapse away every later notification.
    _read_notification(cur, me, cid)
    notification_id = _notify_recipient(cur, cid, peer, my_username or "", body)
    return {
        "message": {
            "message_id": message_id,
            "from_me": True,
            "body": body,
            "created_at": _iso(msg["created_at"]),
        },
        "conversation_id": cid,
        "peer_id": peer,
        "notification_id": notification_id,
    }


def _notify_recipient(cur: Any, cid: str, peer: str, sender_handle: str, body: str) -> str | None:
    """One unread notice per conversation: none if one is already waiting."""
    recipient = cur.execute(
        "SELECT email, notifications_enabled FROM users WHERE user_id = %s", (peer,)
    ).fetchone()
    if recipient is None or not recipient["email"]:
        return None
    if recipient["notifications_enabled"] is not None and not recipient["notifications_enabled"]:
        return None
    waiting = cur.execute(
        "SELECT 1 FROM notifications WHERE user_id = %s AND entity_type = %s "
        "AND entity_id = %s AND read = 0 LIMIT 1",
        (peer, NOTIFICATION_ENTITY, cid),
    ).fetchone()
    if waiting is not None:
        return None
    from db import NotificationStore

    nid = NotificationStore.create(
        recipient["email"],
        NOTIFICATION_TYPE,
        f"New message from @{sender_handle}",
        preview(body),
        {"conversation_id": cid, "source_event": EVENT_MESSAGE},
        action_url=f"/dashboard/messages/{cid}",
        entity_type=NOTIFICATION_ENTITY,
        entity_id=cid,
        conn=cur,
    )
    return nid or None


def _read_notification(cur: Any, me: str, cid: str) -> None:
    cur.execute(
        "UPDATE notifications SET read = 1 WHERE user_id = %s AND entity_type = %s "
        "AND entity_id = %s AND read = 0",
        (me, NOTIFICATION_ENTITY, cid),
    )


def mark_read(cur: Any, me: str, conversation_id: Any, message_id: int) -> dict:
    """Move *me*'s read marker forward to *message_id* (never back, never past the last message).

    Once nothing is unread, the conversation's waiting notification is read too.
    """
    pair = _membership(cur, me, conversation_id)
    cid = pair["conversation_id"]
    target = cur.execute(
        "SELECT max(message_id) AS mid FROM dm_messages "
        "WHERE conversation_id = %s AND message_id <= %s",
        (cid, int(message_id)),
    ).fetchone()["mid"]
    marker = cur.execute(
        """
        INSERT INTO dm_read_state (conversation_id, user_id, last_read_message_id)
        VALUES (%s, %s, %s)
        ON CONFLICT (conversation_id, user_id) DO UPDATE
           SET last_read_message_id =
               GREATEST(dm_read_state.last_read_message_id, EXCLUDED.last_read_message_id)
        RETURNING last_read_message_id
        """,
        (cid, me, int(target or 0)),
    ).fetchone()["last_read_message_id"]
    unread = cur.execute(
        "SELECT count(*) AS n FROM dm_messages "
        "WHERE conversation_id = %s AND message_id > %s AND sender_id <> %s",
        (cid, marker, me),
    ).fetchone()["n"]
    if not unread:
        _read_notification(cur, me, cid)
    return {
        "conversation_id": cid,
        "last_read_message_id": int(marker),
        "unread_count": int(unread),
    }


def set_archived(cur: Any, me: str, conversation_id: Any, archived: bool) -> dict:
    pair = _membership(cur, me, conversation_id)
    cur.execute(
        """
        INSERT INTO dm_read_state (conversation_id, user_id, archived_at)
        VALUES (%(cid)s, %(me)s, CASE WHEN %(on)s THEN clock_timestamp() END)
        ON CONFLICT (conversation_id, user_id) DO UPDATE
           SET archived_at = CASE WHEN %(on)s
                                  THEN COALESCE(dm_read_state.archived_at, clock_timestamp())
                                  END
        """,
        {"cid": pair["conversation_id"], "me": me, "on": bool(archived)},
    )
    return {"conversation_id": pair["conversation_id"], "archived": bool(archived)}


def _resolve_other(cur: Any, me: str, handle: str) -> tuple[str, str]:
    found = usernames.resolve(cur, handle)
    if found is None:
        raise MessagingError("not_found", 404, "No one has that username.")
    if found[0] == me:
        raise MessagingError("self", 400, "You can't block yourself.")
    return found


def block(cur: Any, me: str, handle: str) -> dict:
    peer, current = _resolve_other(cur, me, handle)
    cur.execute(
        "INSERT INTO user_blocks (blocker_id, blocked_id) VALUES (%s, %s) "
        "ON CONFLICT (blocker_id, blocked_id) DO NOTHING",
        (me, peer),
    )
    return {"handle": current, "blocked": True}


def unblock(cur: Any, me: str, handle: str) -> dict:
    peer, current = _resolve_other(cur, me, handle)
    cur.execute("DELETE FROM user_blocks WHERE blocker_id = %s AND blocked_id = %s", (me, peer))
    return {"handle": current, "blocked": False}


def list_blocks(cur: Any, me: str, *, cursor: str | None = None) -> dict:
    """The people *me* blocked, newest first. ``cursor`` is the previous page's ``next_cursor``."""
    params: dict[str, Any] = {"me": me, "limit": PAGE_BLOCKS + 1}
    sql = """
        SELECT b.blocked_id, b.created_at,
               u.username AS u_username, u.name AS u_name, u.account_type AS u_account_type,
               u.business_display_name AS u_business_display_name,
               p.is_public AS u_is_public, av.updated_at AS u_avatar_version
          FROM user_blocks b
          JOIN users u ON u.user_id = b.blocked_id
          LEFT JOIN user_profiles p ON p.user_id = b.blocked_id
          LEFT JOIN user_avatars av ON av.user_id = b.blocked_id
         WHERE b.blocker_id = %(me)s AND u.username IS NOT NULL
    """
    if cursor:
        stamp, _, after_id = str(cursor).partition("|")
        try:
            at = datetime.fromisoformat(stamp)
        except ValueError:
            raise MessagingError("bad_cursor", 400, "That page cursor is not valid.") from None
        sql += " AND (b.created_at, b.blocked_id) < (%(at)s, %(after)s)"
        params.update(at=at, after=after_id)
    sql += " ORDER BY b.created_at DESC, b.blocked_id DESC LIMIT %(limit)s"
    rows = cur.execute(sql, params).fetchall()
    more = len(rows) > PAGE_BLOCKS
    rows = rows[:PAGE_BLOCKS]
    items = []
    for r in rows:
        handle, name, avatar = _face(r, "u_")
        items.append(
            {
                "handle": handle,
                "display_name": name,
                "avatar_url": avatar,
                "blocked_at": _iso(r["created_at"]),
            }
        )
    next_cursor = None
    if more and rows:
        last = rows[-1]
        next_cursor = f"{_iso(last['created_at'])}|{last['blocked_id']}"
    return {"items": items, "next_cursor": next_cursor}


# ── Live events ─────────────────────────────────────────────────────────


def message_event(sent: dict, me: str) -> dict:
    """``dm.message`` for both people: ids and a short preview, never the whole body."""
    msg = sent["message"]
    return {
        "conversation_id": sent["conversation_id"],
        "message_id": msg["message_id"],
        "sender_id": me,
        "preview": preview(msg["body"]),
        "created_at": msg["created_at"],
        RECIPIENTS_KEY: sorted({me, sent["peer_id"]}),
    }


def read_event(read: dict, me: str) -> dict:
    """``dm.read`` for the reader's own other tabs and badge."""
    return {
        "conversation_id": read["conversation_id"],
        "last_read_message_id": read["last_read_message_id"],
        RECIPIENTS_KEY: [me],
    }


def event_visible_to(user: dict, data: dict) -> bool:
    """Whether a person-addressed event may reach *user*'s stream.

    Only the named recipients, and no exception for a platform admin: being
    able to see every job does not make someone a party to a conversation.
    """
    recipients = data.get(RECIPIENTS_KEY)
    if not isinstance(recipients, list):
        return False
    me = str(user.get("user_id") or "")
    return bool(me) and me in {str(r) for r in recipients}
