"""Routes: one-to-one messages and blocks (``core/messages.py`` holds the rules).

Every route is for a person signed in to Xcelsior. Messages are written to
people, so a machine credential, an API key or a third-party connector can
neither read nor send them: an agent acting here would be speaking for
someone to someone else without either of them seeing it first.

Live delivery: a sent message publishes ``dm.message`` (and a read marker
``dm.read``) through ``db.emit_event``, the NOTIFY channel every API worker
relays into its SSE fan-out. ``GET /api/stream`` passes these events only to
the user ids the event names (``routes.health._dashboard_event_visible``).
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

import messages
from routes._deps import _is_interactive_human, _require_user_grant, _take_shared_rate_slot

router = APIRouter()

_SEND_RATE_NAMESPACE = "runtime.dm_send_rate_limit"
_NEW_CONVERSATION_RATE_NAMESPACE = "runtime.dm_new_conversation_rate_limit"
_SEND_BUCKETS: dict[str, deque] = defaultdict(deque)
_NEW_CONVERSATION_BUCKETS: dict[str, deque] = defaultdict(deque)
_SEND_LOCK = threading.Lock()
_NEW_CONVERSATION_LOCK = threading.Lock()


class OpenConversationBody(BaseModel):
    handle: str = Field(min_length=1, max_length=64)


class SendMessageBody(BaseModel):
    # The real bound is ``messages.MAX_BODY_CHARS`` after trimming; this one
    # only stops an oversized request before it is read into a query.
    body: str = Field(max_length=messages.MAX_BODY_CHARS * 4)


class MarkReadBody(BaseModel):
    message_id: int = Field(ge=0)


def _require_messaging_person(request: Request) -> dict:
    """A person at a first-party session: refuses machines, API keys and connectors."""
    user = _require_user_grant(request)
    if not _is_interactive_human(user) or not user.get("user_id"):
        raise HTTPException(403, "Messages are for a person signed in to Xcelsior")
    return user


def _refusal(err: messages.MessagingError) -> HTTPException:
    headers = None
    if "retry_after" in err.extra:
        headers = {"Retry-After": str(err.extra["retry_after"])}
    return HTTPException(
        err.status,
        detail={"error": {"code": err.code, "message": err.message, **err.extra}},
        headers=headers,
    )


def _in_transaction(work: Callable[[Any], Any]) -> Any:
    """Run *work* with a dict-row cursor in one committed transaction."""
    from db import auth_connection

    try:
        with auth_connection() as conn:
            with conn.cursor() as cur:
                return work(cur)
    except messages.MessagingError as err:
        raise _refusal(err) from None


def _my_username(cur: Any, user_id: str) -> str | None:
    row = cur.execute("SELECT username FROM users WHERE user_id = %s", (user_id,)).fetchone()
    return row["username"] if row else None


def _rate_slot(namespace: str, buckets: dict, lock, key: str, *, limit: int, window: int) -> bool:
    return _take_shared_rate_slot(
        namespace, key, time.time(), limit=limit, window_sec=window, buckets=buckets, lock=lock
    )


def _send_slot(user_id: str) -> Callable[[], None]:
    def take() -> None:
        if not _rate_slot(
            _SEND_RATE_NAMESPACE,
            _SEND_BUCKETS,
            _SEND_LOCK,
            user_id,
            limit=messages.SENDS_PER_MINUTE,
            window=60,
        ):
            raise messages.MessagingError(
                "rate_limited",
                429,
                "You're sending messages too quickly. Wait a minute and try again.",
                retry_after=60,
            )

    return take


def _new_conversation_slot(user_id: str) -> Callable[[], None]:
    def take() -> None:
        if not _rate_slot(
            _NEW_CONVERSATION_RATE_NAMESPACE,
            _NEW_CONVERSATION_BUCKETS,
            _NEW_CONVERSATION_LOCK,
            user_id,
            limit=messages.NEW_CONVERSATIONS_PER_DAY,
            window=86400,
        ):
            raise messages.MessagingError(
                "new_conversation_limit",
                429,
                "You've started as many new conversations as you can today.",
                retry_after=3600,
            )

    return take


def _publish(event_type: str, data: dict) -> None:
    try:
        from db import emit_event

        emit_event(event_type, data)
    except Exception:  # live delivery is best effort; the message is stored
        pass


@router.get("/api/messages/conversations", tags=["Messages"])
def api_list_conversations(
    request: Request,
    cursor: int | None = Query(None, ge=1),
    archived: bool = False,
):
    """Your conversations, newest activity first; ``archived=1`` lists the archived ones."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])
    return _in_transaction(
        lambda cur: messages.list_conversations(cur, me, archived=archived, cursor=cursor)
    )


@router.post("/api/messages/conversations", tags=["Messages"])
def api_open_conversation(request: Request, body: OpenConversationBody):
    """Get or start the conversation with a person, by their handle."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])

    def work(cur):
        conversation, created = messages.open_conversation(
            cur,
            me,
            _my_username(cur, me),
            body.handle,
            before_create=_new_conversation_slot(me),
        )
        return {"conversation": conversation, "created": created}

    return _in_transaction(work)


@router.get("/api/messages/conversations/{conversation_id}/messages", tags=["Messages"])
def api_list_messages(
    request: Request, conversation_id: str, before: int | None = Query(None, ge=1)
):
    """Messages in a conversation you are in, 50 at a time, oldest first."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])
    return _in_transaction(
        lambda cur: messages.messages_page(cur, me, conversation_id, before=before)
    )


@router.post("/api/messages/conversations/{conversation_id}/messages", tags=["Messages"])
def api_send_message(request: Request, conversation_id: str, body: SendMessageBody):
    """Send a plain-text message (1 to 4,000 characters after trimming)."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])

    sent = _in_transaction(
        lambda cur: messages.send(
            cur,
            me,
            _my_username(cur, me),
            conversation_id,
            body.body,
            before_insert=_send_slot(me),
        )
    )
    _publish(messages.EVENT_MESSAGE, messages.message_event(sent, me))
    if sent["notification_id"]:
        from db import NotificationStore

        threading.Thread(
            target=NotificationStore.deliver, args=(sent["notification_id"],), daemon=True
        ).start()
    return {"message": sent["message"], "conversation_id": sent["conversation_id"]}


@router.post("/api/messages/conversations/{conversation_id}/read", tags=["Messages"])
def api_mark_read(request: Request, conversation_id: str, body: MarkReadBody):
    """Move your read marker forward to a message (it never moves back)."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])
    read = _in_transaction(
        lambda cur: messages.mark_read(cur, me, conversation_id, body.message_id)
    )
    _publish(messages.EVENT_READ, messages.read_event(read, me))
    return read


@router.put("/api/messages/conversations/{conversation_id}/archive", tags=["Messages"])
def api_archive_conversation(request: Request, conversation_id: str):
    """Archive a conversation for yourself; a new message brings it back."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])
    return _in_transaction(lambda cur: messages.set_archived(cur, me, conversation_id, True))


@router.delete("/api/messages/conversations/{conversation_id}/archive", tags=["Messages"])
def api_unarchive_conversation(request: Request, conversation_id: str):
    """Bring an archived conversation back to your inbox."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])
    return _in_transaction(lambda cur: messages.set_archived(cur, me, conversation_id, False))


@router.get("/api/messages/unread-count", tags=["Messages"])
def api_messages_unread_count(request: Request):
    """Unread messages, and the conversations holding them, outside the archive."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])
    return _in_transaction(lambda cur: messages.unread_count(cur, me))


@router.get("/api/messages/blocks", tags=["Messages"])
def api_list_blocks(request: Request, cursor: str | None = Query(None, max_length=128)):
    """The people you blocked, newest first."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])
    return _in_transaction(lambda cur: messages.list_blocks(cur, me, cursor=cursor))


@router.put("/api/messages/blocks/{handle}", tags=["Messages"])
def api_block(request: Request, handle: str):
    """Block a person: neither of you can message the other until you unblock."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])
    return _in_transaction(lambda cur: messages.block(cur, me, handle))


@router.delete("/api/messages/blocks/{handle}", tags=["Messages"])
def api_unblock(request: Request, handle: str):
    """Unblock a person."""
    user = _require_messaging_person(request)
    me = str(user["user_id"])
    return _in_transaction(lambda cur: messages.unblock(cur, me, handle))
