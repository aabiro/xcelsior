"""Routes: how many people have the site open, reported by every page and read by an admin."""

from fastapi import APIRouter, Request, Response

import site_presence
from routes._deps import (
    _get_current_user,
    _get_real_client_ip,
    _is_platform_admin,
    _require_admin,
    log,
)
from synthetic_accounts import is_monitor_account

router = APIRouter()


@router.post("/api/presence/beat", tags=["Presence"], status_code=204)
def api_presence_beat(request: Request) -> Response:
    """An open page says it is still open. Answers nothing, whoever asks."""
    agent = request.headers.get("user-agent", "")[:512]
    if not site_presence.is_automated(agent):
        try:
            user = _get_current_user(request)
        except Exception:
            # A session that cannot be read is still a person with the page open.
            log.debug("presence could not read the session", exc_info=True)
            user = None
        # The count is of other people: the admin reading it is not in it.
        if not _is_platform_admin(user) and not is_monitor_account(user):
            site_presence.record(
                user_id=str((user or {}).get("user_id") or "") or None,
                address=_get_real_client_ip(request),
                user_agent=agent,
            )
    return Response(status_code=204)


@router.get("/api/admin/online", tags=["Admin"])
def api_admin_online(request: Request) -> dict:
    """People with the site open right now. Admins and monitors are not counted."""
    _require_admin(request)
    people = site_presence.online()
    return {
        "ok": True,
        "status": "unavailable" if people is None else "ok",
        "online": people,
        "window_seconds": site_presence.ONLINE_SECONDS,
    }
