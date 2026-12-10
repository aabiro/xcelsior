"""Public profiles: ``/api/profiles/*`` and the admin switches for partner profiles (kind, core).

Every read under ``/api/profiles/`` is public (``PUBLIC_PATH_PREFIXES``) and
still reads the optional session, so the owner, the viewer's star and the
viewer's own review eligibility are right. Every write is said in public in
someone's name (a card, a star, a review, a reply, a partner's facts) and no
agent tool previews one, so only the person at a first-party session may make
it (``_require_profile_person``): a machine credential, an API key or a
third-party connector is refused.

The rules live in ``core/profiles.py``; this module turns its refusals into
HTTP answers. Shapes match ``api/frontend/src/lib/profile-api.ts``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Iterator, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

import profiles
from profiles import ProfileError
from routes._deps import (
    _get_current_user,
    _is_interactive_human,
    _require_admin,
    _require_user_grant,
    _take_shared_rate_slot,
    append_user_audit_event,
)

log = logging.getLogger("xcelsior")

router = APIRouter()

_REVIEW_RATE_BUCKETS: defaultdict[str, deque] = defaultdict(deque)
_REVIEW_RATE_LOCK = threading.Lock()
_REVIEW_RATE_NAMESPACE = "runtime.profile_review_rate_limit"

#: The badge is read live from the facts, so it may be cached only briefly.
_BADGE_CACHE = "public, max-age=300"
#: An SVG served from the API's origin must never run anything.
_SVG_HEADERS = {
    "Cache-Control": _BADGE_CACHE,
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
    "X-Content-Type-Options": "nosniff",
}


@contextmanager
def _refusals() -> Iterator[None]:
    try:
        yield
    except ProfileError as exc:
        detail = {"error": {"code": exc.code, "message": exc.message}}
        raise HTTPException(exc.status, detail) from exc


def _visitor(request: Request) -> dict | None:
    """The signed-in viewer of a public read, or None. A bad credential reads as a visitor."""
    try:
        return _get_current_user(request)
    except HTTPException:
        return None


def _require_profile_person(request: Request) -> dict:
    """A person at a first-party session: refuses machines, API keys and connectors."""
    user = _require_user_grant(request)
    if not _is_interactive_human(user):
        raise HTTPException(
            403,
            {
                "error": {
                    "code": "person_required",
                    "message": "Only the person signed in to Xcelsior can change a profile",
                }
            },
        )
    return user


def _account(cur, user: dict) -> dict:
    """The account row behind an authenticated principal; social actions need one."""
    row = profiles.viewer_row(cur, user)
    if not row:
        raise ProfileError(403, "account_required", "Sign in with an Xcelsior account")
    return row


# ── Bodies ────────────────────────────────────────────────────────────


class TitleChoice(BaseModel):
    source: Literal["tier", "badge"]
    key: str = Field(min_length=1, max_length=40)


class LinksPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    github: str | None = Field(None, max_length=200)
    huggingface: str | None = Field(None, max_length=200)
    website: str | None = Field(None, max_length=400)


class ProfilePatchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_public: bool | None = None
    tagline: str | None = Field(None, max_length=2000)
    about: str | None = Field(None, max_length=10000)
    title: TitleChoice | None = None
    backdrop: str | None = Field(None, max_length=20)
    frame: str | None = Field(None, max_length=20)
    show_earnings: bool | None = None
    show_presence: bool | None = None
    links: LinksPatch | None = None
    showcase: list[str] | None = Field(None, max_length=10)


class ReviewBody(BaseModel):
    job_id: str = Field(min_length=1, max_length=200)
    stars: int = Field(ge=1, le=5)
    tags: list[str] = Field(default_factory=list, max_length=8)
    body: str = Field("", max_length=4000)


class ReplyBody(BaseModel):
    reply: str = Field(max_length=2000)


class DeclaredFact(BaseModel):
    key: str = Field(max_length=80)
    value: str = Field(max_length=400)


class PartnerFactsBody(BaseModel):
    facts: list[DeclaredFact] = Field(max_length=64)


class KindBody(BaseModel):
    kind: Literal["member", "partner"]


# ── Fixed paths first (a handle can never be `me`) ────────────────────


@router.get("/api/profiles/public-index", tags=["Profiles"])
def api_profiles_public_index():
    """Every public profile, newest first, for the sitemap."""
    with profiles.cursor() as cur:
        return profiles.public_index(cur)


@router.get("/api/profiles/me", tags=["Profiles"])
def api_profiles_me(request: Request):
    """My profile as it stands and what I may choose. Creates nothing."""
    user = _require_user_grant(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.my_profile(cur, _account(cur, user))


@router.patch("/api/profiles/me", tags=["Profiles"])
def api_profiles_update_me(body: ProfilePatchBody, request: Request):
    """Change my profile; the first change creates it."""
    user = _require_profile_person(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.update_my_profile(
            cur, _account(cur, user), body.model_dump(exclude_unset=True)
        )


@router.get("/api/profiles/me/stars", tags=["Profiles"])
def api_profiles_my_stars(request: Request):
    """The public profiles I starred, newest first."""
    user = _require_user_grant(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.my_stars(cur, _account(cur, user))


@router.put("/api/profiles/me/reviews/{review_id}/reply", tags=["Profiles"])
def api_profiles_reply_to_review(review_id: int, body: ReplyBody, request: Request):
    """My one reply to a review of my hosts. Sending it again edits it; blank removes it."""
    user = _require_profile_person(request)
    with _refusals(), profiles.cursor() as cur:
        me = _account(cur, user)
        review = profiles.reply_to_review(cur, me, review_id, body.reply)
    profiles.invalidate(str(me["user_id"]))
    return review


@router.put("/api/profiles/me/partner/facts", tags=["Profiles"])
def api_profiles_partner_facts(body: PartnerFactsBody, request: Request):
    """Replace what my partner profile declares about its facility."""
    user = _require_profile_person(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.set_partner_facts(
            cur, _account(cur, user), [f.model_dump() for f in body.facts]
        )


@router.get("/api/admin/profiles", tags=["Admin"])
def api_admin_profiles(request: Request, q: str = ""):
    """Every partner, or the one account ``q`` names (id, email or handle). Admin only.

    The admin page reads it to show which action is open: making a member a
    partner, or placing a partner a job has verified in core capacity.
    """
    _require_admin(request)
    _require_profile_person(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.admin_accounts(cur, q[:320])


@router.get("/api/admin/profiles/sample", tags=["Admin"])
def api_admin_profiles_sample(request: Request):
    """The sample profiles admins open at /sample-profile. Admin only; nothing is stored.

    Kestrel (a member's home pod) and Fennick Compute (a partner), at the top of
    everything, with the ladder, badges, edit options, pod perks, rates and README
    badge read from the same sources as every real profile (``core/sample_profiles.py``).
    """
    _require_admin(request)
    _require_profile_person(request)
    from sample_profiles import sample_profiles

    return sample_profiles()


@router.put("/api/admin/profiles/{user_id}/kind", tags=["Admin"])
def api_admin_profile_kind(user_id: str, body: KindBody, request: Request):
    """Make an account a partner (or a member again). Audited.

    A platform admin, present at a first-party session, as for core capacity:
    the master token, an admin's API key and an agent's connector are refused.
    """
    admin = _require_admin(request)
    _require_profile_person(request)
    with _refusals(), profiles.cursor() as cur:
        before, after = profiles.set_kind(cur, user_id, body.kind)
    append_user_audit_event(
        "admin.profile_kind",
        "user",
        user_id,
        admin,
        data={"before": before, "after": after},
    )
    return {"ok": True, "user_id": user_id, "kind": after}


def _set_core(user_id: str, on: bool, request: Request) -> dict:
    """A platform admin, present at a first-party session, places a partner in core capacity or not."""
    admin = _require_admin(request)
    _require_profile_person(request)
    with _refusals(), profiles.cursor() as cur:
        before, after = profiles.set_core(cur, user_id, on)
    append_user_audit_event(
        "admin.profile_core",
        "user",
        user_id,
        admin,
        data={"before": before, "after": after},
    )
    return {"ok": True, "user_id": user_id, "core_since": after}


@router.put("/api/admin/profiles/{user_id}/core", tags=["Admin"])
def api_admin_profile_core(user_id: str, request: Request):
    """Place a partner on core; placing it again keeps the first date. Admin only, audited."""
    return _set_core(user_id, True, request)


@router.delete("/api/admin/profiles/{user_id}/core", tags=["Admin"])
def api_admin_profile_core_off(user_id: str, request: Request):
    """Take a partner off core. Admin only, audited."""
    return _set_core(user_id, False, request)


# ── One person's profile ──────────────────────────────────────────────


@router.get("/api/profiles/{handle}", tags=["Profiles"])
def api_profiles_get(handle: str, request: Request):
    """A public profile. A held old handle answers under the current one."""
    viewer = _visitor(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.public_profile(cur, handle, profiles.viewer_row(cur, viewer))


@router.get("/api/profiles/{handle}/record", tags=["Profiles"])
def api_profiles_record(handle: str, request: Request):
    """A host's day-by-day record: uptime by day and month, and the lengths of jobs run."""
    viewer = _visitor(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.profile_record(cur, handle, profiles.viewer_row(cur, viewer))


@router.get("/api/profiles/{handle}/regulars", tags=["Profiles"])
def api_profiles_regulars(handle: str, request: Request):
    """Renters who came back; only those with public profiles are named."""
    viewer = _visitor(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.regulars(cur, handle, profiles.viewer_row(cur, viewer))


@router.get("/api/profiles/{handle}/reviews", tags=["Profiles"])
def api_profiles_reviews(
    handle: str, request: Request, model: str | None = None, cursor: str | None = None
):
    """Reviews of a host, newest first, with praise counted per tag; never an average."""
    viewer = _visitor(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.reviews_page(
            cur, handle, profiles.viewer_row(cur, viewer), model=model, cursor_id=cursor
        )


@router.post("/api/profiles/{handle}/reviews", tags=["Profiles"])
def api_profiles_post_review(handle: str, body: ReviewBody, request: Request):
    """Review one of my ended jobs on this person's hosts."""
    user = _require_profile_person(request)
    allowed = _take_shared_rate_slot(
        _REVIEW_RATE_NAMESPACE,
        str(user.get("user_id") or ""),
        time.time(),
        limit=profiles.REVIEW_RATE_LIMIT,
        window_sec=profiles.REVIEW_RATE_WINDOW_SEC,
        buckets=_REVIEW_RATE_BUCKETS,
        lock=_REVIEW_RATE_LOCK,
    )
    if not allowed:
        raise HTTPException(
            429,
            {"error": {"code": "rate_limited", "message": "Too many reviews. Try again later."}},
            headers={"Retry-After": "3600"},
        )
    with _refusals(), profiles.cursor() as cur:
        review, host = profiles.create_review(cur, handle, _account(cur, user), body.model_dump())
    profiles.invalidate(str(host["user_id"]))
    _notify_review(host, review)
    return review


def _notify_review(host: dict, review: dict) -> None:
    """Tell the host about a new review. Best effort: the review is already saved."""
    try:
        from db import NotificationStore

        who = review["author"]["handle"]
        NotificationStore.create(
            str(host["email"]),
            "review",
            "New review",
            f"{'@' + who if who else 'A renter'} reviewed a job on your {review['gpu_model']}.",
            {"review_id": review["id"]},
            action_url=f"/@{host['username']}#reviews",
            entity_type="host_review",
            entity_id=str(review["id"]),
        )
    except Exception as exc:
        log.warning("review notice failed review=%s: %s", review.get("id"), type(exc).__name__)


@router.put("/api/profiles/{handle}/star", tags=["Profiles"])
def api_profiles_star(handle: str, request: Request):
    """Star a public profile. Starring it again changes nothing; your own cannot be starred."""
    user = _require_profile_person(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.set_star(cur, handle, _account(cur, user), True)


@router.delete("/api/profiles/{handle}/star", tags=["Profiles"])
def api_profiles_unstar(handle: str, request: Request):
    """Take back a star."""
    user = _require_profile_person(request)
    with _refusals(), profiles.cursor() as cur:
        return profiles.set_star(cur, handle, _account(cur, user), False)


@router.get("/api/profiles/{handle}/badge.svg", tags=["Profiles"])
def api_profiles_badge(handle: str):
    """An embeddable badge, read live from the profile's facts."""
    with profiles.cursor() as cur:
        parts = profiles.badge_parts(cur, handle)
    if parts is None:
        return Response(
            profiles.badge_svg("Xcelsior", "not found"),
            status_code=404,
            media_type="image/svg+xml",
            headers=_SVG_HEADERS,
        )
    return Response(profiles.badge_svg(*parts), media_type="image/svg+xml", headers=_SVG_HEADERS)


@router.get("/api/profiles/{handle}/avatar", tags=["Profiles"])
def api_profiles_avatar(handle: str, request: Request):
    """The photo on a public profile (or on my own, before I publish it)."""
    viewer = _visitor(request)
    with profiles.cursor() as cur:
        found = profiles.avatar_of(cur, handle, profiles.viewer_row(cur, viewer))
    if found is None:
        raise HTTPException(404, {"error": {"code": "not_found", "message": "No avatar"}})
    image, public = found
    return Response(
        image["data"],
        media_type=image["content_type"],
        headers={
            "Cache-Control": "public, max-age=3600" if public else "private, max-age=300",
            "X-Content-Type-Options": "nosniff",
        },
    )
