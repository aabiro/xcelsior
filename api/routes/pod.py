"""The pod rack on a public profile: ``/api/profiles/{handle}/pod`` and its neighbours.

Reads are public (``/api/profiles/`` is in ``PUBLIC_PATH_PREFIXES``) and
still read the optional session, so the owner gets the tray and a signed-in
renter sees their own job and their notice requests. A private profile is not
found for everyone but its owner. Every write is the person's own, at their
own first-party session (``_require_pod_person``): racking, pausing and
resuming change what a GPU earns and a notice is a standing request in
someone's name, and no agent tool previews them, so machines, API keys and
third-party connector tokens are refused, whatever scopes they carry.

The rules live in ``hosts/pod.py``; this module turns its refusals into HTTP
answers. Shapes match ``api/frontend/src/lib/profile-api.ts``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

import pod
from profiles import ProfileError
from routes._deps import (
    _get_current_user,
    _is_interactive_human,
    _job_access_owner_ids,
    _require_user_grant,
)

router = APIRouter()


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


def _require_pod_person(request: Request) -> dict:
    """A person at a first-party session: refuses machines, API keys and connectors.

    The same rule as every other profile write (``routes.profiles``).
    """
    user = _require_user_grant(request)
    if not _is_interactive_human(user):
        raise HTTPException(
            403,
            {
                "error": {
                    "code": "person_required",
                    "message": "Only the person signed in to Xcelsior can change their GPUs",
                }
            },
        )
    return user


def _viewer_ids(viewer: dict | None) -> set[str]:
    """Every owner id the viewer's jobs may carry, so ``mine`` marks their own."""
    return set(_job_access_owner_ids(viewer)) if viewer else set()


class RackBody(BaseModel):
    #: A ``gpu_device_id`` per bay, or null for an empty bay.
    bays: list[str | None] = Field(max_length=pod.BAYS_MAX)


# ── The owner's own rack (fixed paths first: a handle is never `me`) ──


@router.put("/api/profiles/me/rack", tags=["Profiles"])
def api_profile_set_rack(body: RackBody, request: Request):
    """Arrange my GPUs into bays; returns my pod as I see it."""
    user = _require_pod_person(request)
    with _refusals(), pod.cursor() as cur:
        return pod.set_rack(cur, user, list(body.bays), _viewer_ids(user))


@router.put("/api/profiles/me/gpus/{gpu_id}/pause", tags=["Profiles"])
def api_profile_pause_gpu(gpu_id: str, request: Request):
    """Stop offering one of my GPUs. A job running on it finishes first."""
    user = _require_pod_person(request)
    with _refusals(), pod.cursor() as cur:
        return pod.pause_gpu(cur, user, gpu_id, _viewer_ids(user))


@router.delete("/api/profiles/me/gpus/{gpu_id}/pause", tags=["Profiles"])
def api_profile_resume_gpu(gpu_id: str, request: Request):
    """Offer one of my GPUs again."""
    user = _require_pod_person(request)
    with _refusals(), pod.cursor() as cur:
        return pod.resume_gpu(cur, user, gpu_id, _viewer_ids(user))


# ── Anyone's rack ─────────────────────────────────────────────────────


@router.get("/api/profiles/{handle}/pod", tags=["Profiles"])
def api_profile_pod(handle: str, request: Request):
    """The rack, live from the worker. Visitors see the racked GPUs only."""
    viewer = _visitor(request)
    with _refusals(), pod.cursor() as cur:
        return pod.public_pod(cur, handle, viewer, _viewer_ids(viewer))


@router.get("/api/profiles/{handle}/gpus/{gpu_id}/bench", tags=["Profiles"])
def api_profile_gpu_bench(handle: str, gpu_id: str, request: Request):
    """One GPU's latest xcelsior-bench run against the median of its model."""
    viewer = _visitor(request)
    with _refusals(), pod.cursor() as cur:
        return pod.gpu_bench(cur, handle, viewer, gpu_id)


@router.get("/api/profiles/{handle}/activity", tags=["Profiles"])
def api_profile_activity(handle: str, request: Request, gpu: str | None = None):
    """What the GPUs did, newest first: at most forty items, optionally for one GPU."""
    viewer = _visitor(request)
    with _refusals(), pod.cursor() as cur:
        return pod.activity(cur, handle, viewer, _viewer_ids(viewer), gpu)


@router.put("/api/profiles/{handle}/gpus/{gpu_id}/notify", tags=["Profiles"])
def api_profile_notify_when_free(handle: str, gpu_id: str, request: Request):
    """Send me one notice when this GPU is next free to launch."""
    import gpu_free_emails

    user = _require_pod_person(request)
    # The site's language, so the notice email is written in it.
    locale = gpu_free_emails.locale_from_cookie(request.cookies.get("xcelsior-locale"))
    with _refusals(), pod.cursor() as cur:
        return pod.set_notify(cur, handle, user, gpu_id, _viewer_ids(user), locale=locale)


@router.delete("/api/profiles/{handle}/gpus/{gpu_id}/notify", tags=["Profiles"])
def api_profile_cancel_notify(handle: str, gpu_id: str, request: Request):
    """Forget my request to hear when this GPU is free."""
    user = _require_pod_person(request)
    with _refusals(), pod.cursor() as cur:
        return pod.clear_notify(cur, handle, user, gpu_id)
