"""Routes: the daily price book, for admins.

The book is published but nothing reads it for a launch or a bill yet, so it is
shown to admins only: a public price history comes with the release that
launches and bills from the book, so a customer never sees a rate they would
not be charged. The rules live in ``billing/price_book.py``.
"""

from dataclasses import asdict
from datetime import date, datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

import price_book
from routes._deps import _require_admin

router = APIRouter()


def _who(user: dict) -> str:
    return str(user.get("email") or user.get("user_id") or "admin")


def _refused(exc: price_book.PriceBookError) -> HTTPException:
    return HTTPException(422, str(exc))


@router.get("/api/admin/price-book", tags=["Admin"])
def api_admin_price_book(request: Request):
    """The live book and every GPU type it can price."""
    _require_admin(request)
    book = price_book.live_book()
    return {
        "ok": True,
        "live": None if book is None else {**book, "rows": [asdict(r) for r in book["rows"]]},
        "gpu_types": price_book.gpu_types(),
    }


@router.get("/api/admin/billing/snapshot", tags=["Admin"])
def api_admin_billing_snapshot(request: Request, response: Response):
    """Billing as it is in force: Contract B, version 1 (``billing/snapshot_contract.py``).

    The config in force, every billing setting with its unit, every row of the
    live book and what is on sale, read in a read-only transaction. The shape
    is ``contracts/billing-snapshot/v1.schema.json``.
    """
    from snapshot_contract import build_in_force

    _require_admin(request)
    snapshot = build_in_force()
    # A billing export: no browser or proxy keeps a copy.
    response.headers["Cache-Control"] = "private, no-store"
    return snapshot


@router.get("/api/admin/price-book/gpu-types/{gpu_type_id}/history", tags=["Admin"])
def api_admin_price_history(request: Request, gpu_type_id: int, limit: int = 90):
    _require_admin(request)
    return {"ok": True, "history": price_book.price_history(gpu_type_id, limit=min(limit, 3650))}


class GpuTypeIn(BaseModel):
    gpu_model: str = Field(min_length=1)
    vram_gb: int = Field(gt=0)
    form_factor: Literal["PCIe", "SXM", "OAM"]
    high_frequency: bool = False


@router.post("/api/admin/price-book/gpu-types", tags=["Admin"])
def api_admin_add_gpu_type(request: Request, body: GpuTypeIn):
    user = _require_admin(request)
    gpu_type_id = price_book.add_gpu_type(
        body.gpu_model,
        body.vram_gb,
        body.form_factor,
        high_frequency=body.high_frequency,
        by=_who(user),
    )
    return {"ok": True, "gpu_type_id": gpu_type_id}


class FloorIn(BaseModel):
    price_floor_micros: int = Field(gt=0)


@router.post("/api/admin/price-book/gpu-types/{gpu_type_id}/floor", tags=["Admin"])
def api_admin_set_floor(request: Request, gpu_type_id: int, body: FloorIn):
    user = _require_admin(request)
    try:
        price_book.set_price_floor(gpu_type_id, body.price_floor_micros, by=_who(user))
    except price_book.PriceBookError as exc:
        raise _refused(exc) from exc
    return {"ok": True}


class ReferenceIn(BaseModel):
    provider: str = Field(min_length=1)
    price_micros: int = Field(gt=0)
    observed_on: date
    source_url: str = Field(min_length=1)


@router.post("/api/admin/price-book/gpu-types/{gpu_type_id}/market-references", tags=["Admin"])
def api_admin_add_market_reference(request: Request, gpu_type_id: int, body: ReferenceIn):
    user = _require_admin(request)
    try:
        reference_id = price_book.record_market_reference(
            gpu_type_id,
            provider=body.provider,
            price_micros=body.price_micros,
            observed_on=body.observed_on,
            source_url=body.source_url,
            by=_who(user),
        )
    except price_book.PriceBookError as exc:
        raise _refused(exc) from exc
    return {"ok": True, "reference_id": reference_id}


class OverrideIn(BaseModel):
    gpu_type_id: int
    tier: str  # one of price_book.TIERS, checked there
    kind: Literal["pin", "topup"]
    amount_micros: int = Field(gt=0)
    starts_at: datetime
    expires_at: datetime
    reason: str = Field(min_length=1)


@router.post("/api/admin/price-book/overrides", tags=["Admin"])
def api_admin_add_override(request: Request, body: OverrideIn):
    user = _require_admin(request)
    if body.starts_at.tzinfo is None or body.expires_at.tzinfo is None:
        raise HTTPException(422, "starts_at and expires_at name their time zone")
    try:
        override_id = price_book.add_override(
            body.gpu_type_id,
            body.tier,
            body.kind,
            body.amount_micros,
            starts_at=body.starts_at,
            expires_at=body.expires_at,
            reason=body.reason,
            by=_who(user),
        )
    except price_book.PriceBookError as exc:
        raise _refused(exc) from exc
    return {"ok": True, "override_id": override_id}


@router.post("/api/admin/price-book/overrides/{override_id}/remove", tags=["Admin"])
def api_admin_remove_override(request: Request, override_id: int):
    user = _require_admin(request)
    try:
        price_book.remove_override(override_id, by=_who(user))
    except price_book.PriceBookError as exc:
        raise _refused(exc) from exc
    return {"ok": True}


class RepublishIn(BaseModel):
    book_version: int
    reason: str = Field(min_length=1)


@router.post("/api/admin/price-book/republish", tags=["Admin"])
def api_admin_republish(request: Request, body: RepublishIn):
    """Roll back: publish a copy of an older book and make it live."""
    user = _require_admin(request)
    try:
        result = price_book.republish(
            body.book_version, published_by=_who(user), reason=body.reason
        )
    except price_book.PriceBookError as exc:
        raise _refused(exc) from exc
    return {"ok": True, **result}


@router.get("/api/admin/price-book/config", tags=["Admin"])
def api_admin_pricing_config(request: Request, response: Response):
    """Every pricing setting: its value in force, one waiting, and the rules that guard it.

    The config in force, a newer one waiting for the next publish, and each
    setting as the admin page shows it with the rules that refuse a config
    (``catalog``).
    """
    from db import pg_transaction

    _require_admin(request)
    with pg_transaction() as conn:
        view = price_book.config_view(conn)
    response.headers["Cache-Control"] = "private, no-store"
    return {"ok": True, **view, "catalog": price_book.settings_catalog()}


@router.get("/api/admin/price-book/configs", tags=["Admin"])
def api_admin_pricing_config_history(
    request: Request,
    response: Response,
    limit: int = Query(20, ge=1, le=price_book.HISTORY_MOST),
):
    """Who saved each recent pricing config, when, why, and what it changed.

    Newest first; each config's changes are against the config before it.
    """
    from db import pg_transaction

    _require_admin(request)
    try:
        with pg_transaction() as conn:
            history = price_book.config_history(conn, limit=limit)
    except price_book.PriceBookError as exc:
        raise _refused(exc) from exc
    response.headers["Cache-Control"] = "private, no-store"
    return {"ok": True, "configs": history}


class PricingConfigIn(BaseModel):
    #: Only the settings that change, by name (``price_book.CONFIG_FIELDS``);
    #: the rest are filled from the newest config.
    changes: dict[str, Any] = Field(default_factory=dict)
    #: The config version the preview was made against; required to save.
    based_on: int | None = None
    reason: str = ""
    #: False (the default) previews the change and saves nothing.
    confirm: bool = False


@router.post("/api/admin/price-book/configs", tags=["Admin"])
def api_admin_new_pricing_config(request: Request, body: PricingConfigIn):
    """Preview a new pricing config, or save it with ``confirm``.

    The preview lists every setting that changes against the config in force,
    every price row the next publish would compute differently from today's
    inputs, and the take for each ladder level before and after. Saving needs
    ``confirm``, a ``reason`` and ``based_on``, the version previewed; a config
    added since is a 409, so the change is previewed again. A saved config
    takes effect at the next publish.
    """
    from db import pg_transaction

    user = _require_admin(request)
    if not body.confirm:
        try:
            with pg_transaction() as conn:
                preview = price_book.preview_config(conn, body.changes)
        except price_book.PriceBookError as exc:
            raise _refused(exc) from exc
        return {"ok": True, "saved": False, "preview": preview}
    if body.based_on is None:
        raise HTTPException(
            422, "based_on names the config version the change was previewed against"
        )
    try:
        saved = price_book.create_config(
            body.changes, based_on=body.based_on, reason=body.reason, created_by=_who(user)
        )
    except price_book.ConfigConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except price_book.PriceBookError as exc:
        raise _refused(exc) from exc
    version = saved.pop("config_version")
    return {"ok": True, "saved": True, "config_version": version, "preview": saved}
