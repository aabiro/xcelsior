"""Routes: the daily price book, for admins.

The book is published but nothing reads it for a launch or a bill yet, so it is
shown to admins only: a public price history comes with the release that
launches and bills from the book, so a customer never sees a rate they would
not be charged. The rules live in ``billing/price_book.py``.
"""

from dataclasses import asdict
from datetime import date, datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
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
