"""`/api/jobs/{id}/merge`: merge diarization clusters into one identity."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request

from ..deps import get_job, manager
from ..merge import merge_speakers, undo_merge

router = APIRouter()


@router.post("/{job_id}/merge")
def merge(request: Request, job_id: str, body: dict[str, Any] = Body(...)):
    job = get_job(request, job_id)
    target = str(body.get("target") or "").strip()
    sources = body.get("sources")
    if not target:
        raise HTTPException(400, "`target` is required")
    if not isinstance(sources, list):
        raise HTTPException(400, "`sources` must be a list")
    try:
        return merge_speakers(manager(request), job, target=target, sources=sources)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@router.post("/{job_id}/merge/undo")
def undo(request: Request, job_id: str, body: dict[str, Any] = Body(...)):
    job = get_job(request, job_id)
    snapshot_id = str(body.get("snapshot_id") or "").strip()
    if not snapshot_id:
        raise HTTPException(400, "`snapshot_id` is required")
    try:
        return undo_merge(manager(request), job, snapshot_id)
    except KeyError as exc:
        raise HTTPException(404, f"unknown snapshot: {exc}") from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
