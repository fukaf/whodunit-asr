"""`/api/jobs/{id}/enroll`: remember a voice identified in the transcript."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request

from ..deps import get_job, manager
from ..enrol import enrol_from_job

router = APIRouter()


@router.post("/{job_id}/enroll", status_code=201)
def enroll_from_result(request: Request, job_id: str,
                       body: dict[str, Any] = Body(...)):
    job = get_job(request, job_id)
    name = str(body.get("name") or "").strip()
    speaker = str(body.get("speaker") or "").strip()
    consent = body.get("consent") or "persistent"
    if not name:
        raise HTTPException(400, "`name` is required")
    try:
        speaker_info = enrol_from_job(
            manager(request), job, speaker=speaker, name=name, consent=consent)
    except KeyError:
        raise HTTPException(404, f"unknown speaker in this job: {speaker}") from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from None
    return {"speaker": speaker_info, "registry": manager(request).registry_path_hint}
