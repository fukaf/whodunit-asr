"""The public shape of a registry speaker.

Kept in one place so the registry page and the job-page enrolment button can
never disagree about what a browser is allowed to see. Embeddings stay in
SQLite; only names, counts and timestamps cross the boundary.
"""
from __future__ import annotations

from typing import Any


def public_speaker(row: dict[str, Any],
                   centroids: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "display_name": row["display_name"],
        "created_at": row.get("created_at"),
        "consent_scope": row.get("consent_scope"),
        "consented_at": row.get("consented_at"),
        "revoked_at": row.get("revoked_at"),
        "centroids": [
            {"id": c["id"], "status": c["status"], "created_at": c.get("created_at"),
             "source_file": c.get("source_file"), "score": c.get("score")}
            for c in centroids
        ],
    }
