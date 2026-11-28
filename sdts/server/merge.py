"""Identity-level speaker merging, with an on-disk snapshot for undo.

Diarization sometimes splits one person into several ``SPEAKER_0i`` clusters.
Renaming them all to the same string makes the transcript readable but leaves
the underlying identities (and their voice vectors) separate. This module
actually merges them: result JSON, speaker statistics, text exports, diarization
turns and the saved per-speaker vectors all move to one canonical id.

Every merge copies the affected files into ``<data_dir>/snapshots`` first, so a
bad decision can be reversed without re-running the pipeline.
"""
from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..config import OutputConfig
from ..labels import load_result, result_from_dict
from ..render import write_all
from .deps import write_job_result
from .jobs import Job, JobManager

SNAPSHOT_RE = re.compile(r"^[0-9a-f]{8,16}$")
ARTIFACT_FILES = ("turns.json", "speaker_vectors.json", "manifest.json")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _snapshot_dir(mgr: JobManager, job_id: str, snapshot_id: str) -> Path:
    if not SNAPSHOT_RE.fullmatch(snapshot_id):
        raise ValueError("invalid snapshot id")
    return mgr.data_dir / "snapshots" / job_id / snapshot_id


def _snapshot(mgr: JobManager, job: Job, files: list[Path]) -> str:
    snapshot_id = secrets.token_hex(6)
    root = _snapshot_dir(mgr, job.id, snapshot_id)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for path in files:
        rel = path.relative_to(mgr.data_dir)
        records.append({"rel": str(rel), "existed": path.is_file()})
        if path.is_file():
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())
    (root / "snapshot.json").write_text(
        json.dumps({"id": snapshot_id, "job_id": job.id, "created_at": _now(),
                    "files": records}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return snapshot_id


def _affected_files(mgr: JobManager, job: Job) -> list[Path]:
    paths: list[Path] = []
    if job.result_path:
        paths.append(Path(job.result_path))
    if job.out_dir and job.stem:
        for suffix in ("txt", "srt", "md"):
            paths.append(Path(job.out_dir) / f"{job.stem}.{suffix}")
    artifacts = mgr.data_dir / "artifacts" / job.id
    for name in ARTIFACT_FILES:
        paths.append(artifacts / name)
    return [p for p in paths if p.is_relative_to(mgr.data_dir)]


def _merge_vectors(vectors: dict[str, list[float]], speakers: list[str],
                   durations: dict[str, float]) -> tuple[list[float] | None, list[str]]:
    """Weighted mean of the vectors being merged; returns (vector, sources_used)."""
    used = []
    vecs = []
    weights = []
    for speaker in speakers:
        raw = vectors.get(speaker)
        if not raw:
            continue
        vecs.append(np.asarray(raw, dtype=np.float32))
        weights.append(max(durations.get(speaker, 0.0), 0.01))
        used.append(speaker)
    if not vecs:
        return None, []
    mean = np.average(np.stack(vecs), axis=0, weights=np.asarray(weights))
    norm = float(np.linalg.norm(mean))
    if norm:
        mean = mean / norm
    return [float(x) for x in mean], used


def merge_speakers(mgr: JobManager, job: Job, *, target: str,
                   sources: list[str]) -> dict[str, Any]:
    """Merge `sources` into `target`; returns an undo snapshot id."""
    if job.status != "done" or not job.result_path:
        raise ValueError("only a finished job can be merged")
    if not isinstance(sources, list) or not sources:
        raise ValueError("`sources` must be a non-empty list")
    sources = [str(s) for s in sources]
    if target in sources or len(set(sources)) != len(sources):
        raise ValueError("target and sources must be distinct speakers")

    data = load_result(job.result_path)
    present = {u["speaker"] for u in data.get("utterances", [])}
    if target not in present or not set(sources) <= present:
        raise KeyError("unknown speaker in this job")

    snapshot_id = _snapshot(mgr, job, _affected_files(mgr, job))
    source_set = set(sources)

    durations: dict[str, float] = {}
    for utt in data["utterances"]:
        sp = utt["speaker"]
        durations[sp] = durations.get(sp, 0.0) + max(
            0.0, float(utt.get("end", 0)) - float(utt.get("start", 0)))

    # Keep the target's name, or the first source name when the target is raw.
    display = next((u.get("speaker_display") for u in data["utterances"]
                    if u["speaker"] == target and u.get("speaker_display")), None)
    if not display:
        display = next((u.get("speaker_display") for sp in [target, *sources]
                        for u in data["utterances"]
                        if u["speaker"] == sp and u.get("speaker_display")), None)

    for utt in data["utterances"]:
        if utt["speaker"] in source_set:
            utt["speaker"] = target
        if utt["speaker"] == target:
            utt["speaker_display"] = display or None

    speakers = sorted({u["speaker"] for u in data["utterances"]})
    data["speakers"] = speakers
    result = result_from_dict(data)
    data["speaker_stats"] = result.speaker_stats()
    meta = data.setdefault("meta", {})
    merges = list(meta.get("speaker_merges") or [])
    record = {"snapshot_id": snapshot_id, "target": target,
              "sources": sources, "at": _now()}
    merges.append(record)
    meta["speaker_merges"] = merges
    write_job_result(job, data)

    if job.out_dir and job.stem:
        cfg = OutputConfig(out_dir=job.out_dir, formats=("txt", "srt", "md"))
        write_all(result, cfg, job.stem)

    artifacts = mgr.data_dir / "artifacts" / job.id
    turns_path = artifacts / "turns.json"
    if turns_path.is_file():
        turns = json.loads(turns_path.read_text(encoding="utf-8"))
        for turn in turns:
            if turn.get("speaker") in source_set:
                turn["speaker"] = target
        turns_path.write_text(json.dumps(turns, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    vectors_path = artifacts / "speaker_vectors.json"
    vectors: dict[str, list[float]] = {}
    if vectors_path.is_file():
        vectors = json.loads(vectors_path.read_text(encoding="utf-8"))
        merged_vec, used = _merge_vectors(vectors, [target, *sources], durations)
        for sp in used:
            if sp != target:
                vectors.pop(sp, None)
        if merged_vec is not None:
            vectors[target] = merged_vec
        vectors_path.write_text(json.dumps(vectors, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    manifest_path = artifacts / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["speakers"] = speakers
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                 encoding="utf-8")

    return {"snapshot_id": snapshot_id, "target": target, "sources": sources,
            "speakers": speakers, "merged_seconds": round(
                sum(durations.get(s, 0.0) for s in sources), 2)}


def undo_merge(mgr: JobManager, job: Job, snapshot_id: str) -> dict[str, Any]:
    root = _snapshot_dir(mgr, job.id, snapshot_id)
    meta_path = root / "snapshot.json"
    if not meta_path.is_file():
        raise KeyError(snapshot_id)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    restored = []
    for record in meta.get("files", []):
        dest = mgr.data_dir / record["rel"]
        src = root / record["rel"]
        if record.get("existed") and src.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
            restored.append(record["rel"])
        elif not record.get("existed") and dest.is_file():
            dest.unlink()
    return {"snapshot_id": snapshot_id, "restored": restored}
