"""Enrol a voice directly from a finished transcription.

The speaker cards in the job page are the natural place to decide "this is
Okada": the user has already listened to the clips and typed the name. This
module turns that decision into a registry write, reusing the vector computed
by the job whenever possible.

For jobs that predate artifacts, the vector is recomputed from the source
audio: a handful of that speaker's longest utterances are decoded and embedded
with the shared wespeaker model, the same way `labels apply` does.
"""
from __future__ import annotations

import numpy as np

from .. import audio as audio_mod
from ..artifacts import load_artifacts
from ..config import PipelineConfig
from ..embedding import SpeakerEmbedder
from ..labels import load_result
from ..registry import SpeakerRegistry
from .jobs import Job, JobManager
from .registry_view import public_speaker

MAX_CLIPS = 5


def _normalise(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if not norm:
        raise ValueError("zero embedding")
    return v / norm


def _from_artifacts(mgr: JobManager, job: Job, speaker: str) -> np.ndarray | None:
    path = mgr.data_dir / "artifacts" / job.id
    try:
        artifacts = load_artifacts(path)
    except (OSError, ValueError, KeyError):
        return None
    vec = artifacts["vectors"].get(speaker)
    if not vec:
        return None
    return _normalise(vec)


def _from_source(mgr: JobManager, job: Job, speaker: str,
                 cfg: PipelineConfig) -> np.ndarray | None:
    if not job.result_path:
        return None
    data = load_result(job.result_path)
    utts = [u for u in data.get("utterances", []) if u.get("speaker") == speaker]
    utts.sort(key=lambda u: float(u.get("end", 0)) - float(u.get("start", 0)), reverse=True)
    if not utts:
        return None
    try:
        embedder = SpeakerEmbedder(cfg.diarization.device, cfg.resolve_hf_token())
    except RuntimeError:
        return None                       # no HF token; caller reports 422

    vectors = []
    for utt in utts[:MAX_CLIPS]:
        start = max(0.0, float(utt.get("start", 0)) - 0.1)
        end = float(utt.get("end", 0)) + 0.1
        try:
            arr = audio_mod.decode(job.source, cfg.audio, start, end)
        except audio_mod.AudioError:
            continue
        vec = embedder.embed_audio(arr, cfg.audio.sample_rate)
        if vec is not None:
            vectors.append(vec)
    if not vectors:
        return None
    return _normalise(np.mean(vectors, axis=0))


def enrol_from_job(mgr: JobManager, job: Job, *, speaker: str, name: str,
                   consent: str = "persistent") -> dict:
    """Create a registry entry from one cluster of a finished job.

    Raises `KeyError` for an unknown speaker, `ValueError` for a duplicate
    active name or a bad consent value, and `RuntimeError` when no vector can
    be produced. The route maps these to 404 / 409 / 422.
    """
    if job.status != "done":
        raise ValueError("only a finished job can be enrolled from")
    if consent not in ("persistent",):
        raise ValueError("consent must be 'persistent'")
    if not isinstance(speaker, str) or not speaker:
        raise KeyError("speaker")

    reg_path = getattr(mgr, "registry_path_hint", None)
    if not reg_path:
        reg_path = PipelineConfig().identification.registry_path
    reg = SpeakerRegistry(reg_path)
    try:
        utts = (load_result(job.result_path).get("utterances", [])
                if job.result_path else [])
        if speaker not in {u.get("speaker") for u in utts}:
            raise KeyError(speaker)
        for row in reg.list_speakers():
            if row["display_name"] == name:
                raise ValueError(f"'{name}' is already enrolled as {row['id']}")

        vec = _from_artifacts(mgr, job, speaker)
        source = "artifact_vector"
        if vec is None:
            vec = _from_source(mgr, job, speaker, mgr._build_config(job))  # noqa: SLF001
            source = "result_clips"
        if vec is None:
            raise RuntimeError(
                "no embedding available for this speaker (embedding model or "
                "HF token unavailable, or all utterances are too short)")

        sid = reg.add_speaker(
            name, vec, consent_scope=consent, source_file=job.source,
            condition={"job_id": job.id, "speaker": speaker, "vector_source": source})
        row = reg.get_speaker(sid)
        return public_speaker(row, reg.list_centroids(sid, "active"))
    finally:
        reg.close()
