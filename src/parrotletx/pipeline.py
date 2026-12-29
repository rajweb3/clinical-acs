"""Restartable full recording and frozen transcript workflows."""

import hashlib
import uuid
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .alignment.wav2vec2 import unresolved
from .attribution import assign_word_speakers
from .audio import load_audio
from .config import Settings
from .models import LOCK
from .schema import RATE, Chunk, Span, Timeline, Turn, Word
from .session import make_session
from .storage import Checkpoints, digest, locked, read, write
from .transcribe import parse_chunks
from .version import __version__
from .workers import isolated


def software():
    versions = {}
    for pkg in ["torch", "transformers", "torchaudio", "pyannote.audio", "silero-vad", "numpy"]:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    return versions


def _deserialize_turns(rows):
    if rows is None:
        return None
    return [Turn(Span(**x["span"]), x["speaker"]) for x in rows]


def run_pipeline(
    input_path,
    output,
    settings=None,
    *,
    chunks_path=None,
    transcription=None,
    resume=False,
    registry=None,
    registry_revision=None,
):
    """Run one consultation. Custom factories must be importable, pickleable and versioned."""
    if chunks_path is not None and transcription is not None:
        raise ValueError("Provide either chunks_path or transcription")
    if transcription is not None and (
        not isinstance(transcription, dict) or transcription.get("schema") != "parrotletx/asr/1"
    ):
        raise ValueError("transcription must be a result from model.transcribe()")
    replay = chunks_path is not None or transcription is not None
    cfg = settings or Settings()
    if registry and not registry_revision:
        raise ValueError("A custom registry needs a version for checkpoint invalidation")
    registry = registry or {}
    if any(not k.startswith("custom_") for k in registry):
        raise ValueError("Name custom providers with a custom_ prefix")
    if any(
        k.startswith("custom_") and k not in registry
        for k in (cfg.vad, cfg.asr, cfg.alignment, cfg.diarization)
    ):
        raise ValueError("No registered factory for the requested provider")
    folder = Path(output)
    started = perf_counter()
    with locked(folder):
        manifest = folder / "run.json"
        if not resume and any(p.name != ".lock" for p in folder.iterdir()):
            raise FileExistsError("Choose an empty run directory or use --resume")
        if resume and not manifest.is_file():
            raise ValueError("No existing run to resume")
        original_file = Path(input_path)
        before = original_file.stat()
        audio = load_audio(original_file)
        file_digest = hashlib.sha256()
        with original_file.open("rb") as stream:
            for buf in iter(lambda: stream.read(1024 * 1024), b""):
                file_digest.update(buf)
        after = original_file.stat()
        if (
            before.st_mtime_ns != after.st_mtime_ns
            or before.st_size != after.st_size
            or before.st_ino != after.st_ino
        ):
            raise ValueError("Recording changed during decode")
        fingerprint = hashlib.sha256(audio.view(np.uint8)).hexdigest()
        run = (
            read(manifest)
            if resume
            else {"session_id": str(uuid.uuid4()), "audio_sha256": fingerprint}
        )
        if run["audio_sha256"] != fingerprint:
            raise ValueError("Run belongs to different audio")
        if not resume:
            write(manifest, run)
        # Readers must check state.json and the session digest before consuming a run.
        marker = folder / "state.json"
        write(marker, dict(status="running", session_id=run["session_id"]))
        cache = Checkpoints(folder, resume)
        public = {k: v for k, v in asdict(cfg).items() if k not in {"asr_dir", "models"}}
        # Public settings must survive a JSON round-trip without changing types.
        public["languages"] = list(cfg.languages)
        runtime = software()
        used = {}
        flags = []
        regions = None
        with TemporaryDirectory(dir=folder, prefix=".worker-") as tmp:

            def stage(name, inputs, keys, assets=()):
                if getattr(cfg, name) in registry:
                    assets = ()
                for key in assets:
                    used[key] = {k: LOCK[key][k] for k in ("id", "revision")}
                spec = dict(
                    audio=fingerprint,
                    version=__version__,
                    runtime=runtime,
                    revision=registry_revision,
                    device=cfg.device,
                    inputs=digest(inputs),
                    config={k: public[k] for k in keys},
                    models=[LOCK[k] for k in assets],
                )

                def execute():
                    path = Path(tmp) / "audio.npy"
                    if not path.exists():
                        np.save(path, audio, allow_pickle=False)
                    return isolated(name, cfg, tmp, inputs, assets, registry)

                return cache.stage(name, spec, execute)

            if replay:
                original = read(chunks_path) if chunks_path is not None else transcription
                chunks = parse_chunks(original, len(audio), audio_sha256=fingerprint)
                if isinstance(original, dict):
                    original_sha = (original.get("audio") or {}).get("sha256")
                    flags.extend(original.get("review_flags", []))
                    if original.get("transcript") is not None and original[
                        "transcript"
                    ] != " ".join(c.text for c in chunks):
                        raise ValueError("Transcript and source chunks differ")
                else:
                    original_sha = None
                if not original_sha:
                    flags.append({"issue": "replay_audio_identity_unverified"})
                source = "replay"
                if not chunks and not (
                    isinstance(original, dict) and original.get("schema") == "parrotletx/asr/1"
                ):
                    raise ValueError("Replay requires at least one source chunk")
            else:
                source = cfg.asr
                plan = stage(
                    "vad",
                    [],
                    ["vad", "target_seconds", "limit_seconds", "merge_gap_ms", "padding_ms"],
                )
                if plan["regions"] is not None:
                    regions = [Span(**s) for s in plan["regions"]]
                flags.extend({"issue": "forced_cut", "sample": s} for s in plan["forced_cuts"])
                chunks = []
                if plan["windows"]:
                    result = stage(
                        "asr",
                        plan["windows"],
                        ["asr", "batch_size", "max_tokens", "precision"],
                        ["parrotlet"],
                    )
                    chunks = [Chunk(c["id"], Span(**c["span"]), c["text"]) for c in result]
            if chunks and cfg.alignment != "none":
                rows = stage(
                    "alignment",
                    [asdict(c) for c in chunks],
                    ["alignment", "languages", "min_token_score"],
                    cfg.languages,
                )
                words = [
                    Word(**{**w, "span": Span(**w["span"]) if w["span"] else None}) for w in rows
                ]
            else:
                words = [w for c in chunks for w in unresolved(c, "disabled")]
            if chunks and cfg.diarization != "none":
                result = stage("diarization", [], ["diarization", "num_speakers"], ["pyannote"])
                timeline = Timeline(
                    _deserialize_turns(result["regular"]), _deserialize_turns(result["exclusive"])
                )
            else:
                timeline = Timeline([])
        assigned = assign_word_speakers(
            words, timeline, min_coverage=cfg.min_coverage, min_margin=cfg.min_margin
        )
        if cfg.diarization == "none":
            flags.append({"issue": "diarization_disabled"})
        if cfg.alignment == "none":
            flags.append({"issue": "alignment_disabled"})
        provenance = {
            "package": __version__,
            "runtime": runtime,
            "settings": public,
            "models": used,
            "registry_revision": registry_revision,
            "join_rule": "single_space",
        }
        if replay:
            provenance["replay_sha256"] = digest(original)
            if isinstance(original, dict):
                provenance["original_revision"] = original.get("revision")
        session = make_session(
            session_id=run["session_id"],
            source=source,
            length=len(audio),
            fingerprint=fingerprint,
            chunks=chunks,
            regions=regions,
            timeline=timeline,
            assigned=assigned,
            flags=flags,
            provenance=provenance,
            gap=cfg.turn_gap_ms * 16,
        )
        session["audio"]["file_sha256"] = file_digest.hexdigest()
        duration = len(audio) / RATE
        elapsed = perf_counter() - started
        cached = any(item["cached"] for item in cache.report.values())
        report = dict(
            uses_checkpoints=cached,
            session_id=run["session_id"],
            audio_duration_seconds=duration,
            wall_seconds=round(elapsed, 4),
            real_time_factor=round(elapsed / duration, 5),
            speed_multiplier=None if cached else round(duration / elapsed, 3),
            stages=cache.report,
            summary=session["summary"],
            chunks=len(chunks),
            source=source,
        )
        write(folder / "benchmark.json", report)
        write(folder / "transcript.txt", session["transcript"])
        write(folder / "session.json", session)
        write(
            marker,
            dict(status="complete", session_id=run["session_id"], session_digest=digest(session)),
        )
        return session
