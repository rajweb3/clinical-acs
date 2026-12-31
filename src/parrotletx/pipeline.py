"""Restartable full recording and frozen transcript workflows."""

import hashlib
import shutil
import uuid
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .alignment.wav2vec2 import unresolved
from .attribution import assign_word_speakers
from .audio import load_audio
from .batching import quiet_flags, script_flags
from .config import Settings
from .diarization.nemotron import speaker_library
from .models import LOCK
from .provenance import ASR_SETTINGS, recognized, replayed
from .schema import RATE, Chunk, FailedWindow, Span, Timeline, Turn, Word
from .session import carried_flags, exports, make_session
from .storage import WINDOWS, Checkpoints, digest, discard_leftovers, locked, read, write
from .transcribe import parse_chunks, parse_failed
from .version import __version__
from .workers import isolated, resident, stoppable

# Part of every cache key, next to the package version. Raise it when a stage gives another
# result within one version.
STAGE_REVISION = 3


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
    recognizer=None,
    progress_callback=None,
):
    """Run one consultation. Custom factories must be importable, pickleable and versioned.

    With failure_policy strict, a window without usable text raises. Finished windows are
    kept for resume. With partial, the run ends as incomplete and lists failed intervals.

    recognizer is an open model from load_model. Speech detection and recognition then run in
    this process and the model stays loaded. The result and its files are the same.
    progress_callback receives a stage name and a fraction, at the start of each stage and
    after each recognized window.
    """
    if chunks_path is not None and transcription is not None:
        raise ValueError("Provide either chunks_path or transcription")
    if transcription is not None and (
        not isinstance(transcription, dict) or transcription.get("schema") != "parrotletx/asr/1"
    ):
        raise ValueError("transcription must be a result from model.transcribe()")
    replay = chunks_path is not None or transcription is not None
    if replay and recognizer is not None:
        raise ValueError("A replay does not recognize speech. Leave recognizer out")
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
    lent = nullcontext({}) if recognizer is None else recognizer.lend(cfg)
    with stoppable(), locked(folder), lent as loaded:
        manifest = folder / "run.json"
        if not resume and any(p.name != ".lock" for p in folder.iterdir()):
            raise FileExistsError("Choose an empty run directory or use --resume")
        if resume and not manifest.is_file():
            raise ValueError("No existing run to resume")
        discard_leftovers(folder)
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
        speaker_runtime = {}
        if cfg.diarization == "nemotron":
            # Fail before recognition starts, not after it.
            speaker_runtime = {"transformers": speaker_library()}
        used = {}
        flags = []
        # Earlier findings that this run works out again, by issue. The source has the details.
        replaced = {}
        failed = []
        regions = None
        with TemporaryDirectory(dir=folder, prefix=".worker-") as tmp:

            def stage(name, inputs, keys, assets=(), libraries=None, **options):
                if getattr(cfg, name) in registry:
                    assets = ()
                for key in assets:
                    used[key] = {k: LOCK[key][k] for k in ("id", "revision")}
                spec = dict(
                    audio=fingerprint,
                    version=__version__,
                    stages=STAGE_REVISION,
                    runtime={**runtime, **(libraries or {})},
                    revision=registry_revision,
                    device=cfg.device,
                    inputs=digest(inputs),
                    config={k: public[k] for k in keys},
                    models=[LOCK[k] for k in assets],
                )
                key = digest(spec)
                # Every setting that can change text is in the key. The failure policy only
                # decides what happens after a window fails, so it can change on resume.
                checkpoint = (str(folder / WINDOWS), key) if name == "asr" else None

                def execute():
                    if progress_callback is not None:
                        progress_callback(name, 0.0)
                    if loaded and name in ("vad", "asr"):
                        report = None
                        if progress_callback is not None:
                            report = partial(progress_callback, name)
                        return resident(name, cfg, audio, inputs, loaded, checkpoint, report)
                    path = Path(tmp) / "audio.npy"
                    if not path.exists():
                        np.save(path, audio, allow_pickle=False)
                    return isolated(name, cfg, tmp, inputs, assets, registry, checkpoint)

                return cache.stage(name, key, execute, **options)

            if replay:
                original = read(chunks_path) if chunks_path is not None else transcription
                chunks = parse_chunks(
                    original,
                    len(audio),
                    audio_sha256=fingerprint,
                    allow_partial=cfg.failure_policy == "partial",
                )
                failed = parse_failed(original)
                asr = replayed(original)
                if isinstance(original, dict):
                    original_sha = (original.get("audio") or {}).get("sha256")
                    kept, replaced = carried_flags(original.get("review_flags") or [])
                    flags.extend(kept)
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
                    [
                        *("vad", "target_seconds", "limit_seconds", "merge_gap_ms", "padding_ms"),
                        "quiet_speech",
                    ],
                )
                if plan["regions"] is not None:
                    regions = [Span(**s) for s in plan["regions"]]
                flags.extend({"issue": "forced_cut", "sample": s} for s in plan["forced_cuts"])
                chunks = []
                result = None
                if plan["windows"]:
                    keys = ["asr", "batch_size", "max_tokens", "precision", "script_lock"]
                    if cfg.script_lock:
                        # Without the lock these languages only select word timing models.
                        keys.append("languages")
                    result = stage(
                        "asr",
                        {k: plan[k] for k in ("windows", "tentative")},
                        keys,
                        ["parrotlet"],
                        # A failed window is retried on resume, never served from cache.
                        reusable=lambda data: not data["failed"],
                    )
                    chunks = [Chunk(**{**c, "span": Span(**c["span"])}) for c in result["chunks"]]
                    flags.extend(script_flags(chunks))
                    windows, quiet = ([Span(**s) for s in plan[k]] for k in ("windows", "quiet"))
                    flags.extend(quiet_flags(windows, quiet, result["silent"]))
                    failed = [
                        FailedWindow(f["id"], Span(**f["span"]), f["reason"])
                        for f in result["failed"]
                    ]
                    if not failed and (folder / WINDOWS).is_dir():
                        # The stage file now holds all the text. Do not keep a second copy.
                        shutil.rmtree(folder / WINDOWS)
                stats = cache.report.get("asr", {})
                asr = recognized(
                    public,
                    revision=registry_revision,
                    result=result,
                    retries=stats.get("original", stats).get("oom_retries", []),
                )
            if chunks and cfg.alignment != "none":
                rows = stage(
                    "alignment",
                    [asdict(c) for c in chunks],
                    ["alignment", "languages", "min_token_score", "word_times"],
                    cfg.languages,
                )
                words = [
                    Word(**{**w, "span": Span(**w["span"]) if w["span"] else None}) for w in rows
                ]
            else:
                words = [w for c in chunks for w in unresolved(c, "disabled")]
            if chunks and cfg.diarization != "none":
                result = stage(
                    "diarization",
                    [],
                    ["diarization", "num_speakers"],
                    [cfg.diarization],
                    speaker_runtime,
                )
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
            "speaker_runtime": speaker_runtime,
            "settings": public,
            "models": used,
            "registry_revision": registry_revision,
            "join_rule": "single_space",
            "asr": asr,
            # Settings of stages that did not run. They do not describe this transcript.
            "settings_not_applied": list(ASR_SETTINGS) if replay else [],
        }
        # A replayed source already carries the flags of its own failed intervals.
        flags.extend(f.flag() for f in failed if f.flag() not in flags)
        if replay:
            provenance["replay_sha256"] = digest(original)
            provenance["replaced_review_flags"] = replaced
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
            failed=failed,
        )
        session["audio"]["file_sha256"] = file_digest.hexdigest()
        duration = len(audio) / RATE
        elapsed = perf_counter() - started
        cached = any(
            item["cached"] or item.get("windows", {}).get("reused")
            for item in cache.report.values()
        )
        report = dict(
            uses_checkpoints=cached,
            session_id=run["session_id"],
            audio_duration_seconds=duration,
            wall_seconds=round(elapsed, 4),
            real_time_factor=round(elapsed / duration, 5),
            complete=not failed,
            speed_multiplier=None if cached or failed else round(duration / elapsed, 3),
            stages=cache.report,
            summary=session["summary"],
            chunks=len(chunks),
            source=source,
        )
        write(folder / "benchmark.json", report)
        for name, text in exports(session).items():
            if text is None:
                (folder / name).unlink(missing_ok=True)
            else:
                write(folder / name, text)
        write(folder / "session.json", session)
        write(
            marker,
            dict(
                status="incomplete" if failed else "complete",
                session_id=run["session_id"],
                session_digest=digest(session),
            ),
        )
        return session
