"""In-process recognition for applications that reuse a model across recordings."""

import hashlib
import os
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import TypedDict

import numpy as np

from ..audio import load_audio
from ..batching import quiet_flags, script_flags, transcribe_windows
from ..config import MAX_BATCH_SIZE, Settings
from ..models import LOCK, location, verify
from ..provenance import locked_languages, window_settings
from ..providers import DEFAULTS
from ..resources import release_gpu, require
from ..schema import RATE
from ..vads.windows import plan_windows
from ..version import __version__
from .language import VoxLingua

MODEL_ID = LOCK["parrotlet"]["id"]
PathLike = str | os.PathLike[str]
Audio = PathLike | np.ndarray


class Segment(TypedDict):
    """One recognition window. Times refer to the original recording."""

    chunk_id: str
    start: float
    end: float
    start_sample: int
    end_sample: int
    text: str
    language: str | None
    language_score: float | None


class TranscriptionResult(TypedDict):
    """JSON-compatible ASR output, also accepted as a replay source."""

    schema: str
    status: str
    text: str
    segments: list[Segment]
    failed_intervals: list[dict]
    duration_seconds: float
    language: str | None
    languages: list[str]
    audio: dict
    revision: str
    provenance: dict
    review_flags: list[dict]
    clinician_review_required: bool


def _waveform(audio: Audio) -> np.ndarray:
    if isinstance(audio, (str, os.PathLike)):
        return load_audio(Path(audio).expanduser())
    if not isinstance(audio, np.ndarray) or audio.dtype.kind != "f":
        raise TypeError("Pass a path or a mono floating-point NumPy waveform from load_audio()")
    if audio.ndim != 1 or not 0 < len(audio) <= RATE * 7200:
        raise ValueError("Expected nonempty, one-dimensional 16 kHz audio up to two hours")
    with np.errstate(over="ignore"):
        samples = np.require(audio, dtype="<f4", requirements=["C", "W"])
    if not np.isfinite(samples).all():
        raise ValueError("Audio must contain only finite samples")
    return samples


def _snapshot(model: PathLike, asr_dir: PathLike | None, base: Settings) -> str | None:
    name = os.fspath(model)
    if name in (MODEL_ID, "parrotlet"):
        return os.fspath(asr_dir) if asr_dir is not None else base.asr_dir
    if asr_dir is not None:
        raise ValueError("Specify a model directory either positionally or via asr_dir")
    if not name or not Path(name).expanduser().is_dir():
        raise ValueError(f"Expected {MODEL_ID!r} or an existing local checkpoint directory")
    return name


def load_model(
    model_name_or_path: PathLike = MODEL_ID,
    device: str | None = None,
    compute_type: str | None = None,
    *,
    vad_method: str | None = None,
    batch_size: int | None = None,
    asr_dir: PathLike | None = None,
    models: PathLike | None = None,
    config: Settings | PathLike | None = None,
    language_detection: bool = False,
) -> "ASRPipeline":
    """Verify and load the pinned ASR once. No downloads or remote Python.

    A model ID resolves under models/parrotlet unless asr_dir is provided.
    A local directory must be the same verified snapshot. Explicit keywords
    override the optional Settings or YAML profile. Defaults are CUDA, BF16,
    Silero and batch size one. Use the returned object as a context manager.
    """
    base = config if isinstance(config, Settings) else Settings.load(config)
    if type(language_detection) is not bool:
        raise ValueError("language_detection must be True or False")
    cfg = replace(
        base,
        asr_dir=_snapshot(model_name_or_path, asr_dir, base),
        models=base.models if models is None else os.fspath(models),
        device=base.device if device is None else device,
        precision=base.precision if compute_type is None else compute_type,
        batch_size=base.batch_size if batch_size is None else batch_size,
        vad=base.vad if vad_method is None else vad_method,
    )
    if cfg.asr != "parrotlet" or cfg.vad not in ("silero", "energy"):
        raise ValueError("For custom providers use run_pipeline with a versioned registry")
    # Resolve once so changing the working directory cannot redirect a lazy load.
    cfg = replace(
        cfg,
        models=str(Path(cfg.models).expanduser().resolve()),
        asr_dir=str(location(cfg, "parrotlet")),
    )
    if not Path(cfg.asr_dir).is_dir():
        raise FileNotFoundError(
            "Parrotlet weights missing. Pass asr_dir or run 'parrotletx fetch parrotlet' first"
        )
    try:
        # Check capacity before hashing about 10 GB. Memory limits apply only when configured.
        require(cfg)
        verify(cfg, "parrotlet")
        detector = None if cfg.vad == "energy" else DEFAULTS[cfg.vad](cfg)
        lid = VoxLingua(cfg) if language_detection else None
        recognizer = DEFAULTS[cfg.asr](cfg)
    except ModuleNotFoundError as exc:
        raise ImportError("ASR dependencies missing. Install the parrotletx[asr] extra") from exc
    return ASRPipeline(cfg, recognizer, detector, lid)


def _languages(predictions):
    codes = list(dict.fromkeys(code for code, _ in predictions if code is not None))
    # Abstain for mixed recordings and for uncovered windows.
    single = codes[0] if len(codes) == 1 and all(c for c, _ in predictions) else None
    return single, codes


class ASRPipeline:
    """A reusable recognizer. Construct with load_model and close after the last call."""

    def __init__(self, settings, recognizer, detector, lid):
        self._cfg = settings
        self._asr = recognizer
        self._vad = detector
        self._lid = lid
        self._auto_language = lid is not None
        self._lock = Lock()

    @property
    def closed(self) -> bool:
        return self._asr is None

    @property
    def settings(self) -> Settings:
        return self._cfg

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Model is busy. Finish the current call before reusing it")
        try:
            yield
        finally:
            self._lock.release()

    def _check_open(self):
        if self.closed:
            raise RuntimeError("Model has been closed. Call load_model() again")

    def __enter__(self) -> "ASRPipeline":
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self) -> None:
        """Drop this handle's model references. Repeated calls are safe."""
        with self._exclusive():
            if self.closed:
                return
            self._asr = self._vad = self._lid = None
            release_gpu()

    def _select(self, cfg):
        """Give the recognizer the letters of one recording. Nothing stays from the last one."""
        if hasattr(self._asr, "restrict"):
            self._asr.restrict(cfg.languages if cfg.script_lock else None)
        elif cfg.script_lock:
            raise ValueError("This recognizer has no script lock. Set script_lock to false")

    @contextmanager
    def lend(self, cfg):
        """Lend the loaded detector and recognizer to one run of the full pipeline.

        Settings that were fixed when the model was loaded must be the same in cfg.
        """
        with self._exclusive():
            self._check_open()
            fixed = ("asr", "vad", "device", "precision", "max_tokens")
            same = all(getattr(cfg, k) == getattr(self._cfg, k) for k in fixed)
            if not same or location(cfg, "parrotlet") != location(self._cfg, "parrotlet"):
                raise ValueError(
                    "The loaded model has other settings. Load it with the profile of the run"
                )
            self._select(cfg)
            yield {cfg.vad: self._vad, cfg.asr: self._asr}

    def _predict(self, samples, windows):
        if self._lid is None:
            self._lid = VoxLingua(self._cfg)
        return [self._lid.predict(samples[s.start : s.end]) for s in windows]

    def detect_language(self, audio: Audio) -> str | None:
        """Get an acoustic language label without decoding. Mixed or unclear returns None.

        Loads the optional local VoxLingua snapshot on first use. To get segment
        labels during recognition set language_detection=True at load time.
        """
        with self._exclusive():
            self._check_open()
            samples = _waveform(audio)
            windows = plan_windows(samples, self._cfg, self._vad).windows
            return _languages(self._predict(samples, windows))[0] if windows else None

    def transcribe(
        self,
        audio: Audio,
        batch_size: int | None = None,
        *,
        languages: Sequence[str] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> TranscriptionResult:
        """Decode a path or mono 16 kHz floating NumPy array.

        languages overrides the loaded configuration for this recording only. With the script
        lock, they decide which letters the text can use.

        The optional callback receives fractions in (0, 1] after completed
        batches. Results contain window bounds, never invented word times.
        A window without usable text raises, unless the loaded configuration sets
        failure_policy to partial. The result then lists it in failed_intervals.
        No session, audio or transcript is written to disk.
        """
        with self._exclusive():
            self._check_open()
            cfg = self._cfg
            if languages is not None:
                if isinstance(languages, str):
                    raise ValueError("languages must be a sequence of language codes")
                cfg = replace(cfg, languages=tuple(languages))
            self._select(cfg)
            size = cfg.batch_size if batch_size is None else batch_size
            if type(size) is not int or not 1 <= size <= min(
                MAX_BATCH_SIZE, self._asr.max_batch_size
            ):
                raise ValueError("batch_size must be a positive integer within the model limit")
            if progress_callback is not None and not callable(progress_callback):
                raise TypeError("progress_callback must be callable")
            samples = _waveform(audio)
            fingerprint = hashlib.sha256(samples.view(np.uint8)).hexdigest()
            plan = plan_windows(samples, cfg, self._vad)
            windows, cuts = plan.windows, plan.cuts
            predictions = (
                self._predict(samples, windows)
                if self._auto_language
                else [(None, None)] * len(windows)
            )
            language, languages = _languages(predictions)
            retries = []
            failures = [] if cfg.failure_policy == "partial" else None
            silent = []
            chunks = transcribe_windows(
                samples,
                windows,
                self._asr,
                size,
                retries=retries,
                progress_callback=progress_callback,
                failures=failures,
                tentative=plan.tentative,
                silent=silent,
            )
            failed = failures or []
            detected = {f"c{i:03}": p for i, p in enumerate(predictions, 1)}
            segments = [
                Segment(
                    chunk_id=c.id,
                    start=c.span.start / RATE,
                    end=c.span.end / RATE,
                    start_sample=c.span.start,
                    end_sample=c.span.end,
                    text=c.text,
                    language=detected[c.id][0],
                    language_score=detected[c.id][1],
                )
                for c in chunks
            ]
            return TranscriptionResult(
                schema="parrotletx/asr/1",
                status="partial" if failed else "transcribed" if segments else "no_speech",
                text=" ".join(s["text"] for s in segments),
                segments=segments,
                failed_intervals=[
                    {
                        "chunk_id": f.id,
                        "start": f.span.start / RATE,
                        "end": f.span.end / RATE,
                        "start_sample": f.span.start,
                        "end_sample": f.span.end,
                        "reason": f.reason,
                    }
                    for f in failed
                ],
                duration_seconds=len(samples) / RATE,
                language=language,
                languages=languages,
                audio={
                    "sha256": fingerprint,
                    "sample_rate": RATE,
                    "channels": 1,
                    "samples": len(samples),
                },
                revision=LOCK["parrotlet"]["revision"],
                provenance={
                    "package": __version__,
                    "model": MODEL_ID,
                    "device": cfg.device,
                    "compute_type": cfg.precision,
                    "vad_method": cfg.vad,
                    "batch_size": size,
                    "max_tokens": cfg.max_tokens,
                    "failure_policy": cfg.failure_policy,
                    "script_lock": locked_languages(vars(cfg)),
                    "window_settings": window_settings(vars(cfg)),
                    "oom_retries": retries,
                    "language_detector": LOCK["voxlingua"]["revision"]
                    if self._auto_language
                    else None,
                },
                review_flags=[{"issue": "forced_cut", "sample": cut} for cut in cuts]
                + quiet_flags(windows, plan.quiet, silent)
                + script_flags(chunks)
                + [f.flag() for f in failed],
                clinician_review_required=True,
            )
