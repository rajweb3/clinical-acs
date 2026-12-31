"""Public API. Optional model libraries load only during inference."""

from .alignment import AlignmentRouter, Wav2Vec2Aligner
from .asr import ASRPipeline, ParrotletASR, Segment, TranscriptionResult, load_model
from .attribution import assign_word_speakers
from .audio import load_audio
from .config import Settings
from .diarization import NemotronDiarizer, PyannoteDiarizer
from .jobs import JobQueue
from .pipeline import run_pipeline
from .service import serve
from .storage import read_verified_run
from .transcribe import align, group_turns, load_chunks, transcribe
from .vads import SileroVAD, merge_chunks
from .version import __version__

__all__ = [
    "load_model",
    "ASRPipeline",
    "Segment",
    "TranscriptionResult",
    "__version__",
    "load_audio",
    "load_chunks",
    "transcribe",
    "align",
    "group_turns",
    "assign_word_speakers",
    "AlignmentRouter",
    "Wav2Vec2Aligner",
    "NemotronDiarizer",
    "ParrotletASR",
    "PyannoteDiarizer",
    "SileroVAD",
    "merge_chunks",
    "Settings",
    "run_pipeline",
    "JobQueue",
    "serve",
    "read_verified_run",
]
