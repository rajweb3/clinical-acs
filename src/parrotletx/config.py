"""Validated, explicit deployment and experiment settings."""

import math
import re
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

MAX_BATCH_SIZE = 32


class _UniqueConfig(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        pairs = self.construct_pairs(node, deep=deep)
        if any(not isinstance(key, str) for key, _ in pairs) or len(dict(pairs)) != len(pairs):
            raise ValueError("Expected unique string settings")
        return dict(pairs)


@dataclass(frozen=True)
class Settings:
    models: str = "models"
    device: str = "cuda"
    languages: tuple[str, ...] = ("hi", "en")
    batch_size: int = 1
    max_tokens: int = 256
    precision: str = "bfloat16"
    vad: str = "silero"
    asr: str = "parrotlet"
    alignment: str = "wav2vec2"
    diarization: str = "pyannote"
    num_speakers: int | None = None
    target_seconds: int = 25
    limit_seconds: int = 28
    padding_ms: int = 200
    merge_gap_ms: int = 1000
    turn_gap_ms: int = 1000
    min_token_score: float = 0.1
    min_coverage: float = 0.6
    min_margin: float = 0.2
    worker_timeout: int = 1800
    asr_dir: str | None = None
    failure_policy: str = "strict"
    asr_min_free_gpu_gib: float | None = None
    asr_min_free_ram_gib: float | None = None
    script_lock: bool = False
    word_times: str = "strict"
    quiet_speech: bool = False

    def __post_init__(self):
        if not isinstance(self.languages, (tuple, list)) or any(
            not isinstance(x, str) for x in self.languages
        ):
            raise ValueError("languages must be a sequence of language codes")
        object.__setattr__(self, "languages", tuple(self.languages))
        if (
            not self.languages
            or set(self.languages) - {"en", "hi", "kn"}
            or len(set(self.languages)) != len(self.languages)
        ):
            raise ValueError("Use distinct languages from en, hi and kn")
        for field in fields(self):
            v = getattr(self, field.name)
            if field.type is int or field.name == "num_speakers" and v is not None:
                if type(v) is not int or v < (0 if field.name.endswith("_ms") else 1):
                    raise ValueError(f"Invalid integer setting {field.name}")
            if field.type is float and (
                type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
            ):
                raise ValueError(f"Invalid threshold {field.name}")
            if (field.type is str or field.name == "asr_dir" and v is not None) and (
                not isinstance(v, str) or not v
            ):
                raise ValueError(f"Invalid string setting {field.name}")
            if field.name.startswith("asr_min_free_") and v is not None:
                if type(v) not in (int, float) or not 0 <= v <= 1024:
                    raise ValueError(f"Invalid memory requirement {field.name}")
        if self.failure_policy not in {"strict", "partial"}:
            raise ValueError("Use failure_policy strict or partial")
        if type(self.script_lock) is not bool:
            raise ValueError("Use script_lock true or false")
        if type(self.quiet_speech) is not bool:
            raise ValueError("Use quiet_speech true or false")
        if self.quiet_speech and self.vad == "energy":
            raise ValueError("quiet_speech needs a speech detector. Use vad silero or turn it off")
        if self.word_times not in {"strict", "extended"}:
            raise ValueError("Use word_times strict or extended")
        if self.device not in {"cpu", "cuda"} or self.precision not in {"bfloat16", "float32"}:
            raise ValueError("Use cpu or cuda with bfloat16 or float32")
        if max(self.padding_ms, self.turn_gap_ms, self.merge_gap_ms) > 30000:
            raise ValueError("Millisecond limits cannot exceed 30000")
        if (
            self.limit_seconds > 30
            or self.target_seconds > self.limit_seconds
            or self.batch_size > MAX_BATCH_SIZE
            or self.max_tokens > 2048
        ):
            raise ValueError("Invalid inference limits")
        for provider, options in [
            (self.vad, ("silero", "energy")),
            (self.asr, ("parrotlet",)),
            (self.alignment, ("wav2vec2", "none")),
            (self.diarization, ("pyannote", "nemotron", "none")),
        ]:
            if provider not in options and not re.fullmatch("custom_[a-z0-9_]+", provider):
                raise ValueError("Unsupported profile provider")
        if self.diarization == "none" and self.num_speakers is not None:
            raise ValueError("num_speakers requires diarization")
        if self.diarization == "nemotron" and self.num_speakers is not None:
            raise ValueError("nemotron counts the speakers itself. Remove num_speakers")

    @classmethod
    def load(cls, path=None, **options):
        data = {}
        if path:
            path = Path(path).resolve(strict=True)
            data = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueConfig)
            if not isinstance(data, dict):
                raise ValueError("Expected a settings map")
            for name in ("models", "asr_dir"):
                if data.get(name):
                    data[name] = str((path.parent / Path(data[name]).expanduser()).resolve())
        data.update({k: v for k, v in options.items() if v is not None})
        if set(data) - {f.name for f in fields(cls)}:
            raise ValueError("Unknown setting")
        return cls(**data)
