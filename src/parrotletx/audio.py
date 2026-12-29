"""One canonical clock. Bound untrusted decodes and reject overlong inputs."""

import subprocess
from pathlib import Path

import numpy as np

from .schema import RATE


def load_audio(path, *, max_seconds=7200, timeout=600):
    source = Path(path).resolve(strict=True)
    if not source.is_file() or max_seconds <= 0 or timeout <= 0:
        raise ValueError("Expected a local audio file and positive decode limits")
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "wav,mp3,flac,ogg,aac,mov,matroska,webm,aiff",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-t",
        str(max_seconds + 1),
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    raw = subprocess.run(
        args, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout
    ).stdout
    audio = np.frombuffer(raw, dtype="<f4")
    if len(audio) > max_seconds * RATE:
        raise ValueError("Recording exceeds configured decode limit")
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Empty or non-finite recording")
    return audio.copy()
