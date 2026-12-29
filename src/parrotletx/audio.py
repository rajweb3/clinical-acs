"""Decode a local recording once. FFmpeg is used only for audio input."""
from pathlib import Path
import subprocess

import numpy as np

from .schema import RATE


def load_audio(path):
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise ValueError("Expected a local file")
    args = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
            "-i", str(source), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
            "-f", "f32le", "pipe:1"]
    raw = subprocess.run(args, check=True, capture_output=True).stdout
    audio = np.frombuffer(raw, dtype="<f4").copy()
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Empty or non-finite recording")
    return audio
