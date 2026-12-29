"""Stages can run in separate processes. Models stay caller-owned."""

import hashlib
import json
import math
from pathlib import Path

from .batching import transcribe_windows
from .schema import RATE, Chunk, Span
from .vads import merge_chunks


def transcribe(audio, vad, asr, *, batch_size=1):
    regions = list(vad.detect(audio))
    windows = merge_chunks(regions, len(audio))
    return transcribe_windows(audio, windows, asr, batch_size)


def load_chunks(path, length):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_chunks(data, length)


def _seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid time in source transcript")
    return round(value * RATE)


def _bounds(row):
    # A 0.2 session contains both clocks. Never silently prefer a conflicting pair.
    candidates = []
    for start, end, convert in (
        ("start_sample", "end_sample", None),
        ("start_seconds", "end_seconds", _seconds),
        ("chunk_start", "chunk_end", _seconds),
        ("start", "end", _seconds),
    ):
        if start in row or end in row:
            if start not in row or end not in row:
                raise ValueError("Incomplete chunk bounds")
            if convert is None:
                candidates.append(Span(row[start], row[end]))
            else:
                candidates.append(Span(convert(row[start]), convert(row[end])))
    if len(set(candidates)) != 1:
        raise ValueError("Missing or inconsistent chunk bounds")
    return candidates[0]


def parse_chunks(data, length, *, audio_sha256=None):
    is_asr = isinstance(data, dict) and data.get("schema") == "parrotletx/asr/1"
    if isinstance(data, dict):
        audio = data.get("audio", {})
        if not isinstance(audio, dict) or any(
            key in audio and (type(audio[key]) is not int or audio[key] != expected)
            for key, expected in (("sample_rate", RATE), ("samples", length), ("channels", 1))
        ):
            raise ValueError("Transcript audio metadata mismatch")
        # Legacy duration was sometimes rounded to milliseconds.
        if (
            "duration_seconds" in data
            and abs(_seconds(data["duration_seconds"]) - length) > RATE // 1000
        ):
            raise ValueError("Transcript duration mismatch")
        if audio_sha256 and audio.get("sha256") and audio["sha256"] != audio_sha256:
            raise ValueError("Transcript recording fingerprint mismatch")
        if is_asr:
            if "chunks" in data or not audio.get("sha256"):
                raise ValueError("Expected a single ASR segment list and recording fingerprint")
            rows = data.get("segments")
            if data.get("status") != ("transcribed" if rows else "no_speech"):
                raise ValueError("ASR status and segment count disagree")
        else:
            rows = data.get("chunks")
    else:
        rows = data
    if not isinstance(rows, list):
        raise ValueError("Expected a list of chunks")
    result = []
    last = 0
    seen = set()
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError("Expected a chunk record")
        key = row.get("chunk_id", f"c{i:03}")
        if not isinstance(key, str):
            raise ValueError("Chunk identifiers must be strings")
        span = _bounds(row)
        if (
            not key.strip()
            or len(key) > 128
            or key in seen
            or span.start < last
            or span.end > length
        ):
            raise ValueError("Invalid chunk ID or bounds")
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError("Missing chunk text")
        seen.add(key)
        last = span.end
        result.append(Chunk(key, span, row["text"]))
    if is_asr and data.get("text") != " ".join(c.text for c in result):
        raise ValueError("ASR text and segments differ")
    return result


def align(audio, chunks, aligner):
    """Accept Chunk records, an ASR result or the result's segment list."""
    if isinstance(chunks, dict):
        import numpy as np

        canonical = np.ascontiguousarray(audio, dtype="<f4")
        chunks = parse_chunks(
            chunks, len(audio), audio_sha256=hashlib.sha256(canonical).hexdigest()
        )
    elif isinstance(chunks, list) and chunks and isinstance(chunks[0], dict):
        chunks = parse_chunks(chunks, len(audio))
    words = []
    last = 0
    for chunk in chunks:
        s = chunk.span
        if s.end > len(audio) or s.start < last:
            raise ValueError("Out-of-order or out-of-bounds chunk")
        output = list(aligner.align(audio[s.start : s.end], chunk))
        if [w.text for w in output] != chunk.text.split():
            raise ValueError("Aligner changed source words")
        cursor = s.start
        for word in output:
            if word.chunk_id != chunk.id:
                raise ValueError("Wrong chunk ID")
            if word.span is not None:
                if word.span.start < cursor or word.span.end > s.end:
                    raise ValueError("Word outside its source interval")
                cursor = word.span.end
        words.extend(output)
        last = s.end
    return words


def group_turns(assigned, *, gap=RATE):
    groups = []
    for item in assigned:
        prev = groups[-1][-1] if groups else None
        if (
            prev
            and item.speaker_id
            and prev.speaker_id == item.speaker_id
            and prev.word.span
            and item.word.span
            and 0 <= item.word.span.start - prev.word.span.end <= gap
        ):
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups
