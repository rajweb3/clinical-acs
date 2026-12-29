"""Stages can run in separate processes. Models stay caller-owned."""

import json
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


def parse_chunks(data, length):
    rows = data["chunks"] if isinstance(data, dict) else data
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
        if "start_sample" in row:
            start, end = row["start_sample"], row["end_sample"]
        else:
            start = round(float(row.get("chunk_start", row.get("start_seconds"))) * RATE)
            end = round(float(row.get("chunk_end", row.get("end_seconds"))) * RATE)
        span = Span(start, end)
        if not key.strip() or len(key) > 128 or key in seen or start < last or end > length:
            raise ValueError("Invalid chunk ID or bounds")
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError("Missing chunk text")
        seen.add(key)
        last = end
        result.append(Chunk(key, span, row["text"]))
    return result


def align(audio, chunks, aligner):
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
