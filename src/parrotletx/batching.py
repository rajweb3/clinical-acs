"""Dispatch keyed batches with bounded, observable CUDA memory recovery."""

import gc
import sys

from .schema import RATE, Chunk


def transcribe_windows(audio, windows, asr, batch_size=1, *, retries=None, progress_callback=None):
    if type(batch_size) is not int or not 1 <= batch_size <= asr.max_batch_size:
        raise ValueError("Batch size exceeds the provider capability")
    previous = 0
    for span in windows:
        if span.start < previous or span.end > len(audio) or span.end - span.start > 30 * RATE:
            raise ValueError("Invalid or overlapping window")
        previous = span.end

    def dispatch(items):
        try:
            outputs = asr.transcribe_batch({k: audio[s.start : s.end] for k, s in items})
        except RuntimeError as exc:
            torch = sys.modules.get("torch")
            if len(items) == 1 or torch is None or not isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
        else:
            if set(dict(items)) != set(outputs):
                raise ValueError("ASR returned missing or unexpected IDs")
            chunks = []
            for key, span in items:
                if not isinstance(outputs[key], str) or not outputs[key].strip():
                    raise ValueError("Missing transcript for an active speech window")
                chunks.append(Chunk(key, span, outputs[key]))
            return chunks
        # The exception traceback must be released before clearing CUDA blocks.
        if retries is not None:
            retries.append(dict(first=items[0][0], batch_size=len(items)))
        gc.collect()
        torch.cuda.empty_cache()
        mid = len(items) // 2
        return dispatch(items[:mid]) + dispatch(items[mid:])

    items = [(f"c{i:03}", s) for i, s in enumerate(windows, 1)]
    chunks = []
    for i in range(0, len(items), batch_size):
        chunks.extend(dispatch(items[i : i + batch_size]))
        if progress_callback is not None:
            progress_callback(len(chunks) / len(items))
    if not items and progress_callback is not None:
        progress_callback(1.0)
    return chunks
