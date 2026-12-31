"""Dispatch keyed batches with bounded, observable CUDA memory recovery."""

import gc
import sys

from .errors import WindowFailure
from .schema import RATE, Chunk, FailedWindow, spoken, window_id


def script_flags(chunks):
    """Review flags for windows in which the script lock changed the recognizer's choice."""
    return [dict(chunk_id=c.id, issue="script_limited") for c in chunks if c.script_limited]


def quiet_flags(windows, quiet, silent=()):
    """Review flags for every voice that was found only after amplification.

    A window in silent had such a sound and no other speech, and the recognizer found no words.
    """
    flags = []
    for i, window in enumerate(windows, 1):
        key = window_id(i)
        for part in quiet:
            start, end = max(window.start, part.start), min(window.end, part.end)
            if start < end:
                issue = "quiet_sound_without_text" if key in silent else "quiet_speech"
                flags.append(dict(chunk_id=key, issue=issue, start_sample=start, end_sample=end))
    return flags


def transcribe_windows(
    audio,
    windows,
    asr,
    batch_size=1,
    *,
    retries=None,
    progress_callback=None,
    failures=None,
    store=None,
    tentative=(),
    silent=None,
):
    """Return one chunk per window, in order.

    By default the first window without usable text raises. Pass a list as failures to
    record such windows there and continue. A result without any text always raises.
    An optional store loads finished windows and saves each new one as it completes.
    A tentative window may hold no words at all. Its ID then goes to the list silent.
    """
    if type(batch_size) is not int or not 1 <= batch_size <= asr.max_batch_size:
        raise ValueError("Batch size exceeds the provider capability")
    previous = 0
    for span in windows:
        if span.start < previous or span.end > len(audio) or span.end - span.start > 30 * RATE:
            raise ValueError("Invalid or overlapping window")
        previous = span.end

    items = [(window_id(i), s) for i, s in enumerate(windows, 1)]
    done = {}
    failed = {}
    empty = []

    def dispatch(batch):
        reasons = {}
        exhausted = False
        try:
            outputs = asr.transcribe_batch({k: audio[s.start : s.end] for k, s in batch})
        except WindowFailure as exc:
            outputs, reasons = exc.completed, dict(exc.failures)
        except FloatingPointError:
            # Generation stops for the whole batch, so no window has a result yet.
            if failures is None:
                raise
            outputs, reasons = {}, {k: "non_finite_scores" for k, _ in batch}
        except RuntimeError as exc:
            torch = sys.modules.get("torch")
            if len(batch) == 1 or torch is None or not isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            exhausted = True
        if exhausted:
            # The exception traceback must be released before clearing CUDA blocks.
            if retries is not None:
                retries.append(dict(first=batch[0][0], batch_size=len(batch)))
            gc.collect()
            torch.cuda.empty_cache()
            mid = len(batch) // 2
            dispatch(batch[:mid])
            dispatch(batch[mid:])
            return
        if sorted([*outputs, *reasons]) != sorted(k for k, _ in batch):
            raise ValueError("ASR returned missing or unexpected IDs")
        for key, span in batch:
            if key in reasons:
                continue
            if not isinstance(outputs[key], str):
                raise ValueError("ASR returned a result that is not text")
            if not spoken(outputs[key]).strip():
                # A language tag alone is not a transcript either.
                if key in tentative:
                    empty.append(key)
                else:
                    reasons[key] = "empty_transcript"
                continue
            done[key] = Chunk(key, span, outputs[key], key in getattr(asr, "limited", ()))
            if store is not None:
                store.save(done[key], len(batch))
        if not reasons:
            return
        if failures is None:
            raise WindowFailure(reasons)
        for key, span in batch:
            if key not in reasons:
                continue
            if len(batch) > 1:
                # Separate the failing window from its neighbors once before recording it.
                dispatch([(key, span)])
            else:
                failed[key] = FailedWindow(key, span, reasons[key])

    if store is not None:
        done.update({k: c for k, s in items if (c := store.load(k, s)) is not None})
    pending = [item for item in items if item[0] not in done]
    for i in range(0, len(pending), batch_size):
        dispatch(pending[i : i + batch_size])
        if progress_callback is not None:
            progress_callback((len(done) + len(failed) + len(empty)) / len(items))
    if not pending and progress_callback is not None:
        progress_callback(1.0)
    if failed and not done:
        raise WindowFailure({k: f.reason for k, f in failed.items()})
    if failures is not None:
        failures.extend(failed[k] for k, _ in items if k in failed)
    if silent is not None:
        silent.extend(sorted(empty))
    return [done[k] for k, _ in items if k in done]
