"""Bound VAD regions without removing time from inside a window. See NOTICE.txt."""

from typing import NamedTuple

from ..schema import RATE, Span, window_id

# A shorter stretch between two windows is an ordinary pause.
PAUSE = RATE
# Long enough for a detector to judge, short enough for a one-word reply to set the volume.
PIECE = 3 * RATE
# Below -65 dBFS there is nothing to hear, even after amplification. A voice 40 dB below the
# main one is hardly audible in the room and more likely comes from outside of it.
FLOOR = 10 ** (-65 / 20)
RANGE = 10 ** (40 / 20)
# Level of speech close to a microphone, and the largest amplification used to reach it.
NORMAL, MAX_GAIN = 0.1, 100


def merge_chunks(regions, length, *, limit=28 * RATE, padding=RATE // 5, gap=RATE, target=None):
    if target is None:
        target = min(25 * RATE, limit)
    if not 0 < target <= limit <= 30 * RATE or min(length, padding, gap) < 0:
        raise ValueError("Invalid window limits")
    # Union padded intervals first so adjacent windows never own the same sample.
    merged = []
    for region in sorted(regions):
        if region.end > length:
            raise ValueError("Speech region exceeds recording")
        start = max(0, region.start - padding)
        end = min(length, region.end + padding)
        if merged and start <= merged[-1].end:
            start, end = merged[-1].start, max(merged.pop().end, end)
        merged.append(Span(start, end))

    result = []
    for region in merged:
        start, end = region.start, region.end
        # Prefer natural pauses. A detector should split continuous speech at
        # low energy. This hard guard guarantees that no samples are dropped.
        while end - start > limit:
            result.append(Span(start, start + target))
            start += target
        if result:
            prev = result[-1]
            if (
                start - prev.end <= gap
                and end - prev.start <= limit
                and prev.end - prev.start < target
            ):
                result[-1] = Span(prev.start, end)
                continue
        result.append(Span(start, end))
    return result


def energy_windows(audio):
    """Reproduce the EC2 control's 22–28 second minimum energy cuts."""
    import numpy as np

    start = 0
    out = []
    while len(audio) - start > 30 * RATE:
        low = start + 22 * RATE
        frames = audio[low : start + 28 * RATE].reshape(-1, RATE // 10)
        cut = low + int(np.argmin(np.mean(frames**2, axis=1))) * (RATE // 10) + RATE // 20
        out.append(Span(start, cut))
        start = cut
    if start < len(audio):
        out.append(Span(start, len(audio)))
    return out


def speech_windows(audio, regions, cfg):
    """Bound padded regions and split continuous speech at low local energy."""
    import numpy as np

    limit = cfg.limit_seconds * RATE
    target = cfg.target_seconds * RATE
    padded = []
    for r in sorted(regions):
        if r.end > len(audio):
            raise ValueError("Out-of-bounds VAD region")
        start = max(0, r.start - cfg.padding_ms * 16)
        end = min(len(audio), r.end + cfg.padding_ms * 16)
        if padded and start <= padded[-1].end:
            prev = padded.pop()
            start, end = prev.start, max(prev.end, end)
        padded.append(Span(start, end))
    pieces = []
    cuts = []
    for r in padded:
        start = r.start
        while r.end - start > limit:
            lo = start + max(target - 3 * RATE, target // 2)
            frames = audio[lo : start + limit].reshape(-1, RATE // 10)
            cut = lo + int(np.mean(frames**2, axis=1).argmin()) * (RATE // 10) + RATE // 20
            pieces.append(Span(start, cut))
            cuts.append(cut)
            start = cut
        pieces.append(Span(start, r.end))
    # Preserve already chosen adjacent boundaries.
    result = []
    for p in pieces:
        if (
            result
            and p.start not in cuts
            and p.start - result[-1].end <= cfg.merge_gap_ms * 16
            and p.end - result[-1].start <= limit
            and result[-1].end - result[-1].start < target
        ):
            result[-1] = Span(result[-1].start, p.end)
        else:
            result.append(p)
    return result, cuts


def _union(spans):
    merged = []
    for span in sorted(spans):
        if merged and span.start <= merged[-1].end:
            span = Span(merged[-1].start, max(merged.pop().end, span.end))
        merged.append(span)
    return merged


def _level(audio):
    """Volume of the louder parts, as the root mean square of 25 ms frames."""
    import numpy as np

    frames = audio[: len(audio) // 400 * 400].reshape(-1, 400)
    return float(np.percentile(np.sqrt(np.mean(frames**2, axis=1)), 95)) if len(frames) else 0.0


def quiet_voices(audio, windows, detector):
    """Find speech that the detector missed next to a much louder voice.

    Only audio outside every window is checked, because the recognizer would never get it.
    Overlapping pieces are judged alone, each at normal volume. In a longer piece, the
    silence around a short reply would set the volume. The recording itself is not changed.
    """
    import numpy as np

    # The usual volume, so that one shout or knock cannot hide everybody who speaks softly.
    main = float(np.median([_level(audio[w.start : w.end]) for w in windows])) if windows else 0.0
    floor = max(FLOOR, main / RANGE)
    found = []
    edges = [0, *(edge for w in windows for edge in (w.start, w.end)), len(audio)]
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start < PAUSE:
            continue
        for low in range(start, max(start + 1, end - PIECE // 2), PIECE // 2):
            piece = audio[low : min(end, low + PIECE)]
            level = _level(piece)
            if level < floor:
                continue
            louder = np.clip(piece * min(NORMAL / level, MAX_GAIN), -1, 1).astype("float32")
            for region in detector.detect(louder):
                found.append(Span(low + region.start, min(low + len(piece), low + region.end)))
    return _union(found)


class WindowPlan(NamedTuple):
    regions: list | None
    windows: list
    cuts: list
    # Regions that were found only after amplification.
    quiet: list
    # IDs of windows without any other speech. The recognizer decides whether they hold words.
    tentative: list


def plan_windows(audio, cfg, detector):
    """One window policy for the persistent Python API and isolated workers."""
    if cfg.vad == "energy":
        import numpy as np

        windows = energy_windows(audio) if np.any(audio) else []
        return WindowPlan(None, windows, [s.end for s in windows[:-1]], [], [])
    regions = heard = list(detector.detect(audio))
    windows, cuts = speech_windows(audio, regions, cfg)
    quiet = []
    # A new region can move a window boundary, so the audio between the new windows is checked
    # again. Every round covers more of the recording, and one or two rounds are normal.
    for _ in range(5 if cfg.quiet_speech else 0):
        found = quiet_voices(audio, windows, detector)
        if not found:
            break
        quiet += found
        regions = sorted([*regions, *found])
        windows, cuts = speech_windows(audio, regions, cfg)
    tentative = [
        window_id(i)
        for i, w in enumerate(windows, 1)
        if not any(r.start < w.end and r.end > w.start for r in heard)
    ]
    return WindowPlan(regions, windows, cuts, _union(quiet), tentative)
