"""Bound VAD regions without removing time from inside a window. See NOTICE.txt."""

from ..schema import RATE, Span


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


def plan_windows(audio, cfg, detector):
    """One window policy for the persistent Python API and isolated workers."""
    if cfg.vad == "energy":
        import numpy as np

        windows = energy_windows(audio) if np.any(audio) else []
        return None, windows, [s.end for s in windows[:-1]]
    regions = list(detector.detect(audio))
    windows, cuts = speech_windows(audio, regions, cfg)
    return regions, windows, cuts
