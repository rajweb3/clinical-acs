"""Bound VAD regions without removing time from inside a window. See NOTICE.txt."""
from ..schema import RATE, Span


def merge_chunks(regions, length, *, limit=28*RATE, padding=RATE//5, gap=RATE, target=None):
    if target is None:
        target = min(25*RATE, limit)
    if not 0 < target <= limit <= 30*RATE or min(length, padding, gap) < 0:
        raise ValueError("Invalid window limits")
    # Union padded intervals first so adjacent windows never own the same sample.
    merged = []
    for region in sorted(regions):
        if region.end > length:
            raise ValueError("Speech region exceeds recording")
        start = max(0, region.start-padding)
        end = min(length, region.end+padding)
        if merged and start <= merged[-1].end:
            start, end = merged[-1].start, max(merged.pop().end, end)
        merged.append(Span(start, end))

    result = []
    for region in merged:
        start, end = region.start, region.end
        # Prefer natural pauses. A detector should split continuous speech at
        # low energy. This hard guard guarantees that no samples are dropped.
        while end-start > limit:
            result.append(Span(start, start+target))
            start += target
        if result:
            prev = result[-1]
            if (start-prev.end <= gap and end-prev.start <= limit
                    and prev.end-prev.start < target):
                result[-1] = Span(prev.start, end)
                continue
        result.append(Span(start, end))
    return result
