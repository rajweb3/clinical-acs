"""Speaker evidence on word intervals. See NOTICE.txt."""

from bisect import bisect_left
from collections import defaultdict

from .schema import Attribution


class IntervalIndex:
    def __init__(self, turns):
        self.turns = sorted(turns, key=lambda t: t.span.start)
        self.starts = [turn.span.start for turn in self.turns]
        self.max_ends = []
        end = 0
        for turn in self.turns:
            end = max(end, turn.span.end)
            self.max_ends.append(end)

    def query(self, span):
        hits = []
        i = bisect_left(self.starts, span.end) - 1
        while i >= 0 and self.max_ends[i] > span.start:
            turn = self.turns[i]
            start = max(turn.span.start, span.start)
            end = min(turn.span.end, span.end)
            if end > start:
                hits.append((start, end, turn.speaker))
            i -= 1
        return hits[::-1]


def _coverage(hits):
    total = defaultdict(int)
    last = defaultdict(int)
    for start, end, speaker in hits:
        total[speaker] += max(0, end - max(start, last[speaker]))
        last[speaker] = max(end, last[speaker])
    return sorted(((v, k) for k, v in total.items()), reverse=True)


def _overlap(hits):
    latest = {}
    for start, end, label in hits:
        if any(other != label and stop > start for other, stop in latest.items()):
            return True
        latest[label] = max(end, latest.get(label, 0))
    return False


def assign_word_speakers(words, timeline, *, min_coverage=0.6, min_margin=0.2):
    if not (0 <= min_coverage <= 1 and 0 <= min_margin <= 1):
        raise ValueError("Invalid attribution thresholds")
    full = IntervalIndex(timeline.regular)
    primary = full if timeline.exclusive is None else IntervalIndex(timeline.exclusive)
    results = []
    for word in words:
        if word.span is None:
            results.append(Attribution(word, None, "untimed", None, 0))
            continue
        hits = full.query(word.span)
        overlap = _overlap(hits)
        ranked = _coverage(primary.query(word.span))
        length = word.span.end - word.span.start
        first, speaker = ranked[0] if ranked else (0, None)
        second = ranked[1][0] if len(ranked) > 1 else 0
        coverage = first / length
        if overlap:
            reason = "overlap"
        elif not ranked:
            reason = "no_turn"
        elif coverage < min_coverage:
            reason = "low_coverage"
        elif first == second or (first - second) / length < min_margin:
            reason = "ambiguous"
        else:
            reason = "assigned"
        results.append(
            Attribution(
                word,
                speaker if reason == "assigned" else None,
                reason,
                overlap,
                coverage,
                margin=(first - second) / length,
                leading=speaker if first > second else None,
            )
        )
    return results
