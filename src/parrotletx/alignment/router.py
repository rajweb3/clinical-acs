"""Keep an unambiguous monotone word order through code switching."""

from ..schema import Chunk, Span
from .wav2vec2 import unresolved

# Words that a second language cannot time either. They may sit inside a retried run.
SILENT = {"marker", "punctuation"}


def bounded_gaps(words, window=None):
    """Yield word runs in an unsupported script with the audio they must lie in.

    Without a window, a run needs a timed word on both sides and nothing else in it. With
    the window's span, its edges also bound a run, and markers or punctuation may be inside.
    """
    allowed = {"unsupported_script"} | (SILENT if window else set())
    i = 0
    while i < len(words):
        if words[i].span:
            i += 1
            continue
        j = i + 1
        while j < len(words) and words[j].span is None:
            j += 1
        inside = i > 0 and j < len(words)
        if (inside or window) and all(w.status in allowed for w in words[i:j]):
            lo = words[i - 1].span.end if i > 0 else window.start
            hi = words[j].span.start if j < len(words) else window.end
            if hi > lo:
                yield i, j, Span(lo, hi)
        i = j


def second_language(run, languages, supports, partial):
    """Pick the language for a run, or None. A partial match may leave numbers untimed."""
    if not partial:
        return next((k for k in languages if all(supports(k, w) for w in run)), None)

    def letters(k):
        return sum(len(w) for w in run if supports(k, w))

    best = max(languages, key=letters, default=None)
    return best if best is not None and letters(best) else None


class AlignmentRouter:
    def __init__(self, candidates, *, extended=False):
        self.candidates = tuple(candidates)
        self.extended = extended

    def align(self, clip, chunk):
        for provider in self.candidates:
            if provider.encode(chunk.text) is not None:
                return provider.align(clip, chunk)
        if not self.candidates:
            return unresolved(chunk, "unsupported_window")

        def supports(provider, word):
            return provider.encode(word) is not None

        def support(provider):
            return sum(len(w) for w in chunk.text.split() if supports(provider, w))

        first = max(self.candidates, key=support)
        if not support(first):
            return unresolved(chunk, "unsupported_window")
        words = list(first.align(clip, chunk))
        others = [c for c in self.candidates if c is not first]
        for i, j, bounds in list(bounded_gaps(words, chunk.span if self.extended else None)):
            run = [w.text for w in words[i:j]]
            other = second_language(run, others, supports, self.extended)
            if other is not None:
                gap = clip[bounds.start - chunk.span.start : bounds.end - chunk.span.start]
                words[i:j] = other.align(gap, Chunk(chunk.id, bounds, " ".join(run)))
        return words
