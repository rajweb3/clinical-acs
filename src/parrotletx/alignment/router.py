"""Keep an unambiguous monotone word order through code switching."""

from ..schema import Chunk, Span
from .wav2vec2 import unresolved


def bounded_gaps(words):
    """Yield unsupported word runs with two aligned neighbors, in source samples."""
    i = 0
    while i < len(words):
        if words[i].span:
            i += 1
            continue
        j = i + 1
        while j < len(words) and words[j].span is None:
            j += 1
        if i > 0 and j < len(words) and all(w.status == "unsupported_script" for w in words[i:j]):
            lo, hi = words[i - 1].span.end, words[j].span.start
            if hi > lo:
                yield i, j, Span(lo, hi)
        i = j


class AlignmentRouter:
    def __init__(self, candidates):
        self.candidates = tuple(candidates)

    def align(self, clip, chunk):
        for provider in self.candidates:
            if provider.encode(chunk.text) is not None:
                return provider.align(clip, chunk)
        if not self.candidates:
            return unresolved(chunk, "unsupported_window")

        def support(provider):
            return sum(len(w) for w in chunk.text.split() if provider.encode(w) is not None)

        first = max(self.candidates, key=support)
        if not support(first):
            return unresolved(chunk, "unsupported_window")
        words = list(first.align(clip, chunk))
        for i, j, bounds in list(bounded_gaps(words)):
            text = " ".join(w.text for w in words[i:j])
            for other in self.candidates:
                if other is not first and other.encode(text) is not None:
                    gap = clip[bounds.start - chunk.span.start : bounds.end - chunk.span.start]
                    words[i:j] = other.align(gap, Chunk(chunk.id, bounds, text))
                    break
        return words
