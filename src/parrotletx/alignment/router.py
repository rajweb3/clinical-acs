from .wav2vec2 import unresolved


class AlignmentRouter:
    """Prefer compatible providers in caller-selected language order."""
    def __init__(self, candidates):
        self.candidates = tuple(candidates)

    def align(self, clip, chunk):
        for provider in self.candidates:
            if provider.encode(chunk.text) is not None:
                return provider.align(clip, chunk)
        return unresolved(chunk, "unsupported_window")
