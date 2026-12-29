from ..schema import RATE


class ParrotletASR:
    """Wrap an already loaded, tested decoder. No weights are loaded here."""

    max_batch_size = 1

    def __init__(self, model):
        self.model = model

    def transcribe_batch(self, clips):
        if len(clips) != 1:
            raise ValueError("Single-waveform adapter requires batch size one")
        key, audio = next(iter(clips.items()))
        if not 0 < len(audio) <= RATE * 30:
            raise ValueError("Invalid input duration")
        return {key: self.model.transcribe(audio, RATE)}
