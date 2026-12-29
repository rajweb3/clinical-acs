from ..schema import RATE, Span


class SileroVAD:
    """Inject a local model and its matching get_speech_timestamps function."""

    def __init__(self, model, timestamps):
        self.model = model
        self.timestamps = timestamps

    def detect(self, audio):
        import torch

        segments = self.timestamps(
            torch.as_tensor(audio),
            self.model,
            sampling_rate=RATE,
            return_seconds=False,
            speech_pad_ms=0,
            max_speech_duration_s=25,
        )
        return [Span(int(s["start"]), int(s["end"])) for s in segments]
