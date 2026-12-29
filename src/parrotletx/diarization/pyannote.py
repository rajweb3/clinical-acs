from ..schema import RATE, Span, Timeline, Turn


def _turns(annotation, length):
    result = []
    for segment, _, label in annotation.itertracks(yield_label=True):
        start = max(0, round(segment.start*RATE))
        end = min(length, round(segment.end*RATE))
        if start < end:
            result.append(Turn(Span(start, end), str(label)))
    return result


class PyannoteDiarizer:
    """Use a preloaded Community-1 pipeline on the full waveform."""
    def __init__(self, pipeline, num_speakers=None):
        self.pipeline = pipeline
        self.options = {} if num_speakers is None else {"num_speakers": num_speakers}

    def diarize(self, audio):
        import torch
        output = self.pipeline({"waveform": torch.as_tensor(audio).reshape(1, -1),
                                "sample_rate": RATE}, **self.options)
        regular = _turns(output.speaker_diarization, len(audio))
        exclusive = getattr(output, "exclusive_speaker_diarization", None)
        return Timeline(regular, _turns(exclusive, len(audio)) if exclusive is not None else None)
