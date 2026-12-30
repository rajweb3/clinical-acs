"""Speaker turns from Nemotron 3 Diarization, through the class built into Transformers.

The model needs Transformers 5.18 or later. The recognizer needs a version below 5. The newer
library therefore has a directory of its own, and only the speaker worker imports it.
"""

import os
import sys
from importlib.metadata import distributions

from ..schema import RATE, Span, Timeline, Turn

LIBRARY = "PARROTLETX_SPEAKER_LIBS"
MINIMUM = (5, 18)


def speaker_library():
    """Return the version of Transformers that the speaker stage would import."""
    folder = os.environ.get(LIBRARY)
    found = distributions(name="transformers", path=[folder] if folder else sys.path)
    version = next((d.version for d in found), None)
    if version is None or tuple(int(x) for x in version.split(".")[:2]) < MINIMUM:
        raise ImportError(
            "The nemotron speaker model needs its own Transformers 5.18 or later. Install "
            "deploy/speaker.lock in a separate directory and set PARROTLETX_SPEAKER_LIBS to it"
        )
    return version


def load_nemotron(folder, device):
    """Load verified local files. Call in a process that has not imported Transformers."""
    speaker_library()
    libs = os.environ.get(LIBRARY)
    if libs and libs not in sys.path:
        if "transformers" in sys.modules:
            raise RuntimeError("Another Transformers version is already loaded in this process")
        sys.path.insert(0, libs)
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model, info = AutoModelForAudioFrameClassification.from_pretrained(
        folder,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incompatible speaker checkpoint")
    return NemotronDiarizer(processor, model.to(device))


class NemotronDiarizer:
    """Use a preloaded model on the full waveform. It finds up to eight speakers itself."""

    def __init__(self, processor, model):
        self.processor = processor
        self.model = model.eval()

    def diarize(self, audio):
        import torch

        device = next(self.model.parameters()).device
        inputs = self.processor(audio, sampling_rate=RATE).to(device)
        # The network splits long audio itself, so memory does not grow with its square.
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite speaker scores. Verify the model files")
        rows = self.processor.extract_speaker_dict(logits, inputs.get("attention_mask"))[0]
        turns = []
        for row in rows:
            start = max(0, round(row["Start"] * RATE))
            end = min(len(audio), round(row["End"] * RATE))
            if start < end:
                turns.append(Turn(Span(start, end), f"SPEAKER_{row['Speaker']:02}"))
        # Simultaneous voices give overlapping turns. There is no separate primary timeline.
        return Timeline(turns)
