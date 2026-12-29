"""Conservative character CTC baseline. Mixed text needs a compatible vocabulary."""
import re
import unicodedata
from ..schema import Span, Word
from .ctc import token_frames


def unresolved(chunk, reason):
    return [Word(chunk.id, w, None, "marker" if "<is>" in w else reason)
            for w in chunk.text.split()]


class Wav2Vec2Aligner:
    """Supply a local processor and matching CTC model in evaluation mode."""
    def __init__(self, processor, model, *, min_score):
        if not 0 <= min_score <= 1:
            raise ValueError("Choose a minimum token probability in [0,1]")
        self.processor = processor
        self.model = model.eval()
        self.min_score = min_score
        self.blank = model.config.pad_token_id
        self.vocab = processor.tokenizer.get_vocab()
        self.separator = processor.tokenizer.word_delimiter_token
        self.stride = int(model.config.inputs_to_logits_ratio)

    def encode(self, text):
        ids, ranges = [], []
        for word in text.split():
            if "<is>" in word:
                return None
            if ids:
                if self.separator not in self.vocab:
                    return None
                ids.append(self.vocab[self.separator])
            start = len(ids)
            spoken = re.sub(r'^[.,!?।…]+|[.,!?।…]+$', '', word)
            for char in unicodedata.normalize("NFC", spoken):
                if char.isnumeric():
                    return None
                key = next((c for c in (char, char.lower(), char.upper())
                            if len(c) == 1 and c in self.vocab), None)
                if key is None or key == self.separator or self.vocab[key] == self.blank:
                    return None
                ids.append(self.vocab[key])
            if len(ids) == start:
                return None
            ranges.append((start, len(ids)))
        return (ids, ranges) if ids else None

    def align(self, clip, chunk):
        from ..schema import RATE
        import torch
        encoded = self.encode(chunk.text)
        if encoded is None:
            return unresolved(chunk, "unsupported_window")
        if len(clip) < 400:
            return unresolved(chunk, "short_clip")
        ids, ranges = encoded
        batch = self.processor(clip, sampling_rate=RATE, return_tensors="pt")
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            logits = self.model(**{k: v.to(device) for k, v in batch.items()}).logits[0]
            probs = logits.float().log_softmax(-1).cpu().numpy()
        spans = token_frames(probs, ids, self.blank)
        if spans is None:
            return unresolved(chunk, "no_path")
        import numpy as np
        scores = [np.exp(probs[a:b, label]).mean() for label, (a, b) in zip(ids, spans)]
        result = []
        for text, (i, j) in zip(chunk.text.split(), ranges):
            lo = chunk.span.start + spans[i][0]*self.stride
            hi = min(chunk.span.end, chunk.span.start + spans[j-1][1]*self.stride)
            if hi <= lo or min(scores[i:j]) < self.min_score:
                result.append(Word(chunk.id, text, None, "low_evidence"))
            else:
                result.append(Word(chunk.id, text, Span(lo, hi)))
        return result
