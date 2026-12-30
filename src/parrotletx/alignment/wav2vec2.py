"""Character CTC alignment with explicit unknown regions on the source clock."""

import unicodedata

import numpy as np

from ..schema import RATE, Span, Word
from .ctc import token_frames


def unresolved(chunk, reason):
    return [
        Word(chunk.id, w, None, "marker" if "<is>" in w else reason) for w in chunk.text.split()
    ]


def untimed_reason(word, extended):
    if "<is>" in word:
        return "marker"
    return "punctuation" if extended and not symbols(word) else "unsupported_script"


def symbols(text):
    chars = unicodedata.normalize("NFC", text)
    return [c for c in chars if not unicodedata.category(c).startswith("P") or c == "'"]


def labels_for(word, vocab, separator, blank):
    if "<is>" in word or len(word) > 256:
        return None
    ids = []
    for char in symbols(word):
        if char.isnumeric():
            return None
        key = next(
            (c for c in (char, char.lower(), char.upper()) if len(c) == 1 and c in vocab), None
        )
        if key is None or key == separator or vocab[key] == blank:
            return None
        ids.append(vocab[key])
    return ids or None


class Wav2Vec2Aligner:
    """Time the words of one window. Words that this vocabulary cannot spell stay untimed.

    By default a word with a letter below min_score stays untimed too. Set extended to keep
    its time and mark it as weak.
    """

    def __init__(self, processor, model, *, min_score, language="custom", extended=False):
        if not 0 <= min_score <= 1:
            raise ValueError("Invalid score floor")
        self.extended = extended
        self.processor = processor
        self.model = model.eval()
        self.min_score = min_score
        self.language = language
        self.blank = model.config.pad_token_id
        self.vocab = processor.tokenizer.get_vocab()
        self.separator = processor.tokenizer.word_delimiter_token
        self.stride = int(model.config.inputs_to_logits_ratio)
        width = step = 1
        for kernel, stride in zip(
            getattr(model.config, "conv_kernel", []), getattr(model.config, "conv_stride", [])
        ):
            width += (kernel - 1) * step
            step *= stride
        self.width = max(width, self.stride)
        self.offset = (self.width - self.stride) // 2

    def _targets(self, text, gap_id=None):
        ids, ranges = [], []
        for word in text.split():
            labels = labels_for(word, self.vocab, self.separator, self.blank)
            if labels is None:
                if gap_id is None:
                    return None
                # One gap per unsupported run. No original word receives its time. Lone
                # punctuation gets one too. Without it, nearby words moved to other speech.
                if "<is>" not in word and (not ids or ids[-1] != gap_id):
                    ids.append(gap_id)
                ranges.append(None)
                continue
            if ids and ids[-1] != gap_id and self.separator in self.vocab:
                ids.append(self.vocab[self.separator])
            ranges.append((len(ids), len(ids) + len(labels)))
            ids.extend(labels)
        return (ids, ranges) if any(ranges) else None

    def encode(self, text):
        return self._targets(text)

    def align(self, clip, chunk):
        import torch

        if len(clip) < self.width:
            return unresolved(chunk, "short_clip")
        if len(clip) > 30 * RATE:
            raise ValueError("Alignment requires windows of at most 30 seconds")
        batch = self.processor(clip, sampling_rate=RATE, return_tensors="pt")
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            logits = self.model(**{k: v.to(device) for k, v in batch.items()}).logits[0]
            probs = logits.float().log_softmax(-1).cpu().numpy()
        return self.decode(probs, chunk)

    def decode(self, probs, chunk):
        gap = probs.shape[1]
        target = self._targets(chunk.text, gap)
        if target is None:
            return unresolved(chunk, "unsupported_script")
        ids, ranges = target
        if gap in ids:
            # An unknown region may consume multiple frames without forcing its
            # spelling onto a different script. Penalize absorbing matched speech.
            filler = probs.max(axis=1, keepdims=True) - 0.15
            probs = np.concatenate((probs, filler), axis=1)
        spans = token_frames(probs, ids, self.blank)
        if spans is None:
            return unresolved(chunk, "no_path")
        scores = [float(np.exp(probs[a:b, label]).mean()) for label, (a, b) in zip(ids, spans)]
        result = []
        for text, pair in zip(chunk.text.split(), ranges):
            if pair is None:
                result.append(Word(chunk.id, text, None, untimed_reason(text, self.extended)))
                continue
            i, j = pair
            lo = chunk.span.start + self.offset + spans[i][0] * self.stride
            hi = min(chunk.span.end, chunk.span.start + self.offset + spans[j - 1][1] * self.stride)
            score = min(scores[i:j])
            weak = score < self.min_score
            if hi <= lo or weak and not self.extended:
                result.append(Word(chunk.id, text, None, "low_evidence", score, self.language))
            else:
                span = Span(lo, hi)
                result.append(Word(chunk.id, text, span, "aligned", score, self.language, weak))
        return result
