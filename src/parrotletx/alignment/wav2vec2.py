"""Character CTC alignment with explicit unknown regions on the source clock."""

import unicodedata
from collections import Counter

import numpy as np

from ..schema import RATE, Span, Word, is_marker, spoken
from .ctc import token_frames


def unresolved(chunk, reason):
    return [
        Word(chunk.id, w, None, "marker" if is_marker(w) else reason) for w in chunk.text.split()
    ]


def untimed_reason(word, extended):
    if is_marker(word):
        return "marker"
    return "punctuation" if extended and not symbols(word) else "unsupported_script"


def symbols(text):
    chars = unicodedata.normalize("NFC", text)
    return [c for c in chars if not unicodedata.category(c).startswith("P") or c == "'"]


def script(char):
    """First word of the Unicode name, which is the script for every letter."""
    return unicodedata.name(char, "").partition(" ")[0]


def unknown_letters(vocab):
    """The label for letters that a model lacks, and the one script for which it may be used.

    Models can know a few letters of another script. The Kannada model knows eight Latin ones,
    and an English word must still go to the English model.
    """
    label = vocab.get("[UNK]", vocab.get("<unk>"))
    scripts = Counter(script(c) for c in vocab if len(c) == 1 and c.isalpha())
    return (label, scripts.most_common(1)[0][0]) if scripts and label is not None else None


def labels_for(word, vocab, separator, blank, unknown=None):
    """Labels for the letters of a word, or None if this vocabulary cannot spell it.

    A model may lack single letters of its own script. The Hindi model has none for candra O,
    the vowel in the Hindi spelling of doctor. With unknown_letters, the known letters carry
    the time of such a word. At least half of the letters must be known.
    """
    if is_marker(word) or len(word) > 256:
        return None
    label, own = unknown or (None, None)
    ids = []
    missing = 0
    for char in symbols(spoken(word)):
        if char.isnumeric():
            return None
        key = next(
            (c for c in (char, char.lower(), char.upper()) if len(c) == 1 and c in vocab), None
        )
        if key is None and label is not None and script(char) == own:
            ids.append(label)
            missing += 1
            continue
        if key is None or key == separator or vocab[key] == blank:
            return None
        ids.append(vocab[key])
    return ids if ids and missing * 2 <= len(ids) else None


class Wav2Vec2Aligner:
    """Time the words of one window. Words that this vocabulary cannot spell stay untimed.

    By default a word with a letter below min_score stays untimed too. Set extended to keep
    its time and mark it as weak. It then also times words with a letter that is missing in
    the vocabulary, always as weak.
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
        self.unknown = unknown_letters(self.vocab) if extended else None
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
            labels = labels_for(word, self.vocab, self.separator, self.blank, self.unknown)
            if labels is None:
                if gap_id is None:
                    return None
                # One gap per unsupported run. No original word receives its time. Lone
                # punctuation gets one too. Without it, nearby words moved to other speech.
                if not is_marker(word) and (not ids or ids[-1] != gap_id):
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
            unknown = self.unknown and self.unknown[0]
            known = [s for s, label in zip(scores[i:j], ids[i:j]) if label != unknown]
            score = min(known)
            # Without one of its letters, the time of a word is never certain.
            weak = score < self.min_score or len(known) < j - i
            if hi <= lo or weak and not self.extended:
                result.append(Word(chunk.id, text, None, "low_evidence", score, self.language))
            else:
                span = Span(lo, hi)
                result.append(Word(chunk.id, text, span, "aligned", score, self.language, weak))
        return result
