"""Keep recognized text in the letters of the selected languages.

The recognizer sometimes writes clear English or Hindi speech in the letters of another
Indian language. The lock removes those letters from its choices at every step. It never
adds, removes or replaces text afterwards.
"""

import re

# Latin letters, digits, punctuation and symbols. Always available, because medicine names
# and units are normally written in English.
COMMON = ((0x0000, 0x0250), (0x2000, 0x2C00))
SCRIPTS = {
    "en": (),
    "hi": ((0x0900, 0x0980),),
    # The two danda marks end sentences in several Indian scripts.
    "kn": ((0x0C80, 0x0D00), (0x0964, 0x0966)),
}


def blocked_tokens(vocab, languages):
    """Return the IDs of all tokens that contain a letter outside the selected scripts."""
    ranges = COMMON + tuple(r for lang in languages for r in SCRIPTS[lang])

    def foreign(piece):
        byte = re.fullmatch("<0x([0-9A-Fa-f]{2})>", piece)
        if byte:
            # Part of a longer character. Several of these could spell any script.
            return int(byte.group(1), 16) > 127
        return not all(any(lo <= ord(c) < hi for lo, hi in ranges) for c in piece)

    return sorted(i for piece, i in vocab.items() if foreign(piece))


class ScriptLock:
    """Decoder filter. Remembers each row whose first choice was a blocked letter."""

    def __init__(self, blocked, end):
        self.blocked = blocked
        self.end = end
        self.mask = None
        self.limited = None

    def __call__(self, input_ids, scores):
        import torch

        if self.mask is None:
            self.mask = torch.zeros(scores.shape[1], dtype=torch.bool, device=scores.device)
            # A tokenizer can list more tokens than the network scores.
            self.mask[[i for i in self.blocked if i < scores.shape[1]]] = True
            self.limited = torch.zeros(len(scores), dtype=torch.bool, device=scores.device)
        # Finished rows of a batch keep producing scores that nobody reads.
        running = ~(input_ids == self.end).any(dim=1)
        self.limited |= running & self.mask[scores.argmax(dim=-1)]
        return scores.masked_fill(self.mask, float("-inf"))
