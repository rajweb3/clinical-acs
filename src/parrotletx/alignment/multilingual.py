"""Group by language so that only one acoustic model occupies memory at a time."""

import gc
import json
from collections import defaultdict

from ..schema import Chunk
from ..transcribe import align
from .router import bounded_gaps, second_language
from .wav2vec2 import labels_for, unknown_letters, unresolved


def align_multilingual(audio, chunks, paths, load, *, extended=False):
    vocabs = {
        lang: json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        for lang, folder in paths.items()
    }

    unknown = {lang: unknown_letters(vocab) if extended else None for lang, vocab in vocabs.items()}

    def supported(lang, word):
        return labels_for(word, vocabs[lang], "|", -1, unknown[lang]) is not None

    def choose(text):
        words = text.split()
        scores = {lang: sum(len(w) for w in words if supported(lang, w)) for lang in paths}
        best = max(scores, key=scores.get)
        return best if scores[best] else None

    primary = defaultdict(list)
    words = {}
    for chunk in chunks:
        lang = choose(chunk.text)
        if lang is None:
            words[chunk.id] = unresolved(chunk, "unsupported_window")
        else:
            primary[lang].append(chunk)
    retries = defaultdict(list)
    for lang, windows in primary.items():
        provider = load(lang)
        for chunk in windows:
            current = align(audio, [chunk], provider)
            words[chunk.id] = current
            for i, j, span in bounded_gaps(current, chunk.span if extended else None):
                run = [w.text for w in current[i:j]]
                other = second_language(run, [k for k in paths if k != lang], supported, extended)
                if other is not None:
                    retries[other].append((Chunk(chunk.id, span, " ".join(run)), i, j))
        del provider
        gc.collect()
    for lang, windows in retries.items():
        provider = load(lang)
        for chunk, i, j in windows:
            words[chunk.id][i:j] = align(audio, [chunk], provider)
        del provider
        gc.collect()
    return [w for chunk in chunks for w in words[chunk.id]]
