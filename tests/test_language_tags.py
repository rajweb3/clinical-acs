"""Tags such as <hi> stay in the source text, and nobody ever seems to have said them."""

import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from parrotletx.__main__ import execute, parser
from parrotletx.alignment.wav2vec2 import labels_for
from parrotletx.batching import transcribe_windows
from parrotletx.errors import WindowFailure
from parrotletx.evaluation import evaluate
from parrotletx.schema import (
    RATE,
    Attribution,
    Chunk,
    Span,
    Timeline,
    Turn,
    Word,
    is_marker,
    spoken,
)
from parrotletx.session import conversation_text, make_session


def session(*texts, languages=("hi", "en")):
    """One window of five seconds per text. Every spoken word lasts a second, and A says all."""
    chunks, assigned = [], []
    for number, text in enumerate(texts):
        chunk = Chunk(f"c{number + 1:03}", Span(number * 5 * RATE, (number + 1) * 5 * RATE), text)
        chunks.append(chunk)
        for i, name in enumerate(text.split()):
            start = chunk.span.start + i * RATE
            word = Word(chunk.id, name, Span(start, start + RATE))
            if is_marker(name):
                word = Word(chunk.id, name, None, "marker")
            assigned.append(Attribution(word, "A" if word.span else None, "test", None, 0))
    length = len(texts) * 5 * RATE
    return make_session(
        session_id="s",
        source="test",
        length=length,
        fingerprint="f",
        chunks=chunks,
        regions=None,
        timeline=Timeline([Turn(Span(0, length), "A")]),
        assigned=assigned,
        flags=[],
        provenance={"settings": {"languages": list(languages)}},
        gap=RATE,
    )


class TagTests(unittest.TestCase):
    def test_what_is_a_tag(self):
        for word in ("<hi>", "<en-in>", "<EN-IN>", "<is>", "<is>.", "<hi><en>"):
            with self.subTest(word):
                self.assertTrue(is_marker(word))
        # A tag that touches a word must not hide the word. Everything else stays visible.
        for word in ("<hi>नमस्ते", "नमस्ते<is>", "<noise>", "<b>", "<120>", "a<b", "hi", "।"):
            with self.subTest(word):
                self.assertFalse(is_marker(word))
        self.assertEqual(spoken("<hi>नमस्ते"), "नमस्ते")
        self.assertEqual(spoken("BP <120>"), "BP <120>")

    def test_conversation_has_no_tags(self):
        result = session("<hi> one two", "<en-in> three <is> <hi>four")
        self.assertEqual(result["transcript"], "<hi> one two <en-in> three <is> <hi>four")
        self.assertEqual(len(result["words"]), 7)
        ((line,), text) = result["conversation"], conversation_text(result)
        # The line goes on across the windows, and no word of it is uncertain.
        self.assertEqual((line["speaker_id"], line["text"]), ("A", "one two three four"))
        self.assertEqual(line["uncertain_word_ids"], [])
        self.assertEqual(text.splitlines()[1:], ["[00:01] A: one two three four"])

    def test_only_unusual_tags_need_a_review(self):
        def flagged(*texts, **options):
            flags = session(*texts, **options)["review_flags"]
            return [(f["chunk_id"], f["marker"]) for f in flags if "marker" in f], len(flags)

        self.assertEqual(flagged("<hi> one", "<en-in> two"), ([], 0))
        # Each of the others has a flag for the word and one for its place in the text.
        for texts, options, expected in (
            (["<is> one"], {}, [("c001", "<is>")]),
            (["one <hi> two"], {}, [("c001", "<hi>")]),
            (["<hi> one <hi> two"], {}, [("c001", "<hi>")]),
            (["<hi> one"], {"languages": ["en"]}, [("c001", "<hi>")]),
            (["one", "<hi>"], {}, [("c002", "<hi>")]),
        ):
            with self.subTest(texts=texts, **options):
                self.assertEqual(flagged(*texts, **options), (expected, 2 * len(expected)))

    def test_a_tag_alone_is_a_missing_text(self):
        class Decoder:
            max_batch_size = 1

            def transcribe_batch(self, clips):
                return {k: "<hi>" if k == "c002" else "<hi> one" for k in clips}

        audio, windows = (
            np.zeros(3 * RATE, "float32"),
            [Span(i * RATE, (i + 1) * RATE) for i in range(3)],
        )
        with self.assertRaises(WindowFailure) as caught:
            transcribe_windows(audio, windows, Decoder())
        self.assertEqual(caught.exception.failures, {"c002": "empty_transcript"})
        failures, silent = [], []
        chunks = transcribe_windows(audio, windows, Decoder(), failures=failures)
        self.assertEqual([c.text for c in chunks], ["<hi> one", "<hi> one"])
        self.assertEqual([f.id for f in failures], ["c002"])
        # A quiet sound without words may stay without text, as before.
        chunks = transcribe_windows(audio, windows, Decoder(), tentative=["c002"], silent=silent)
        self.assertEqual((len(chunks), silent), (2, ["c002"]))

    def test_scores_and_counts_ignore_tags(self):
        result = evaluate(session("<hi> one two <is>"), {"transcript": "one two"})
        for name in ("strict_wer", "normalized_wer", "normalized_cer", "unknown_fraction"):
            with self.subTest(name):
                self.assertEqual(result[name], 0)
        self.assertEqual((result["hypothesis_words"], result["timed_fraction"]), (2, 1))
        with TemporaryDirectory() as tmp:
            audio, chunks = Path(tmp) / "a.wav", Path(tmp) / "c.json"
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((1, 2, RATE, 0, "NONE", ""))
                stream.writeframes(bytes(2 * RATE))
            rows = [dict(chunk_start=0, chunk_end=1, text="<hi> one <is>")]
            chunks.write_text(json.dumps(rows))
            report = execute(parser().parse_args(["inspect", str(audio), str(chunks)]))
        self.assertEqual(report["markers"], 2)

    def test_a_joined_tag_does_not_cost_the_time_of_a_word(self):
        vocab = {"a": 1, "b": 2}
        self.assertEqual(labels_for("<hi>ab", vocab, "|", 0), [1, 2])
        self.assertIsNone(labels_for("<hi>", vocab, "|", 0))


if __name__ == "__main__":
    unittest.main()
