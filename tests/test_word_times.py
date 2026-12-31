"""Extended word timing adds times without inventing any, and strict timing is unchanged."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import parrotletx as px
from parrotletx.alignment.multilingual import align_multilingual
from parrotletx.alignment.router import bounded_gaps, second_language
from parrotletx.alignment.wav2vec2 import Wav2Vec2Aligner, labels_for, unknown_letters
from parrotletx.schema import Chunk, Span, Timeline, Turn, Word
from parrotletx.session import make_session

HINDI = {"न": 1, "ह": 2, "|": 3, "[UNK]": 4}
# Like the Kannada model, which also knows eight Latin letters.
WITH_LATIN = {**HINDI, "a": 5}
ENGLISH = {"a": 1, "b": 2, "|": 3}


def aligner(vocab, **options):
    """A real aligner with one score row per 10 samples and no network."""

    class Model:
        config = SimpleNamespace(pad_token_id=0, inputs_to_logits_ratio=10)

        def eval(self):
            return self

    tokenizer = SimpleNamespace(get_vocab=lambda: vocab, word_delimiter_token="|")
    return Wav2Vec2Aligner(
        SimpleNamespace(tokenizer=tokenizer), Model(), min_score=0.5, language="test", **options
    )


def scores(*rows):
    """One dict of label to probability per frame. The rest goes to the blank label."""
    result = np.full((len(rows), 6), 1e-6)
    for line, row in zip(result, rows):
        for label, value in row.items():
            line[label] = value
        line[0] = max(1e-6, 1 - line[1:].sum())
    return np.log(result)


class AlignerTests(unittest.TestCase):
    def test_weak_words(self):
        chunk = Chunk("c", Span(100, 160), "a b")
        frames = scores({1: 0.9}, {}, {3: 0.9}, {}, {2: 0.2}, {})
        strict = aligner(ENGLISH).decode(frames, chunk)
        self.assertEqual([w.status for w in strict], ["aligned", "low_evidence"])
        self.assertIsNone(strict[1].span)
        extended = aligner(ENGLISH, extended=True).decode(frames, chunk)
        self.assertEqual([w.weak for w in extended], [False, True])
        self.assertEqual(extended[1].span, Span(140, 150))
        self.assertAlmostEqual(extended[1].score, 0.2)
        self.assertEqual(extended[0], strict[0])
        with self.assertRaisesRegex(ValueError, "timed word"):
            Word("c", "a", None, "low_evidence", weak=True)

    def test_lone_punctuation(self):
        chunk = Chunk("c", Span(0, 60), "a । b <is>")
        frames = scores({1: 0.9}, {}, {}, {}, {2: 0.9}, {})
        strict = aligner(ENGLISH).decode(frames, chunk)
        extended = aligner(ENGLISH, extended=True).decode(frames, chunk)
        self.assertEqual(strict[1].status, "unsupported_script")
        self.assertEqual(extended[1].status, "punctuation")
        self.assertEqual([w.status for w in (strict[3], extended[3])], ["marker", "marker"])
        # It keeps an unknown region of its own. Without one, words nearby moved to other speech.
        for options in ({}, {"extended": True}):
            targets = aligner(ENGLISH, **options)._targets("a । b", 9)
            self.assertEqual(targets, ([1, 9, 2], [(0, 1), None, (2, 3)]))
        # Only the reason differs. The times of the other words stay where they were.
        self.assertEqual([w.span for w in strict], [w.span for w in extended])

    def test_letter_that_the_model_lacks(self):
        """The Hindi model has no candra O, so words such as doctor had no time and no speaker."""
        chunk = Chunk("c", Span(0, 70), "ह नॉन ह")
        frames = scores({2: 0.9}, {3: 0.9}, {1: 0.9}, {}, {1: 0.8}, {3: 0.9}, {2: 0.9})
        strict = aligner(HINDI).decode(frames, chunk)
        self.assertEqual([w.status for w in strict], ["aligned", "unsupported_script", "aligned"])
        extended = aligner(HINDI, extended=True).decode(frames, chunk)
        self.assertEqual([w.span for w in extended], [Span(0, 10), Span(20, 50), Span(60, 70)])
        # The score comes from the known letters, and the time is never called certain.
        self.assertAlmostEqual(extended[1].score, 0.8)
        self.assertEqual([w.weak for w in extended], [False, True, False])
        self.assertEqual([extended[i].span for i in (0, 2)], [strict[i].span for i in (0, 2)])

    def test_most_letters_must_be_known(self):
        for word, expected in (
            ("नॉन", [1, 4, 1]),
            ("नॉ", [1, 4]),
            ("ॉन।", [4, 1]),
            ("नॉॉ", None),
            ("ॉ", None),
            ("ab", None),
            ("ನೋ", None),
            ("नॉ5", None),
            ("न+", None),
        ):
            with self.subTest(word=word):
                self.assertEqual(labels_for(word, HINDI, "|", 0, unknown_letters(HINDI)), expected)
        self.assertIsNone(labels_for("नॉन", HINDI, "|", 0))

    def test_only_letters_of_the_own_script_may_be_missing(self):
        """The Kannada model took the English word Ferrous, because it knows four of its letters."""
        self.assertEqual(unknown_letters(WITH_LATIN), (4, "DEVANAGARI"))
        self.assertEqual(unknown_letters({"A": 0, "<unk>": 3, "|": 4, "'": 5}), (3, "LATIN"))
        self.assertIsNone(unknown_letters(ENGLISH))
        self.assertIsNone(unknown_letters({"[UNK]": 0}))
        for word, expected in (("aa", [5, 5]), ("ab", None), ("aab", None), ("aनॉन", [5, 1, 4, 1])):
            with self.subTest(word=word):
                self.assertEqual(
                    labels_for(word, WITH_LATIN, "|", 0, unknown_letters(WITH_LATIN)), expected
                )


class GapTests(unittest.TestCase):
    def words(self, *items):
        return [
            Word(
                "c",
                text,
                value if isinstance(value, Span) else None,
                *([value] * isinstance(value, str)),
            )
            for text, value in items
        ]

    def test_window_edges(self):
        other = "unsupported_script"
        words = self.words(("x", other), ("न", Span(20, 30)), ("y", other), ("<is>", "marker"))
        self.assertEqual(list(bounded_gaps(words)), [])
        self.assertEqual(
            list(bounded_gaps(words, Span(5, 90))), [(0, 1, Span(5, 20)), (2, 4, Span(30, 90))]
        )
        # A word that failed for another reason gives no reliable text for a second model.
        words[2] = Word("c", "y", None, "low_evidence")
        self.assertEqual(list(bounded_gaps(words, Span(5, 90))), [(0, 1, Span(5, 20))])
        # Nothing is left between neighbors that touch.
        words = self.words(("न", Span(0, 9)), ("x", other), ("न", Span(9, 12)))
        self.assertEqual(list(bounded_gaps(words, Span(0, 12))), [])

    def test_language_choice(self):
        spelled = {"en": {"mg", "b"}, "kn": {"ನೋ"}}

        def supports(lang, word):
            return word in spelled[lang]

        for run, partial, expected in (
            (["mg", "b"], False, "en"),
            (["mg", "650"], False, None),
            (["mg", "650"], True, "en"),
            (["650"], True, None),
            (["ನೋ", "mg", "b"], True, "en"),
        ):
            with self.subTest(run=run, partial=partial):
                self.assertEqual(second_language(run, ["kn", "en"], supports, partial), expected)
        self.assertIsNone(second_language(["mg"], [], supports, True))


class MixedWindowTests(unittest.TestCase):
    TEXT = "a नहनह b 5 a"
    CHUNK = Chunk("c", Span(1000, 1150), TEXT)
    # The samples carry the letter that is spoken, so each fake network hears only its own.
    SOUND = np.repeat([1, 0, 11, 12, 11, 12, 0, 2, 0, 9, 9, 0, 1, 0, 0], 10).astype("float32")

    def setUp(self):
        self.audio = np.concatenate((np.zeros(1000, "float32"), self.SOUND))
        self.calls = []

    vocabs = {"hi": HINDI, "en": ENGLISH}

    def provider(self, lang, extended):
        base = aligner(self.vocabs[lang], extended=extended)
        heard = {"hi": {11: 1, 12: 2}, "en": {1: 1, 2: 2}}[lang]

        def align(clip, chunk):
            self.calls.append((lang, chunk.text, chunk.span))
            rows = [{heard[int(x)]: 0.9} if int(x) in heard else {} for x in clip[::10]]
            return base.decode(scores(*rows), chunk)

        return SimpleNamespace(align=align, encode=base.encode)

    def check(self, run):
        hindi = Span(1020, 1060)
        self.assertEqual([w.span for w in run(False)], [None, hindi, None, None, None])
        self.assertEqual(self.calls, [("hi", self.TEXT, self.CHUNK.span)])
        self.calls.clear()
        words = run(True)
        self.assertEqual([w.text for w in words], self.TEXT.split())
        self.assertEqual(
            [w.span for w in words],
            [Span(1000, 1010), hindi, Span(1070, 1080), None, Span(1120, 1130)],
        )
        # A number is never timed, not even inside a run that has times.
        self.assertEqual(words[3].status, "unsupported_script")
        self.assertEqual(
            self.calls[1:],
            [("en", "a", Span(1000, 1020)), ("en", "b 5 a", Span(1060, 1150))],
        )

    def isolated(self, chunk, extended):
        with TemporaryDirectory() as tmp:
            paths = {k: Path(tmp) / k for k in ("hi", "en")}
            for lang, vocab in self.vocabs.items():
                paths[lang].mkdir()
                (paths[lang] / "vocab.json").write_text(json.dumps(vocab))
            return align_multilingual(
                self.audio,
                [chunk],
                paths,
                lambda lang: self.provider(lang, extended),
                extended=extended,
            )

    def in_process(self, chunk, extended):
        providers = [self.provider(lang, extended) for lang in ("hi", "en")]
        return px.align(self.audio, [chunk], px.AlignmentRouter(providers, extended=extended))

    def test_isolated_route(self):
        self.check(lambda extended: self.isolated(self.CHUNK, extended))

    def test_in_process_route(self):
        self.check(lambda extended: self.in_process(self.CHUNK, extended))

    def test_missing_letter_on_both_routes(self):
        sound = np.repeat([1, 0, 11, 9, 12, 0, 2, 0], 10).astype("float32")
        self.audio = np.concatenate((np.zeros(1000, "float32"), sound))
        chunk = Chunk("c", Span(1000, 1080), "a नॉह b")
        for route in (self.isolated, self.in_process):
            with self.subTest(route.__name__):
                strict = [w.span for w in route(chunk, False)]
                self.assertEqual(strict, [Span(1000, 1010), None, Span(1060, 1070)])
                words = route(chunk, True)
                self.assertEqual(
                    [w.span for w in words], [Span(1000, 1010), Span(1020, 1050), Span(1060, 1070)]
                )
                self.assertEqual([w.weak for w in words], [False, True, False])

    def test_english_words_stay_with_the_english_model(self):
        self.vocabs = {"hi": WITH_LATIN, "en": ENGLISH}
        sound = np.repeat([11, 12, 0, 1, 2, 0, 12, 11], 10).astype("float32")
        self.audio = np.concatenate((np.zeros(1000, "float32"), sound))
        chunk = Chunk("c", Span(1000, 1080), "नह ab हन")
        for route in (self.isolated, self.in_process):
            with self.subTest(route.__name__):
                self.calls.clear()
                words = route(chunk, True)
                self.assertEqual([c[:2] for c in self.calls], [("hi", chunk.text), ("en", "ab")])
                self.assertEqual(words[1].span, Span(1030, 1050))
                self.assertEqual([w.weak for w in words], [False, False, False])


class SessionTests(unittest.TestCase):
    def test_weak_times_stay_visible(self):
        words = [
            Word("c001", "one", Span(0, 10), score=0.9),
            Word("c001", "two", Span(10, 20), score=0.01, weak=True),
            Word("c001", "।", None, "punctuation"),
            Word("c001", "3", None, "unsupported_script"),
        ]
        timeline = Timeline([Turn(Span(0, 40), "A")])
        session = make_session(
            session_id="s",
            source="test",
            length=40,
            fingerprint="f",
            chunks=[Chunk("c001", Span(0, 40), "one two । 3")],
            regions=None,
            timeline=timeline,
            assigned=px.assign_word_speakers(words, timeline),
            flags=[],
            provenance={},
            gap=100,
        )
        self.assertEqual([w["weak_timing"] for w in session["words"]], [False, True, False, False])
        self.assertEqual((session["summary"]["timed"], session["summary"]["weak_timing"]), (2, 1))
        self.assertEqual(
            [(f["word_id"], f["issue"]) for f in session["review_flags"]],
            [("c001-w002", "weak_timing"), ("c001-w004", "unsupported_script")],
        )

    def test_settings(self):
        self.assertEqual(px.Settings().word_times, "strict")
        with self.assertRaisesRegex(ValueError, "word_times"):
            px.Settings(word_times="all")


if __name__ == "__main__":
    unittest.main()
