"""The readable view never assigns a speaker, hides a reply or bridges a missing interval."""

import json
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import parrotletx as px
from parrotletx.schema import RATE, Attribution, Chunk, FailedWindow, Span, Timeline, Turn, Word
from parrotletx.session import conversation_lines, conversation_text, exports, make_session
from parrotletx.storage import read_verified_run


def item(text, speaker=None, start=None, chunk="c001", leading=None):
    span = None if start is None else Span(int(start * RATE), int((start + 0.5) * RATE))
    word = Word(chunk, text, span, "aligned" if span else "unsupported_script")
    return Attribution(word, speaker, "test", None, 0, leading=leading or speaker)


CHUNK = Chunk("c001", Span(0, 60 * RATE), "text")


class LineTests(unittest.TestCase):
    def lines(self, *items, chunks=(CHUNK,), failed=()):
        result = conversation_lines(items, chunks, failed=failed)
        return [(speaker, " ".join(i.word.text for i in group)) for speaker, group, _ in result]

    def test_uncertain_words(self):
        for title, middle, last, expected in (
            ("same speaker", [item("x")], item("b", "A", 2), [("A", "a x b")]),
            (
                "change of speaker",
                [item("x")],
                item("b", "B", 2),
                [("A", "a"), (None, "x"), ("B", "b")],
            ),
            (
                "another voice leads",
                [item("x"), item("no", None, 1.5, leading="B")],
                item("b", "A", 2),
                [("A", "a"), (None, "x no"), ("A", "b")],
            ),
            ("tie", [item("x", None, 1.5)], item("b", "A", 2), [("A", "a x b")]),
            (
                "same voice leads",
                [item("x", None, 1.5, leading="A")],
                item("b", "A", 2),
                [("A", "a x b")],
            ),
            (
                "long silence",
                [item("x")],
                item("b", "A", 6.6),
                [("A", "a"), (None, "x"), ("A", "b")],
            ),
        ):
            with self.subTest(title):
                self.assertEqual(self.lines(item("a", "A", 1), *middle, last), expected)
        self.assertEqual(
            self.lines(item("x"), item("a", "A", 1), item("y")),
            [(None, "x"), ("A", "a"), (None, "y")],
        )
        mark = replace(item("।"), word=Word("c001", "।", None, "punctuation"))
        self.assertEqual(
            self.lines(mark, item("a", "A", 1), mark, item("x"), mark, item("b", "B", 2)),
            [(None, "।"), ("A", "a ।"), (None, "x ।"), ("B", "b")],
        )
        # A pause below the limit keeps one line, even across two windows.
        second = Chunk("c002", Span(60 * RATE, 90 * RATE), "text")
        self.assertEqual(
            self.lines(item("a", "A", 58), item("b", "A", 61, "c002"), chunks=(CHUNK, second)),
            [("A", "a b")],
        )
        self.assertEqual(self.lines(), [])

    def test_marks_need_another_voice_or_a_pause(self):
        def turn(start, end, speaker="A"):
            return Turn(Span(int(start * RATE), int(end * RATE)), speaker)

        items = item("take", "A", 1), item("650"), item("mg", "A", 2.5)
        for title, turns, uncertain in (
            ("one unbroken turn", [turn(0.5, 4)], []),
            ("another voice", [turn(0.5, 4), turn(1.8, 2, "B")], ["650"]),
            ("a pause", [turn(0.5, 1.8), turn(2.2, 4)], ["650"]),
            ("no voice at all", [turn(0.5, 1.5), turn(2.5, 4)], ["650"]),
            ("another voice elsewhere", [turn(0.5, 4), turn(3, 4, "B")], []),
        ):
            with self.subTest(title):
                ((speaker, words, unsure),) = conversation_lines(items, [CHUNK], turns)
                self.assertEqual((speaker, len(words)), ("A", 3))
                self.assertEqual([i.word.text for i in unsure], uncertain)

    def test_leading_voice(self):
        word = Word("c001", "no", Span(0, 100))
        for turns, expected in (
            ([Turn(Span(0, 40), "A"), Turn(Span(50, 80), "B")], "A"),
            ([Turn(Span(0, 40), "A"), Turn(Span(50, 90), "B")], None),
            ([Turn(Span(0, 100), "A"), Turn(Span(0, 100), "B")], None),
            ([], None),
        ):
            with self.subTest(turns=turns):
                (result,) = px.assign_word_speakers([word], Timeline(turns))
                self.assertIsNone(result.speaker_id)
                self.assertEqual(result.leading, expected)

    def test_missing_interval_is_never_bridged(self):
        chunks = (
            Chunk("c001", Span(0, 2 * RATE), "t"),
            Chunk("c003", Span(3 * RATE, 9 * RATE), "t"),
        )
        failed = (FailedWindow("c002", Span(2 * RATE, 3 * RATE), "token_limit"),)
        near = [item("a", "A", 1.4), item("b", "A", 3, "c003")]
        self.assertEqual(self.lines(*near, chunks=chunks), [("A", "a b")])
        self.assertEqual(self.lines(*near, chunks=chunks, failed=failed), [("A", "a"), ("A", "b")])
        uncertain = [
            item("a", "A", 1),
            item("x"),
            item("y", chunk="c003"),
            item("b", "A", 4, "c003"),
        ]
        self.assertEqual(
            self.lines(*uncertain, chunks=chunks, failed=failed),
            [("A", "a"), (None, "x"), (None, "y"), ("A", "b")],
        )


def session(words, chunks, turns, failed=()):
    timeline = Timeline(turns)
    return make_session(
        session_id="s",
        source="test",
        length=100 * RATE,
        fingerprint="f",
        chunks=chunks,
        regions=None,
        timeline=timeline,
        assigned=px.assign_word_speakers(words, timeline),
        flags=[],
        provenance={},
        gap=RATE,
        failed=failed,
    )


class TextTests(unittest.TestCase):
    def test_text_and_ids(self):
        chunks = [
            Chunk("c001", Span(0, 4 * RATE), "any pain no 5 since when"),
            Chunk("c003", Span(65 * RATE, 70 * RATE), "yes"),
        ]
        texts = [
            ("any", 0.5),
            ("pain", 1.0),
            ("no", 1.5),
            ("5", None),
            ("since", 2.0),
            ("when", 2.5),
        ]
        words = [
            Word("c001", t, None, "unsupported_script")
            if s is None
            else Word("c001", t, Span(int(s * RATE), int((s + 0.4) * RATE)))
            for t, s in texts
        ] + [Word("c003", "yes", Span(66 * RATE, 67 * RATE))]
        turns = [
            Turn(Span(0, int(1.45 * RATE)), "A"),
            Turn(Span(int(1.5 * RATE), int(1.7 * RATE)), "B"),
            Turn(Span(2 * RATE, 4 * RATE), "A"),
            Turn(Span(65 * RATE, 70 * RATE), "B"),
        ]
        done = session(words, chunks, turns)
        # Half of "no" was covered, all of it by B. It is not assigned and not hidden.
        self.assertEqual(done["words"][2]["speaker_reason"], "low_coverage")
        self.assertEqual(
            conversation_text(done).splitlines()[1:],
            [
                "[00:00] A: any pain",
                "[00:01] UNKNOWN: no 5",
                "[00:02] A: since when",
                "[01:06] B: yes",
            ],
        )
        ids = [i for line in done["conversation"] for i in line["word_ids"]]
        self.assertEqual(ids, [w["word_id"] for w in done["words"]])
        for line in done["conversation"]:
            for word in done["words"]:
                if word["word_id"] in line["word_ids"]:
                    if word["speaker_id"]:
                        self.assertEqual(word["speaker_id"], line["speaker_id"])
                        self.assertNotIn(word["word_id"], line["uncertain_word_ids"])
        failed = [FailedWindow("c002", Span(5 * RATE, 64 * RATE), "empty_transcript")]
        partial = session(words, chunks, turns, failed)
        text = conversation_text(partial).splitlines()
        self.assertTrue(
            text[0].startswith("INCOMPLETE. Untranscribed intervals: 1. Do not finalize.")
        )
        self.assertEqual(text[4], "[NOT TRANSCRIBED 00:05, empty_transcript]")
        self.assertEqual(text[5], "[01:06] B: yes")
        self.assertEqual(
            {k for k, v in exports(done).items() if v}, {"transcript.txt", "conversation.txt"}
        )
        self.assertEqual(
            {k for k, v in exports(partial).items() if v},
            {"transcript.partial.txt", "conversation.partial.txt"},
        )

    def test_marks_and_missing_speakers(self):
        chunks = [Chunk("c001", Span(0, 4 * RATE), "take 650 mg now ।")]
        words = [
            Word("c001", "take", Span(0, RATE)),
            Word("c001", "650", None, "unsupported_script"),
            Word("c001", "mg", None, "unsupported_script"),
            Word("c001", "now", Span(2 * RATE, 3 * RATE)),
            Word("c001", "।", None, "punctuation"),
        ]
        # Without a break in the speech the dose has no mark. With a short pause it has one.
        whole = session(words, chunks, [Turn(Span(0, 4 * RATE), "A")])
        self.assertEqual(conversation_text(whole).splitlines()[1], "[00:00] A: take 650 mg now ।")
        self.assertEqual(whole["conversation"][0]["uncertain_word_ids"], [])
        self.assertIsNone(whole["words"][1]["speaker_id"])
        turns = [Turn(Span(0, 20000), "A"), Turn(Span(21000, 4 * RATE), "A")]
        shown = session(words, chunks, turns)
        text = "[00:00] A: take [? 650 mg] now ।"
        self.assertEqual(conversation_text(shown).splitlines()[1], text)
        self.assertEqual(shown["conversation"][0]["text"], "take 650 mg now ।")
        self.assertEqual(shown["conversation"][0]["uncertain_word_ids"], ["c001-w002", "c001-w003"])
        # Without any speaker there is no conversation, so nothing is written.
        plain = session(words, chunks, [])
        self.assertEqual(plain["conversation"], [])
        self.assertIsNone(exports(plain)["conversation.txt"])


class Aligner:
    def __init__(self, cfg):
        pass

    def align(self, clip, chunk):
        low = chunk.span.start
        return [
            Word(chunk.id, w, Span(low + i * 1000, low + i * 1000 + 900))
            for i, w in enumerate(chunk.text.split())
        ]

    def diarize(self, audio):
        return Timeline([Turn(Span(0, 2000), "A"), Turn(Span(2000, len(audio)), "B")])


class RunTests(unittest.TestCase):
    def test_saved_verified_and_removed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio, source, out = root / "a.wav", root / "c.json", root / "run"
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((1, 2, RATE, 0, "NONE", ""))
                stream.writeframes(np.full(RATE, 300, "<i2").tobytes())
            source.write_text(json.dumps([dict(chunk_start=0, chunk_end=1, text="one two three")]))
            cfg = px.Settings(device="cpu", alignment="custom_x", diarization="custom_x")
            options = dict(
                registry={"custom_x": Aligner}, registry_revision="1", chunks_path=source
            )
            px.run_pipeline(audio, out, cfg, **options)
            path = out / "conversation.txt"
            good = path.read_text()
            self.assertEqual(good.splitlines()[1:], ["[00:00] A: one two", "[00:00] B: three"])
            read_verified_run(out)
            path.write_text(good.replace("A: one", "B: one"))
            with self.assertRaisesRegex(ValueError, "export mismatch"):
                read_verified_run(out)
            # The same run without speakers must not leave an old conversation behind.
            px.run_pipeline(audio, out, replace(cfg, diarization="none"), resume=True, **options)
            self.assertFalse(path.exists())
            read_verified_run(out)


if __name__ == "__main__":
    unittest.main()
