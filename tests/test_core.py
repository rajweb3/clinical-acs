import json
import tempfile
import unittest
import wave
from itertools import product
from pathlib import Path

import numpy as np

import parrotletx as px
from parrotletx.alignment import token_frames
from parrotletx.batching import transcribe_windows
from parrotletx.schema import RATE, Chunk, Span, Timeline, Turn, Word


class TestPipeline(unittest.TestCase):
    def test_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "a.wav")
            with wave.open(str(path), "wb") as w:
                w.setparams((2, 2, 8000, 0, "NONE", ""))
                w.writeframes(bytes(8000 * 4))
            self.assertEqual(len(px.load_audio(path)), RATE)

    def test_silence(self):
        self.assertEqual(px.merge_chunks([], RATE), [])

    def test_long_and_duplicate(self):
        windows = px.merge_chunks([Span(0, 60 * RATE), Span(2, 5)], 60 * RATE)
        self.assertEqual(sum(x.end - x.start for x in windows), 60 * RATE)
        self.assertTrue(all(x.end - x.start <= 28 * RATE for x in windows))

    def test_gap(self):
        self.assertEqual(
            px.merge_chunks(
                [Span(1, 7), Span(10, 16), Span(51, 55)], 60, limit=20, padding=1, gap=5
            ),
            [Span(0, 17), Span(50, 56)],
        )

    def test_chunk_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp, "record.json")
            for data in (
                [dict(chunk_start=1, chunk_end=2, text="हाँ")],
                dict(chunks=[dict(start_seconds=1, end_seconds=2, text="हाँ")]),
            ):
                f.write_text(json.dumps(data))
                self.assertEqual(px.load_chunks(f, 2 * RATE)[0].span, Span(RATE, 2 * RATE))
                with self.assertRaises(ValueError):
                    px.load_chunks(f, RATE)

    def test_real_batch_contract(self):
        class Batch:
            max_batch_size = 2

            def transcribe_batch(self, clips):
                return {key: str(value[0]) for key, value in reversed(list(clips.items()))}

        spans = [Span(0, 1), Span(1, 2), Span(2, 3)]
        chunks = transcribe_windows([1, 2, 3], spans, Batch(), 2)
        self.assertEqual([c.text for c in chunks], ["1", "2", "3"])
        with self.assertRaises(ValueError):
            transcribe_windows([1, 2, 3], spans, px.ParrotletASR(None), 2)

    def test_singleton(self):
        class ASR:
            def transcribe(self, audio, rate):
                assert rate == RATE
                return "hello"

        class VAD:
            def detect(self, audio):
                return [Span(0, RATE)]

        result = px.transcribe(np.zeros(RATE), VAD(), px.ParrotletASR(ASR()))
        self.assertEqual(result[0].text, "hello")

    def test_repeated(self):
        self.assertIsNone(token_frames(np.zeros((2, 2)), [0, 0], 1))
        self.assertEqual(token_frames(np.zeros((3, 2)), [0, 0], 1), [(0, 1), (2, 3)])

    def test_ctc_exhaustive(self):
        # Compare against all 3^5 possible CTC paths on small synthetic scores.
        scores = np.random.default_rng(9).normal(size=(5, 3))
        for target in ([0], [1, 1], [0, 1, 0], [1, 0, 0]):
            best, expected = -np.inf, None
            for seq in product(range(3), repeat=5):
                collapsed = [v for i, v in enumerate(seq) if v != 2 and (i == 0 or v != seq[i - 1])]
                if collapsed != target:
                    continue
                score = scores[range(5), seq].sum()
                if score > best:
                    best, expected = score, list(seq)
            actual = [2] * 5
            for label, (lo, hi) in zip(target, token_frames(scores, target, 2)):
                actual[lo:hi] = [label] * (hi - lo)
            self.assertEqual(actual, expected)

    def test_no_unsupported_guesses(self):
        chunk = Chunk("c001", Span(0, 100), "हाँ <is> Vitamin B3")
        output = px.align(np.zeros(100), [chunk], px.AlignmentRouter([]))
        self.assertEqual([w.text for w in output], chunk.text.split())
        self.assertTrue(all(w.span is None for w in output))
        self.assertEqual(output[1].status, "marker")

    def test_turns(self):
        words = [
            Word("c001", "a", Span(0, 10)),
            Word("c001", "b", Span(10, 20)),
            Word("c001", "c", None, "unsupported"),
        ]
        turns = [Turn(Span(0, 10), "A"), Turn(Span(10, 20), "B")]
        result = px.assign_word_speakers(words, Timeline(turns))
        self.assertEqual([a.speaker_id for a in result], ["A", "B", None])
        self.assertEqual(len(px.group_turns(result)), 3)

    def test_overlap(self):
        word = Word("c", "ok", Span(3, 8))
        turns = [Turn(Span(0, 10), "A"), Turn(Span(4, 6), "B")]
        result = px.assign_word_speakers([word], Timeline(turns, turns[:1]))[0]
        self.assertTrue(result.overlap)
        self.assertIsNone(result.speaker_id)

    def test_duplicate_coverage(self):
        t = Turn(Span(0, 4), "A")
        a = px.assign_word_speakers([Word("c", "hi", Span(0, 10))], Timeline([t, t]))[0]
        self.assertEqual(a.coverage, 0.4)
        self.assertIsNone(a.speaker_id)

    def test_tie(self):
        turns = [Turn(Span(0, 5), "A"), Turn(Span(5, 10), "B")]
        a = px.assign_word_speakers(
            [Word("c", "hi", Span(0, 10))], Timeline(turns), min_coverage=0.4, min_margin=0
        )[0]
        self.assertIsNone(a.speaker_id)

    def test_vocabulary_guard(self):
        class Tokenizer:
            word_delimiter_token = "|"

            def get_vocab(self):
                return {"A": 1, "|": 2, "B": 3}

        class Model:
            config = type("Config", (), {"pad_token_id": 0, "inputs_to_logits_ratio": 320})

            def eval(self):
                return self

        proc = type("Processor", (), {"tokenizer": Tokenizer()})
        aligner = px.Wav2Vec2Aligner(proc, Model(), min_score=0.5)
        self.assertEqual(aligner.encode("a b."), ([1, 2, 3], [(0, 1), (2, 3)]))
        self.assertIsNone(aligner.encode("A B3"))
        self.assertIsNone(aligner.encode("B दवा"))
        self.assertIsNone(aligner.encode("ಮತ್ತು"))

    def test_clock_guard(self):
        class Wrong:
            def align(self, clip, chunk):
                return [Word(chunk.id, chunk.text, Span(0, 3))]

        with self.assertRaises(ValueError):
            px.align(np.zeros(20), [Chunk("c", Span(10, 20), "ok")], Wrong())

    def test_order_guard(self):
        class Broken:
            max_batch_size = 1

            def transcribe_batch(self, clips):
                return {"wrong": "example"}

        with self.assertRaises(ValueError):
            transcribe_windows([1], [Span(0, 1)], Broken())

    def test_window_properties(self):
        rng = np.random.default_rng(1)
        for _ in range(100):
            regions = [Span(int(i), int(i + n)) for i, n in rng.integers(1, 100, (15, 2))]
            windows = px.merge_chunks(regions, 200, limit=25, target=19, gap=5, padding=1)
            self.assertTrue(all(a.end <= b.start for a, b in zip(windows, windows[1:])))
            self.assertTrue(all(s.end - s.start <= 25 and s.end <= 200 for s in windows))
            covered = {i for w in windows for i in range(w.start, w.end)}
            self.assertTrue(all(i in covered for r in regions for i in range(r.start, r.end)))

    def test_nested_speakers(self):
        turns = [Turn(Span(0, 80), "a"), Turn(Span(5, 7), "b"), Turn(Span(9, 18), "c")]
        output = px.assign_word_speakers([Word("c", "hello", Span(50, 70))], Timeline(turns))
        self.assertEqual(output[0].speaker_id, "a")
