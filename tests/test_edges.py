import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from parrotletx import Settings
from parrotletx.alignment.multilingual import align_multilingual
from parrotletx.alignment.wav2vec2 import Wav2Vec2Aligner
from parrotletx.asr.native import read_prompt
from parrotletx.evaluation import compare, evaluate
from parrotletx.models import LOCK
from parrotletx.schema import Chunk, Span, Word
from parrotletx.transcribe import parse_chunks
from parrotletx.vads.windows import energy_windows


class EdgeTests(unittest.TestCase):
    def test_replay_declared_audio(self):
        source = {
            "duration_seconds": 1.0,
            "chunks": [{"chunk_start": 0, "chunk_end": 0.65, "text": "speech"}],
        }
        self.assertEqual(parse_chunks(source, 16000)[0].span, Span(0, 10400))
        for changes in (
            {"duration_seconds": 1.4},
            {"audio": {"samples": 15999}},
            {"audio": {"channels": 2}},
            {"audio": {"sample_rate": 8000}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse_chunks({**source, **changes}, 16000)

    def test_replay_conflicting_coordinates(self):
        row = dict(
            start_sample=1600, end_sample=8000, start_seconds=0.1, end_seconds=0.5, text="hi"
        )
        self.assertEqual(parse_chunks([row], 16000)[0].span, Span(1600, 8000))
        for changes in (
            {"end_seconds": 0.51},
            {"start_seconds": False},
            {"chunk_start": 0.1},
            {"end_sample": 8000.1},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse_chunks([{**row, **changes}], 16000)

    def test_bad_unmatched_reference(self):
        prediction = dict(duration_seconds=1, words=[], transcript="")
        for data in (
            dict(start_seconds=0.2),
            dict(end_seconds=0.5),
            dict(start_seconds=0, end_seconds=4),
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "reference word time"):
                evaluate(prediction, dict(transcript="yes", words=[dict(text="yes", **data)]))

    def test_weak_times_are_reported_next_to_coverage(self):
        def word(start, weak):
            return dict(
                text="a", start_sample=start, end_sample=9, speaker_id="A", weak_timing=weak
            )

        rows = [word(1, True), word(2, False), word(3, True), word(None, False), word(5, True)]
        session = dict(transcript="a a a a a", words=rows, duration_seconds=1)
        result = evaluate(session, dict(transcript="a a a a a"))
        self.assertEqual((result["timed_fraction"], result["weak_timing_fraction"]), (0.8, 0.75))
        # Sessions from before 0.4.0 have no such field.
        old = [{k: v for k, v in w.items() if k != "weak_timing"} for w in rows]
        result = evaluate({**session, "words": old}, dict(transcript="a a a a a"))
        self.assertEqual(result["weak_timing_fraction"], 0)

    def test_invisible_characters_are_not_errors(self):
        written, heard = "ಹೋಟೆಲ್\u200cನೊಂದಿಗಲ್ಲ, ನೋವು", "ಹೋಟೆಲ್ನೊಂದಿಗಲ್ಲ ನೋವು"
        self.assertNotEqual(written.replace(",", ""), heard)
        session = dict(transcript=heard, words=[], duration_seconds=1)
        result = evaluate(session, dict(transcript=written))
        self.assertEqual((result["normalized_wer"], result["normalized_cer"]), (0, 0))
        self.assertEqual(result["strict_wer"], 0.5)
        result = evaluate({**session, "transcript": "ಹೋಟೆಲ್ ನೋವು"}, dict(transcript=written))
        self.assertEqual(result["normalized_wer"], 0.5)

    def test_language_retry(self):
        class Local:
            def __init__(self, lang):
                self.lang = lang

            def align(self, audio, chunk):
                if self.lang == "en":
                    assert chunk.span == Span(15, 30)
                    return [Word("a", "y", Span(17, 20))]
                return [
                    Word("a", "न", Span(10, 15)),
                    Word("a", "y", None, "unsupported_script"),
                    Word("a", "न", Span(30, 39)),
                ]

        with TemporaryDirectory() as tmp:
            paths = {k: Path(tmp) / k for k in ("hi", "en")}
            for k, v in (("en", {"y": 1, "e": 2, "s": 3}), ("hi", {"न": 1})):
                paths[k].mkdir()
                (paths[k] / "vocab.json").write_text(json.dumps(v))
            windows = [Chunk("a", Span(10, 40), "न y न")]

            out = align_multilingual(np.zeros(45), windows, paths, Local)
            self.assertEqual(out[1].span, Span(17, 20))

    def test_frame_geometry(self):
        class Model:
            config = SimpleNamespace(
                pad_token_id=2, inputs_to_logits_ratio=2, conv_kernel=[4], conv_stride=[2]
            )

            def eval(self):
                return self

        tok = SimpleNamespace(get_vocab=lambda: {"A": 0, "|": 1}, word_delimiter_token="|")
        aligner = Wav2Vec2Aligner(SimpleNamespace(tokenizer=tok), Model(), min_score=0.8)
        scores = np.log([[0.01, 0.01, 0.98], [0.98, 0.01, 0.01], [0.01, 0.01, 0.98]])
        item = aligner.decode(scores, Chunk("x", Span(50, 58), "A"))[0]
        self.assertEqual(item.span, Span(53, 55))

    def test_tampered_prompt(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "modelling_speech-llm.py").write_text("raise SystemExit()")
            with self.assertRaises(ValueError):
                read_prompt(p)
        self.assertEqual(len(LOCK["parrotlet"]["revision"]), 40)

    def test_compare(self):
        base = {
            "audio": {"sha256": "x"},
            "chunks": [],
            "transcript": "B3",
            "summary": {"timed": 0, "assigned": 0},
        }
        r = compare(base, {**base, "transcript": "B6"})
        self.assertTrue(r["numeric_tokens_changed"])
        with self.assertRaises(ValueError):
            compare(base, {**base, "audio": {"sha256": "y"}})

    def test_duplicate_settings(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.yaml"
            p.write_text("device: cuda\ndevice: cpu")
            with self.assertRaises(ValueError):
                Settings.load(p)

    def test_control(self):
        spans = energy_windows(np.ones(93 * 16000))
        self.assertEqual(sum(w.end - w.start for w in spans), 93 * 16000)
        self.assertTrue(all(w.end - w.start <= 30 * 16000 for w in spans))

    @unittest.skipUnless(importlib.util.find_spec("silero_vad"), "optional VAD")
    def test_real_vad_silence(self):
        from parrotletx.providers import vad

        self.assertEqual(vad(Settings()).detect(np.zeros(16000, dtype="float32")), [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_community_output(self):
        from parrotletx import PyannoteDiarizer

        class Annotation:
            def itertracks(self, yield_label):
                yield SimpleNamespace(start=0.0, end=0.5), 0, "A"

        def pipeline(inputs, num_speakers):
            assert num_speakers == 2 and inputs["waveform"].shape == (1, 16000)
            return SimpleNamespace(
                speaker_diarization=Annotation(), exclusive_speaker_diarization=Annotation()
            )

        timeline = PyannoteDiarizer(pipeline, 2).diarize(np.zeros(16000))
        self.assertEqual(timeline.regular, timeline.exclusive)
        self.assertEqual(timeline.regular[0].span, Span(0, 8000))
