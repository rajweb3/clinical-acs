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
from parrotletx.evaluation import compare
from parrotletx.models import LOCK
from parrotletx.schema import Chunk, Span, Word
from parrotletx.vads.windows import energy_windows


class EdgeTests(unittest.TestCase):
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
