"""The public API must also be testable offline without the model extras."""

import importlib.util
import io
import json
import subprocess
import sys
import unittest
import wave
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

import numpy as np

import parrotletx as px
from parrotletx.asr import api
from parrotletx.schema import RATE, Span, Word


class Speech:
    def detect(self, samples):
        if not np.any(samples):
            return []
        return [Span(0, RATE // 4), Span(3 * RATE // 4, RATE)]


class Decoder:
    max_batch_size = 2

    def __init__(self):
        self.calls = []

    def transcribe_batch(self, clips):
        self.calls.append(len(clips))
        responses = {"c001": "हाँ <is>", "c002": "OK."}
        return {k: responses[k] for k in reversed(clips)}


class PublicASR(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "test.wav"
        with wave.open(str(self.path), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", ""))
            f.writeframes(np.full(RATE, 1234, dtype="<i2").tobytes())
        self.audio = px.load_audio(self.path)
        self.cfg = px.Settings(
            device="cpu", padding_ms=0, merge_gap_ms=0, alignment="none", diarization="none"
        )
        self.decoder = Decoder()
        self.asr_factory = Mock(return_value=self.decoder)
        self.vad_factory = Mock(return_value=Speech())
        self.verify = Mock()
        for mock in (
            patch.dict(api.DEFAULTS, parrotlet=self.asr_factory, silero=self.vad_factory),
            patch.object(api, "verify", self.verify),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def load(self, **kwargs):
        return px.load_model(self.root, config=self.cfg, **kwargs)

    def test_proposed_api_and_reuse(self):
        progress = []
        with px.load_model(
            "ekacare/parrotlet-a-2.5-pro",
            device="cpu",
            compute_type="bfloat16",
            vad_method="silero",
            config=self.cfg,
            asr_dir=self.root,
        ) as model:
            self.assertIsInstance(model, px.ASRPipeline)
            first = model.transcribe(self.path, batch_size=2, progress_callback=progress.append)
            self.assertEqual(progress, [1.0])
            progress.clear()
            second = model.transcribe(self.audio, progress_callback=progress.append)
            self.assertEqual(progress, [0.5, 1.0])
            self.assertEqual(self.decoder.calls, [2, 1, 1])
            self.assertEqual(first["text"], "हाँ <is> OK.")
            self.assertEqual(first["segments"], second["segments"])
            self.assertEqual(
                [(s["start"], s["end"]) for s in first["segments"]], [(0, 0.25), (0.75, 1)]
            )
            self.assertEqual(first["audio"], second["audio"])
            self.assertIsNone(first["language"])
            self.assertEqual(model.settings.precision, "bfloat16")
            self.assertEqual(json.loads(json.dumps(first)), first)
            self.assertEqual(list(self.root.iterdir()), [self.path])
        self.asr_factory.assert_called_once()
        self.vad_factory.assert_called_once()
        self.verify.assert_called_once()
        model.close()
        self.assertTrue(model.closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.transcribe(self.audio)

    def test_config_precedence_and_directory(self):
        folder = self.root / "parrotlet"
        folder.mkdir()
        conf = self.root / "config.yaml"
        conf.write_text("device: cuda\nmodels: .\nprecision: float32\nbatch_size: 2\n")
        with px.load_model(config=conf, device="cpu", batch_size=1, vad_method="energy") as m:
            self.assertEqual(m.settings.asr_dir, str(folder.resolve()))
            self.assertEqual(m.settings.precision, "float32")
            self.assertEqual(m.settings.batch_size, 1)
            self.assertEqual(len(m.transcribe(self.audio)["segments"]), 1)
            self.vad_factory.assert_not_called()

    def test_fail_before_factory(self):
        for options in (
            {"compute_type": "float16"},
            {"batch_size": False},
            {"vad_method": "custom_test"},
            {"asr_dir": "elsewhere"},
            {"language_detection": "yes"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.load(**options)
        with self.assertRaises(FileNotFoundError):
            px.load_model(models=self.root)
        with self.assertRaises(ValueError):
            px.load_model("unsupported/repository")
        self.verify.side_effect = ValueError("wrong digest")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.load()
        self.asr_factory.assert_not_called()
        self.vad_factory.assert_not_called()

    def test_input_contract(self):
        with self.load() as m:
            for x in (
                np.array([], float),
                np.zeros((2, RATE)),
                np.array([np.inf]),
                np.array([np.nan]),
                np.zeros(RATE, dtype="int16"),
                [0.3],
            ):
                with self.assertRaises((TypeError, ValueError)):
                    m.transcribe(x)
            for n in (False, 0, -1, 1.5, 3):
                with self.assertRaises(ValueError):
                    m.transcribe(self.audio, batch_size=n)
            with self.assertRaises(TypeError):
                m.transcribe(self.audio, progress_callback="bad")
            self.assertEqual(self.decoder.calls, [])
            m.transcribe(self.audio[::-1].astype("float64"))

    def test_failure_policy_without_storage(self):
        self.decoder.transcribe_batch = lambda clips: {
            k: "" if k == "c001" else "OK." for k in clips
        }
        before = sorted(self.root.iterdir())
        with self.load() as m, self.assertRaisesRegex(ValueError, "c001: Missing transcript"):
            m.transcribe(self.audio)
        self.cfg = replace(self.cfg, failure_policy="partial")
        with self.load(language_detection=False) as m:
            result = m.transcribe(self.audio, batch_size=2)
        self.assertEqual(result["status"], "partial")
        self.assertEqual([s["chunk_id"] for s in result["segments"]], ["c002"])
        self.assertEqual(
            result["failed_intervals"],
            [
                dict(
                    chunk_id="c001",
                    start=0.0,
                    end=0.25,
                    start_sample=0,
                    end_sample=4000,
                    reason="empty_transcript",
                )
            ],
        )
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(sorted(self.root.iterdir()), before)
        # The gap survives the hand-off, and the default policy refuses it.
        strict = px.Settings(device="cpu", alignment="none", diarization="none")
        with self.assertRaisesRegex(ValueError, "failed intervals"):
            px.run_pipeline(self.path, self.root / "strict", strict, transcription=result)
        session = px.run_pipeline(self.path, self.root / "gap", self.cfg, transcription=result)
        self.assertEqual(session["status"], "incomplete")
        self.assertEqual(session["failed_intervals"][0]["end_seconds"], 0.25)
        self.assertEqual(session["provenance"]["asr"]["failure_policy"], "partial")
        for change in ({"status": "transcribed"}, {"failed_intervals": []}, {"segments": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                px.run_pipeline(
                    self.path,
                    self.root / str(change)[2:8],
                    self.cfg,
                    transcription={**result, **change},
                )

    def test_handoff_keeps_recognition_settings(self):
        with self.load(compute_type="float32", vad_method="energy", batch_size=2) as m:
            self.decoder.transcribe_batch = lambda clips: dict.fromkeys(clips, "OK.")
            result = m.transcribe(self.audio)
        session = px.run_pipeline(self.path, self.root / "out", self.cfg, transcription=result)
        asr = session["provenance"]["asr"]
        self.assertEqual(asr["origin"], "transcription")
        self.assertEqual(
            (asr["compute_type"], asr["vad_method"], asr["batch_size"]), ("float32", "energy", 2)
        )
        self.assertIsNone(asr["window_settings"])
        self.assertIn("vad", session["provenance"]["settings_not_applied"])

    def test_memory_limits_apply_only_when_configured(self):
        from parrotletx import resources

        with patch.object(resources, "host_free", return_value=2 * resources.GIB):
            self.load().close()
            self.cfg = replace(self.cfg, asr_min_free_ram_gib=10)
            self.verify.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "2.0 GiB host memory free"):
                self.load()
            self.verify.assert_not_called()

    def test_no_speech_roundtrip(self):
        with self.load() as m:
            self.audio.fill(0)
            result = m.transcribe(self.audio)
            self.assertEqual(result["status"], "no_speech")
            self.assertEqual(result["segments"], [])
            self.assertEqual(self.decoder.calls, [])
            self.assertIsNone(m.detect_language(self.audio))
        with wave.open(str(self.path), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", ""))
            f.writeframes(bytes(2 * RATE))
        session = px.run_pipeline(self.path, self.root / "silent", self.cfg, transcription=result)
        self.assertEqual(session["status"], "no_speech")

    def test_replay_and_align(self):
        with self.load() as model:
            result = model.transcribe(self.audio, batch_size=2)
        source = self.root / "asr.json"
        source.write_text(json.dumps(result))
        records = px.load_chunks(source, len(self.audio))
        aligner = Mock()
        aligner.align.side_effect = lambda clip, c: [
            Word(c.id, t, None, "unresolved") for t in c.text.split()
        ]
        for form in (result, result["segments"], records):
            self.assertEqual(
                [w.text for w in px.align(self.audio, form, aligner)], result["text"].split()
            )
        for i, args in enumerate([{"transcription": result}, {"chunks_path": source}]):
            session = px.run_pipeline(self.path, self.root / str(i), self.cfg, **args)
            self.assertEqual(session["source"], "replay")
            self.assertEqual(session["transcript"], result["text"])
            self.assertFalse((self.root / str(i) / "asr.json").exists())
            self.assertEqual(session["provenance"]["original_revision"], result["revision"])
        self.assertEqual(self.decoder.calls, [2])

    def test_replay_rejects_mismatch(self):
        with self.load() as model:
            result = model.transcribe(self.audio)
        badclock = json.loads(json.dumps(result))
        badclock["segments"][0]["start"] = 0.12
        for i, bad in enumerate(
            [
                badclock,
                {**result, "audio": {**result["audio"], "sha256": "bad"}},
                {**result, "text": "modified"},
                {**result, "status": "no_speech"},
            ]
        ):
            with self.subTest(i=i), self.assertRaises(ValueError):
                px.run_pipeline(self.path, self.root / str(i), self.cfg, transcription=bad)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            px.align(-self.audio, result, Mock())
        with self.assertRaises(ValueError):
            px.run_pipeline(
                self.path, self.root / "ambiguous", self.cfg, transcription=result, chunks_path="x"
            )

    def test_language_metadata(self):
        with patch.object(api, "VoxLingua") as lid, self.load(language_detection=True) as m:
            lid.return_value.predict.side_effect = [
                ("hi", 0.9),
                ("en", 0.91),
                ("kn", 0.7),
                ("kn", 0.8),
            ]
            result = m.transcribe(self.audio)
            self.assertEqual(result["languages"], ["hi", "en"])
            self.assertIsNone(result["language"])
            self.assertEqual(result["segments"][1]["language_score"], 0.91)
            self.assertEqual(m.detect_language(self.audio), "kn")
            self.assertEqual(self.decoder.calls, [1, 1])
            lid.assert_called_once()

    def test_detector_is_opt_in(self):
        with patch.object(api, "VoxLingua") as lid, self.load() as model:
            result = model.transcribe(self.audio)
            self.assertIsNone(result["segments"][0]["language"])
            lid.assert_not_called()
            lid.return_value.predict.side_effect = [("hi", 0.8), (None, 0.3)]
            self.assertIsNone(model.detect_language(self.audio))
            self.assertEqual(model.transcribe(self.audio)["languages"], [])

    def test_exclusive_and_exception_recovery(self):
        with self.load() as m:
            with self.assertRaisesRegex(RuntimeError, "busy"):
                m.transcribe(self.audio, progress_callback=lambda _: m.close())
            self.assertEqual(m.transcribe(self.audio)["status"], "transcribed")

    def test_lazy_import(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, parrotletx; assert not {'torch','transformers','speechbrain','silero_vad'}.intersection(sys.modules)",
            ],
            check=True,
        )


class ExampleTests(unittest.TestCase):
    """The standalone example must not report success for a recording with missing text."""

    def run_example(self, *statuses):
        path = Path(__file__).resolve().parents[1] / "examples/reuse_model.py"
        spec = importlib.util.spec_from_file_location("reuse_model", path)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        results = [
            dict(
                status=status,
                duration_seconds=1.0,
                segments=[],
                failed_intervals=[{}] * (status == "partial"),
                text="",
                review_flags=[],
                provenance=dict(oom_retries=[]),
            )
            for status in statuses
        ]
        model = MagicMock()
        model.__enter__.return_value.transcribe.side_effect = results
        output = io.StringIO()
        code = 0
        with (
            patch.object(example.px, "load_model", return_value=model),
            patch.object(sys, "argv", ["reuse_model.py", *["a.wav"] * len(statuses)]),
            redirect_stdout(output),
        ):
            try:
                example.main()
            except SystemExit as stop:
                code = stop.code
        return code, len(output.getvalue().splitlines())

    def test_exit_status(self):
        self.assertEqual(self.run_example("transcribed", "no_speech"), (0, 3))
        # The queue continues after an incomplete recording and reports it at the end.
        self.assertEqual(self.run_example("partial", "transcribed"), (3, 3))
