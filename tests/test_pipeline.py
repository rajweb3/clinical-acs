import json
import unittest
import wave
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from parrotletx import Settings, load_audio, pipeline, run_pipeline
from parrotletx.alignment.router import bounded_gaps
from parrotletx.evaluation import evaluate
from parrotletx.models import verify
from parrotletx.schema import RATE, Span, Timeline, Turn, Word
from parrotletx.storage import digest, locked, read, read_verified_run
from parrotletx.vads.windows import speech_windows


class Deterministic:
    max_batch_size = 2

    def __init__(self, cfg):
        self.cfg = cfg

    def detect(self, audio):
        return [Span(0, RATE // 4), Span(3 * RATE // 4, RATE)] if np.any(audio) else []

    def transcribe_batch(self, clips):
        return {k: "one two" for k in reversed(clips)}

    def align(self, clip, chunk):
        low = chunk.span.start
        return [
            Word(chunk.id, w, Span(low + i * 100, low + (i + 1) * 100))
            for i, w in enumerate(chunk.text.split())
        ]

    def diarize(self, audio):
        assert len(audio) == RATE
        return Timeline([Turn(Span(0, RATE // 2), "A"), Turn(Span(RATE // 2, RATE), "B")])


class Broken(Deterministic):
    def transcribe_batch(self, clips):
        raise RuntimeError("private message never printed")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.audio = self.base / "test.wav"
        self.out = self.base / "out"
        self.write_audio(400)
        self.cfg = Settings(
            device="cpu",
            vad="custom_detector",
            asr="custom_asr",
            alignment="custom_alignment",
            diarization="custom_diarizer",
            padding_ms=0,
            merge_gap_ms=0,
            batch_size=2,
        )
        self.registry = {
            n: Deterministic
            for n in ("custom_detector", "custom_asr", "custom_alignment", "custom_diarizer")
        }

    def write_audio(self, value):
        with wave.open(str(self.audio), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", ""))
            stream.writeframes(np.full(RATE, value, dtype="<i2").tobytes())

    def process(self, **opts):
        return run_pipeline(
            self.audio,
            self.out,
            self.cfg,
            registry=self.registry,
            registry_revision="fixture1",
            **opts,
        )

    def test_end_to_end(self):
        session = self.process()
        self.assertTrue(session["clinician_review_required"])
        self.assertEqual(session["documents"], [])
        self.assertEqual(session["transcript"], "one two one two")
        self.assertEqual(session["summary"]["assigned"], 4)
        self.assertEqual([t["speaker_id"] for t in session["utterances"]], ["A", "B"])
        self.assertEqual(session["words"][2]["start_sample"], 12000)
        self.assertEqual(read(self.out / "state.json")["session_digest"], digest(session))
        self.assertFalse(any(self.out.glob(".worker-*")))
        self.assertFalse((self.out / "session.json").stat().st_mode & 0o077)
        with self.assertRaises(FileExistsError):
            self.process()
        self.cfg = replace(self.cfg, min_margin=0.5)
        again = self.process(resume=True)
        self.assertEqual(again["words"], session["words"])
        self.assertTrue(
            all(x["cached"] for x in read(self.out / "benchmark.json")["stages"].values())
        )
        self.cfg = replace(self.cfg, num_speakers=2)
        self.process(resume=True)
        stages = read(self.out / "benchmark.json")["stages"]
        self.assertFalse(stages["diarization"]["cached"])
        self.assertTrue(stages["alignment"]["cached"])
        self.write_audio(401)
        with self.assertRaisesRegex(ValueError, "different audio"):
            self.process(resume=True)

    def test_silent(self):
        self.write_audio(0)
        self.assertEqual(self.process()["status"], "no_speech")
        self.assertFalse((self.out / "asr.json").exists())

    def test_broken_and_resume(self):
        self.registry["custom_asr"] = Broken
        with self.assertRaisesRegex(RuntimeError, "^asr failed") as error:
            self.process()
        self.assertNotIn("private message", str(error.exception))
        self.assertFalse((self.out / "session.json").exists())
        self.registry["custom_asr"] = Deterministic
        self.process(resume=True)
        self.assertTrue(read(self.out / "benchmark.json")["stages"]["vad"]["cached"])

    def test_stage_revision_is_part_of_every_cache_key(self):
        self.process()

        def cached():
            self.process(resume=True)
            stages = read(self.out / "benchmark.json")["stages"]
            return {name: row["cached"] for name, row in stages.items()}

        self.assertEqual(set(cached().values()), {True})
        with patch.object(pipeline, "STAGE_REVISION", pipeline.STAGE_REVISION + 1):
            self.assertEqual(set(cached().values()), {False})

    def test_replay(self):
        src = self.base / "chunks.json"
        text = "हाँ <is>   <is>. B3"
        src.write_text(json.dumps([dict(chunk_start=0.1, chunk_end=0.9, text=text)]))
        self.cfg = replace(self.cfg, alignment="none", diarization="none")
        s = self.process(chunks_path=src)
        self.assertEqual(s["transcript"], text)
        self.assertEqual([text[slice(*w["char_range"])] for w in s["words"]], text.split())
        self.assertEqual(sum(f.get("marker") == "<is>" for f in s["review_flags"]), 2)
        self.assertTrue(all(w["speaker_id"] is None for w in s["words"]))
        self.assertFalse((self.out / "vad.json").exists())
        self.assertFalse((self.out / "asr.json").exists())

    def test_verified_export(self):
        source = self.base / "source.json"
        source.write_text(json.dumps([dict(chunk_start=0.0, chunk_end=0.7, text="test")]))
        self.cfg = replace(self.cfg, alignment="none", diarization="none")
        saved = self.process(chunks_path=source)
        self.assertEqual(read_verified_run(self.out), saved)
        with locked(self.out), self.assertRaisesRegex(RuntimeError, "in use"):
            read_verified_run(self.out)
        for name, content in (
            ("transcript.txt", "other"),
            ("state.json", "{}"),
            ("session.json", "{}"),
            ("benchmark.json", "{}"),
        ):
            path = self.out / name
            old = path.read_bytes()
            path.write_text(content)
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_verified_run(self.out)
            path.write_bytes(old)

    def test_tamper(self):
        self.write_audio(0)
        self.process()
        path = self.out / "vad.json"
        data = read(path)
        data["data"]["windows"].append({"start": 1, "end": 100})
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Damaged"):
            self.process(resume=True)

    def test_config(self):
        for data in (
            dict(batch_size=True),
            dict(languages=["xx"]),
            dict(languages="en"),
            dict(precision="float16"),
            dict(min_margin=-0.1),
            dict(device="gpu"),
            dict(limit_seconds=31),
        ):
            with self.assertRaises(ValueError):
                Settings(**data)
        with self.assertRaises(ValueError):
            run_pipeline(self.audio, self.out, self.cfg)
        config = self.base / "bad.yaml"
        config.write_text("unknown: true")
        with self.assertRaises(ValueError):
            Settings.load(config)

    def test_permissions(self):
        self.out.mkdir(mode=0o755)
        self.out.chmod(0o755)
        with self.assertRaises(PermissionError):
            self.process()
        self.out.chmod(0o700)
        with locked(self.out):
            with self.assertRaises(RuntimeError):
                self.process()

    def test_reject_invalid_audio(self):
        with self.assertRaises(ValueError):
            load_audio(self.audio, max_seconds=0.5)

    def test_bad_hash(self):
        model = self.base / "en"
        model.mkdir()
        (model / "weights").write_text("ABC")
        with patch(
            "parrotletx.models.LOCK",
            {"en": {"files": {"weights": {"size": 3, "sha256": "0" * 64}}}},
        ):
            with self.assertRaisesRegex(ValueError, "integrity"):
                verify(Settings(models=str(self.base)), "en")

    def test_real_windows(self):
        audio = np.ones(RATE * 57, dtype=np.float32)
        audio[24 * RATE : 24 * RATE + 1600] = 0.0
        windows, cuts = speech_windows(audio, [Span(0, len(audio))], Settings())
        self.assertEqual(cuts[0], 24 * RATE + 800)
        self.assertTrue(all(w.end - w.start <= 28 * RATE for w in windows))
        self.assertEqual(sum(w.end - w.start for w in windows), len(audio))

    def test_bounds(self):
        parts = [
            Word("c", "hi", Span(1, 8)),
            Word("c", "ok", None, "unsupported_script"),
            Word("c", "yes", Span(15, 20)),
        ]
        self.assertEqual(list(bounded_gaps(parts)), [(1, 2, Span(8, 15))])
        self.assertEqual(list(bounded_gaps(parts[1:])), [])

    @unittest.skipUnless(find_spec("scipy"), "optional speaker metrics")
    def test_der(self):
        s = self.process()
        ref = {
            "transcript": s["transcript"],
            "speaker_turns": [
                {**t, "speaker_id": "X" + t["speaker_id"]} for t in s["speaker_turns"]
            ],
            "words": [{**w, "speaker_id": "X" + w["speaker_id"]} for w in s["words"]],
        }
        scores = evaluate(s, ref)
        self.assertEqual(scores["speaker"]["der"], 0)
        self.assertEqual(scores["matched_speaker_accuracy"], 1)
        self.assertEqual(scores["end_absolute_ms_p50_p95"], [0.0, 0.0])
        self.assertEqual(scores["strict_wer"], 0)
        self.assertEqual(evaluate(s, {"transcript": "one two one other"})["strict_wer"], 0.25)
