"""A voice far below the loudest one still reaches the recognizer, and the reviewer sees it."""

import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

import parrotletx as px
from parrotletx.asr.api import ASRPipeline
from parrotletx.batching import quiet_flags
from parrotletx.schema import RATE, Span, Timeline, Turn, Word
from parrotletx.storage import read
from parrotletx.vads.windows import plan_windows, quiet_voices


class Relative:
    """Like a real detector, it misses a voice far below the loudest sound it hears.

    It also ignores anything shorter than a quarter of a second.
    """

    def __init__(self, cfg=None):
        self.calls = 0
        self.loudest = []

    def detect(self, audio):
        self.calls += 1
        self.loudest.append(float(np.abs(audio).max(initial=0)))
        size = RATE // 10
        blocks = np.abs(audio[: len(audio) // size * size]).reshape(-1, size).max(axis=1)
        active = blocks > max(1e-5, blocks.max(initial=0) * 0.05)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], active.astype(int), [0]))))
        pairs = [(int(a) * size, int(b) * size) for a, b in zip(edges[::2], edges[1::2])]
        return [Span(a, b) for a, b in pairs if b - a > RATE // 4]


def recording(length, *voices, noise=0.0):
    """Tones at (start, end, volume) seconds."""
    audio = np.random.default_rng(1).normal(0, 1, length * RATE).astype("float32") * noise
    for start, end, volume in voices:
        part = slice(int(start * RATE), int(end * RATE))
        audio[part] += volume * np.sin(np.arange(part.stop - part.start) / 5).astype("float32")
    return audio


OFF = px.Settings(padding_ms=0)
ON = replace(OFF, quiet_speech=True)


class PlanTests(unittest.TestCase):
    def seconds(self, spans):
        return [(s.start / RATE, s.end / RATE) for s in spans]

    def test_quiet_voice_is_found_and_reported(self):
        audio = recording(30, (2, 6, 0.5), (14, 20, 0.006), (24, 26, 0.5))
        plan = plan_windows(audio, OFF, Relative())
        self.assertEqual(self.seconds(plan.windows), [(2, 6), (24, 26)])
        self.assertEqual(plan.quiet, [])
        plan = plan_windows(audio, ON, Relative())
        self.assertEqual(self.seconds(plan.windows), [(2, 6), (14, 20), (24, 26)])
        self.assertEqual(self.seconds(plan.quiet), [(14, 20)])
        self.assertEqual(plan.regions, sorted(plan.regions))
        self.assertEqual(
            quiet_flags(plan.windows, plan.quiet),
            [
                dict(
                    chunk_id="c002",
                    issue="quiet_speech",
                    start_sample=14 * RATE,
                    end_sample=20 * RATE,
                )
            ],
        )

    def test_nothing_changes_when_nothing_was_missed(self):
        for title, audio in (
            ("normal voices", recording(20, (2, 6, 0.5), (9, 12, 0.3))),
            ("pause inside a window", recording(12, (1, 4, 0.5), (4.5, 5, 0.006), (5, 8, 0.5))),
            ("silence", np.zeros(20 * RATE, "float32")),
            ("sound below the floor", recording(20, (2, 6, 0.05), (12, 16, 0.0006))),
            ("a voice from outside", recording(20, (2, 6, 0.5), (12, 16, 0.004))),
        ):
            with self.subTest(title):
                before = plan_windows(audio, OFF, Relative())
                self.assertEqual(plan_windows(audio, ON, Relative()), before)
        # Without missed speech, the whole recording is heard once and each stretch once more.
        detector = Relative()
        plan_windows(recording(20, (4, 6, 0.5)), ON, detector)
        self.assertEqual(detector.calls, 1)

    def test_recording_edges_and_loud_noise(self):
        audio = recording(80, (0, 3, 0.006), (10, 12, 0.5), (74, 80, 0.006), (40, 40.4, 0.4))
        plan = plan_windows(audio, ON, Relative())
        # The knock at 40 s is in another part of the long stretch, so it hides nothing.
        self.assertEqual(self.seconds(plan.quiet), [(0, 3), (74, 80)])
        # A recording in which everybody is quiet must not end as "no speech".
        quiet = recording(10, (2, 5, 0.004), noise=0.00001)
        self.assertEqual(self.seconds(plan_windows(quiet, ON, Relative()).windows), [(2, 5)])

    def test_one_shout_does_not_hide_a_quiet_voice(self):
        audio = recording(60, (2, 6, 0.05), (12, 16, 0.9), (22, 26, 0.05), (40, 44, 0.0015))
        plan = plan_windows(audio, ON, Relative())
        self.assertEqual(self.seconds(plan.quiet), [(40, 44)])

    def test_moved_boundary_is_checked_again(self):
        # The reply at 21 s is safe inside the first window. The voice found at 6 s moves that
        # window forward, so the reply falls between two windows and needs a second look.
        voices = (6, 9, 0.006), (10, 20, 0.5), (21, 23, 0.006), (24, 36, 0.5)
        audio = recording(40, *voices)
        cfg = replace(ON, merge_gap_ms=5000)
        before = plan_windows(audio, replace(cfg, quiet_speech=False), Relative())
        self.assertEqual(self.seconds(before.windows), [(10, 36)])
        plan = plan_windows(audio, cfg, Relative())
        self.assertEqual(self.seconds(plan.quiet), [(6, 9), (21, 23)])
        for start, end, _ in voices:
            with self.subTest(start=start):
                self.assertTrue(
                    any(w.start <= start * RATE and end * RATE <= w.end for w in plan.windows)
                )
        self.assertTrue(all(a.end <= b.start for a, b in zip(plan.windows, plan.windows[1:])))

    def test_the_audio_is_not_changed(self):
        audio = recording(12, (1, 3, 0.5), (6, 9, 0.006))
        before = audio.copy()
        found = quiet_voices(audio, [Span(RATE, 3 * RATE)], Relative())
        self.assertEqual(self.seconds(found), [(6, 9)])
        self.assertTrue(np.array_equal(audio, before))

    def test_short_reply_in_a_long_silence(self):
        # Measured over the whole silence, half a second of speech would not even count as sound.
        # Some of these replies lie across the end of a piece and need the overlapping one.
        for start in (0.2, 2.8, 6.3, 8.7, 10.0, 11.8, 18.9):
            with self.subTest(start=start):
                audio = recording(30, (start, start + 0.5, 0.006), (24, 28, 0.5), noise=0.00002)
                plan = plan_windows(audio, ON, Relative())
                self.assertEqual(len(plan.quiet), 1)
                self.assertAlmostEqual(plan.quiet[0].start / RATE, start, delta=0.11)
                self.assertAlmostEqual(plan.quiet[0].end / RATE, start + 0.5, delta=0.11)
                self.assertEqual(plan.tentative, ["c001"])

    def test_amplification_is_limited(self):
        detector = Relative()
        faint = recording(10, (2, 8, 0.001))
        quiet_voices(faint, [], detector)
        self.assertTrue(detector.loudest)
        self.assertAlmostEqual(max(detector.loudest), 0.1, delta=0.001)
        detector = Relative()
        quiet_voices(recording(10, (2, 8, 0.02), (5, 5.02, 0.9)), [], detector)
        self.assertEqual(max(detector.loudest), 1)

    def test_every_voice_has_its_own_flag(self):
        windows = [Span(0, 100), Span(100, 200), Span(300, 400)]
        quiet = [Span(80, 130), Span(150, 160)]
        rows = [
            (f["chunk_id"], f["start_sample"], f["end_sample"]) for f in quiet_flags(windows, quiet)
        ]
        self.assertEqual(rows, [("c001", 80, 100), ("c002", 100, 130), ("c002", 150, 160)])
        issues = [f["issue"] for f in quiet_flags(windows, quiet, ["c002"])]
        self.assertEqual(issues, ["quiet_speech"] + ["quiet_sound_without_text"] * 2)


class Deaf(Relative):
    """Hears nothing in a quiet recording until it is amplified."""

    def detect(self, audio):
        return super().detect(audio) if np.abs(audio).max() > 0.02 else []


class Volume:
    """Recognizer that writes how loud the audio was, to prove that it gets the original."""

    max_batch_size = 1
    quiet = "quiet reply"

    def __init__(self, cfg=None):
        pass

    def transcribe_batch(self, clips):
        return {k: "loud" if np.abs(v).max() > 0.1 else self.quiet for k, v in clips.items()}

    def align(self, clip, chunk):
        low = chunk.span.start
        return [
            Word(chunk.id, w, Span(low + i * 2000, low + i * 2000 + 1500))
            for i, w in enumerate(chunk.text.split())
        ]

    def diarize(self, audio):
        return Timeline(
            [Turn(Span(0, len(audio) // 2), "A"), Turn(Span(len(audio) // 2, len(audio)), "B")]
        )


class Silent(Volume):
    """Recognizer that hears no words in a quiet sound, for example in a cough."""

    quiet = " "


class Nothing(Volume):
    def transcribe_batch(self, clips):
        return dict.fromkeys(clips, "")


def save(path, sound):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", ""))
        stream.writeframes((sound * 32767).astype("<i2").tobytes())


class RunTests(unittest.TestCase):
    CFG = replace(
        OFF,
        device="cpu",
        vad="custom_vad",
        asr="custom_asr",
        alignment="none",
        diarization="none",
    )

    def test_run_flags_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio, out = Path(tmp, "a.wav"), Path(tmp, "run")
            save(audio, recording(20, (2, 6, 0.5), (12, 16, 0.006)))
            cfg = self.CFG
            options = dict(
                registry={"custom_vad": Relative, "custom_asr": Volume}, registry_revision="1"
            )
            session = px.run_pipeline(audio, out, cfg, **options)
            self.assertEqual(session["transcript"], "loud")
            self.assertFalse(session["provenance"]["asr"]["window_settings"]["quiet_speech"])
            cfg = replace(cfg, quiet_speech=True)
            session = px.run_pipeline(audio, out, cfg, resume=True, **options)
            self.assertFalse(read(out / "benchmark.json")["stages"]["vad"]["cached"])
            self.assertEqual([c["text"] for c in session["chunks"]], ["loud", "quiet reply"])
            flags = [f for f in session["review_flags"] if f["issue"] == "quiet_speech"]
            self.assertEqual([f["chunk_id"] for f in flags], ["c002"])
            self.assertEqual([r["recovered"] for r in session["speech_regions"]], [False, True])
            self.assertEqual(session["summary"]["quiet_voice_seconds"], 4)
            again = px.run_pipeline(audio, out, cfg, resume=True, **options)
            self.assertTrue(read(out / "benchmark.json")["stages"]["vad"]["cached"])
            self.assertEqual(again["review_flags"], session["review_flags"])

    def test_reader_sees_the_quiet_voice_also_after_a_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp, "a.wav")
            save(audio, recording(20, (2, 6, 0.5), (12, 16, 0.006)))
            names = ("custom_vad", "custom_asr", "custom_words", "custom_voices")
            options = dict(
                registry=dict.fromkeys(names, Volume) | {"custom_vad": Relative},
                registry_revision="1",
            )
            cfg = replace(self.CFG, quiet_speech=True, alignment=names[2], diarization=names[3])
            first = px.run_pipeline(audio, Path(tmp, "one"), cfg, **options)
            lines = Path(tmp, "one/conversation.txt").read_text().splitlines()[1:]
            self.assertEqual(lines, ["[00:02] A: loud", "[00:12] B (quiet voice): quiet reply"])
            self.assertEqual([x["quiet_voice"] for x in first["conversation"]], [False, True])
            source = Path(tmp, "one/session.json")
            again = px.run_pipeline(audio, Path(tmp, "two"), cfg, chunks_path=source, **options)
            self.assertEqual(again["conversation"], first["conversation"])
            self.assertEqual(again["summary"], first["summary"])

    def test_sound_without_words_does_not_stop_a_run(self):
        sounds = {
            "speech and a cough": (recording(20, (2, 6, 0.5), (12, 13, 0.006)), Silent, "loud"),
            "only a cough": (recording(20, (12, 13, 0.0005)) * 2, Nothing, ""),
        }
        for title, (sound, recognizer, text) in sounds.items():
            with self.subTest(title), tempfile.TemporaryDirectory() as tmp:
                audio = Path(tmp, "a.wav")
                save(audio, sound)
                detector = Relative if text else Deaf
                options = dict(
                    registry={"custom_vad": detector, "custom_asr": recognizer},
                    registry_revision="1",
                )
                cfg = replace(self.CFG, quiet_speech=True)
                session = px.run_pipeline(audio, Path(tmp, "run"), cfg, **options)
                self.assertEqual(session["transcript"], text)
                self.assertEqual(session["status"], "review_required" if text else "no_speech")
                self.assertEqual(
                    [f["issue"] for f in session["review_flags"] if "quiet" in f["issue"]],
                    ["quiet_sound_without_text"],
                )
                self.assertEqual(session["summary"]["quiet_voice_seconds"], 0)
        with ASRPipeline(replace(ON, device="cpu"), Silent(), Relative(), None) as model:
            result = model.transcribe(recording(20, (2, 6, 0.5), (12, 13, 0.006)))
        self.assertEqual((result["status"], result["text"]), ("transcribed", "loud"))
        self.assertEqual(result["review_flags"][0]["issue"], "quiet_sound_without_text")
        # Normal speech without text is still a failure.
        with ASRPipeline(replace(ON, device="cpu"), Nothing(), Relative(), None) as model:
            with self.assertRaisesRegex(RuntimeError, "c001: Missing transcript"):
                model.transcribe(recording(10, (2, 6, 0.5)))

    def test_python_api(self):
        sound = recording(20, (2, 6, 0.5), (12, 16, 0.006))
        with ASRPipeline(replace(ON, device="cpu"), Volume(), Relative(), None) as model:
            result = model.transcribe(sound)
        self.assertEqual(result["text"], "loud quiet reply")
        self.assertEqual([f["issue"] for f in result["review_flags"]], ["quiet_speech"])
        self.assertTrue(result["provenance"]["window_settings"]["quiet_speech"])

    def test_settings(self):
        self.assertFalse(px.Settings().quiet_speech)
        clinic = px.Settings.load(Path(__file__).parents[1] / "configs/clinic.yaml")
        self.assertTrue(clinic.quiet_speech)
        with self.assertRaisesRegex(ValueError, "true or false"):
            px.Settings(quiet_speech=1)
        with self.assertRaisesRegex(ValueError, "speech detector"):
            px.Settings(quiet_speech=True, vad="energy")


if __name__ == "__main__":
    unittest.main()
