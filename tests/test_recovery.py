"""Window checkpoints, failure policies, interruption and older artifacts. No model weights."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

import parrotletx as px
from parrotletx.batching import transcribe_windows
from parrotletx.errors import WindowFailure
from parrotletx.evaluation import compare, evaluate
from parrotletx.schema import RATE, Chunk, FailedWindow, Span, Timeline, Turn, Word
from parrotletx.session import make_session
from parrotletx.storage import WINDOWS, WindowStore, read, write

FIXTURE = Path(__file__).parent / "fixtures/release-0.3.0"
SECONDS = 4


def recording(path, seconds=SECONDS, value=400):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", ""))
        stream.writeframes(np.full(seconds * RATE, value, dtype="<i2").tobytes())


class Provider:
    """One window per second. Behavior comes from a control file next to the call log."""

    max_batch_size = 4

    def __init__(self, cfg):
        self.control = Path(os.environ["PX_TEST_CONTROL"])

    def detect(self, audio):
        return [Span(i * RATE, i * RATE + RATE // 2) for i in range(len(audio) // RATE)]

    def transcribe_batch(self, clips):
        plan = json.loads(self.control.read_text())
        with self.control.with_suffix(".log").open("a") as log:
            log.write(json.dumps(list(clips)) + "\n")
        if plan.get("sleep") in clips:
            time.sleep(60)
        if plan.get("die") in clips:
            os.kill(os.getpid(), signal.SIGKILL)
        if plan.get("nan") in clips:
            raise FloatingPointError("private third-party text")
        result = {k: "" if k in plan.get("empty", []) else f"text {k}" for k in clips}
        capped = {k: "token_limit" for k in clips if k in plan.get("cap", [])}
        if capped:
            raise WindowFailure(capped, {k: v for k, v in result.items() if k not in capped})
        return result

    def align(self, clip, chunk):
        low = chunk.span.start
        return [
            Word(chunk.id, w, Span(low + i * 100, low + i * 100 + 100))
            for i, w in enumerate(chunk.text.split())
        ]

    def diarize(self, audio):
        return Timeline([Turn(Span(0, len(audio)), "A")])


NAMES = ("custom_v", "custom_a", "custom_l", "custom_d")
REGISTRY = dict.fromkeys(NAMES, Provider)
CFG = px.Settings(
    device="cpu",
    vad="custom_v",
    asr="custom_a",
    alignment="custom_l",
    diarization="custom_d",
    padding_ms=0,
    merge_gap_ms=0,
)


class RunCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.audio = self.root / "a.wav"
        self.out = self.root / "out"
        self.control = self.root / "plan.json"
        recording(self.audio)
        self.plan()
        os.environ["PX_TEST_CONTROL"] = str(self.control)
        self.addCleanup(os.environ.pop, "PX_TEST_CONTROL", None)
        self.cfg = CFG

    def plan(self, **values):
        self.control.write_text(json.dumps(values))
        self.control.with_suffix(".log").unlink(missing_ok=True)

    def calls(self):
        log = self.control.with_suffix(".log")
        return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    def run_it(self, out=None, **options):
        return px.run_pipeline(
            self.audio,
            out or self.out,
            self.cfg,
            registry=REGISTRY,
            registry_revision=options.pop("revision", "1"),
            **options,
        )

    def saved(self):
        return sorted(p.stem for p in (self.out / WINDOWS).glob("*.json"))


class WindowCheckpointTests(RunCase):
    def test_strict_failure_resumes_at_the_failed_window(self):
        self.plan(empty=["c003"])
        with self.assertRaisesRegex(RuntimeError, "c003: Missing transcript.*--resume"):
            self.run_it()
        self.assertEqual(read(self.out / "state.json")["status"], "failed")
        self.assertFalse((self.out / "session.json").exists())
        self.assertEqual(self.saved(), ["c001", "c002"])
        self.assertFalse((self.out / WINDOWS).stat().st_mode & 0o077)
        self.assertFalse(any(p.stat().st_mode & 0o077 for p in (self.out / WINDOWS).iterdir()))
        self.plan()
        session = self.run_it(resume=True)
        self.assertEqual(self.calls(), [["c003"], ["c004"]])
        self.assertEqual(session["transcript"], "text c001 text c002 text c003 text c004")
        self.assertEqual(session["status"], "review_required")
        self.assertFalse(session["finalization_blocked"])
        self.assertEqual(session["failed_intervals"], [])
        bench = read(self.out / "benchmark.json")
        self.assertEqual(
            bench["stages"]["asr"]["windows"], {"planned": 4, "reused": 2, "failed": 0}
        )
        # Reused windows were not decoded now, so this run cannot claim a speed.
        self.assertTrue(bench["uses_checkpoints"])
        self.assertIsNone(bench["speed_multiplier"])
        self.assertFalse((self.out / WINDOWS).exists())
        self.plan()
        self.run_it(resume=True)
        self.assertEqual(self.calls(), [])

    def test_settings_that_change_text_invalidate_windows(self):
        for change, options in (
            ({"max_tokens": 300}, {}),
            ({"precision": "float32"}, {}),
            ({"batch_size": 2}, {}),
            ({"target_seconds": 20}, {}),
            ({}, {"revision": "2"}),
        ):
            with self.subTest(change=change, options=options):
                shutil.rmtree(self.out, ignore_errors=True)
                self.cfg = CFG
                self.plan(empty=["c004"])
                with self.assertRaises(RuntimeError):
                    self.run_it()
                self.assertEqual(len(self.saved()), 3)
                self.plan()
                self.cfg = replace(CFG, **change)
                self.run_it(resume=True, **options)
                decoded = [k for batch in self.calls() for k in batch]
                # Window planning settings that give the same windows keep the text valid.
                expected = ["c004"] if "target_seconds" in change else ["c001", "c002", "c003"]
                self.assertEqual(decoded[: len(expected)], expected)
                if "target_seconds" in change:
                    bench = read(self.out / "benchmark.json")
                    self.assertFalse(any(s["cached"] for s in bench["stages"].values()))
                    self.assertTrue(bench["uses_checkpoints"])
                    self.assertIsNone(bench["speed_multiplier"])

    def test_damaged_window_is_rejected(self):
        self.plan(empty=["c003"])
        with self.assertRaises(RuntimeError):
            self.run_it()
        path = self.out / WINDOWS / "c001.json"
        original = path.read_text()
        changed = json.loads(original)
        changed["data"]["text"] = "altered"
        self.plan()
        for text in (json.dumps(changed), original[:40], "[]"):
            path.write_text(text)
            with self.subTest(text=text[:9]), self.assertRaisesRegex(RuntimeError, "Damaged ASR"):
                self.run_it(resume=True)
        self.assertEqual(self.calls(), [])

    def test_store_binds_audio_span(self):
        store = WindowStore(self.root / "w", "key")
        store.save(Chunk("c001", Span(0, 10), "हाँ"), 1)
        self.assertEqual(store.load("c001", Span(0, 10)).text, "हाँ")
        self.assertIsNone(WindowStore(self.root / "w", "other").load("c001", Span(0, 10)))
        with self.assertRaisesRegex(ValueError, "Damaged"):
            store.load("c001", Span(0, 11))

    def test_failed_write_keeps_the_previous_file(self):
        path = self.root / "x.json"
        write(path, {"v": 1})
        with self.assertRaises(ValueError):
            write(path, {"v": float("nan")})
        self.assertEqual(read(path), {"v": 1})
        self.assertEqual(list(self.root.glob(".px-*")), [])


class PolicyTests(RunCase):
    def partial(self, **plan):
        self.plan(**plan)
        self.cfg = replace(CFG, failure_policy="partial")
        return self.run_it()

    def test_partial_stays_incomplete_until_the_gap_is_filled(self):
        session = self.partial(empty=["c002"])
        gap = session["failed_intervals"]
        self.assertEqual(
            [(g["chunk_id"], g["reason"]) for g in gap], [("c002", "empty_transcript")]
        )
        self.assertEqual((gap[0]["start_seconds"], gap[0]["end_seconds"]), (1.0, 1.5))
        self.assertEqual(session["status"], "incomplete")
        self.assertTrue(session["finalization_blocked"])
        self.assertTrue(session["clinician_review_required"])
        self.assertEqual([c["chunk_id"] for c in session["chunks"]], ["c001", "c003", "c004"])
        self.assertIn("asr_window_failed", [f["issue"] for f in session["review_flags"]])
        self.assertEqual(session["summary"]["failed_seconds"], 0.5)
        self.assertEqual(read(self.out / "state.json")["status"], "incomplete")
        bench = read(self.out / "benchmark.json")
        self.assertFalse(bench["complete"])
        self.assertIsNone(bench["speed_multiplier"])
        # Nothing may look like a finished transcript.
        self.assertFalse((self.out / "transcript.txt").exists())
        text = (self.out / "transcript.partial.txt").read_text()
        self.assertRegex(
            text, r"(?s)^INCOMPLETE.*text c001\n\[NOT TRANSCRIBED 1\.000-1\.500 s.*c003"
        )
        with self.assertRaisesRegex(ValueError, "incomplete"):
            px.read_verified_run(self.out)
        self.assertEqual(px.read_verified_run(self.out, allow_incomplete=True), session)
        # Strict resume retries only the gap and still refuses to finish without it.
        self.cfg = CFG
        self.plan(empty=["c002"])
        with self.assertRaises(RuntimeError):
            self.run_it(resume=True)
        self.assertEqual(self.calls(), [["c002"]])
        with self.assertRaises(ValueError):
            px.read_verified_run(self.out, allow_incomplete=True)
        self.plan()
        done = self.run_it(resume=True)
        self.assertEqual(self.calls(), [["c002"]])
        self.assertEqual(done["status"], "review_required")
        self.assertFalse((self.out / "transcript.partial.txt").exists())
        self.assertEqual(px.read_verified_run(self.out), done)

    def test_partial_verification_detects_tampering(self):
        self.partial(empty=["c002"])
        for name in ("transcript.partial.txt", "session.json"):
            path = self.out / name
            old = path.read_text()
            path.write_text(old.replace("empty_transcript", "none"))
            with self.subTest(name=name), self.assertRaises(ValueError):
                px.read_verified_run(self.out, allow_incomplete=True)
            path.write_text(old)
        state = read(self.out / "state.json")
        write(self.out / "state.json", {**state, "status": "complete"})
        with self.assertRaisesRegex(ValueError, "disagree"):
            px.read_verified_run(self.out)

    def test_batch_failure_keeps_neighbors(self):
        self.cfg = replace(CFG, batch_size=4)
        self.plan(cap=["c002"])
        with self.assertRaisesRegex(RuntimeError, "c002: Token limit reached"):
            self.run_it()
        self.assertEqual(self.saved(), ["c001", "c003", "c004"])
        shutil.rmtree(self.out)
        self.cfg = replace(self.cfg, failure_policy="partial")
        self.plan(cap=["c002"])
        session = self.run_it()
        self.assertEqual(self.calls(), [["c001", "c002", "c003", "c004"], ["c002"]])
        self.assertEqual(session["failed_intervals"][0]["reason"], "token_limit")
        self.assertEqual(session["provenance"]["asr"]["effective_batch_sizes"], [4])

    def test_non_finite_batch_is_isolated(self):
        self.cfg = replace(CFG, batch_size=4)
        self.plan(nan="c003")
        with self.assertRaisesRegex(RuntimeError, "FloatingPointError") as caught:
            self.run_it()
        self.assertNotIn("private", str(caught.exception))
        shutil.rmtree(self.out)
        session = self.partial(nan="c003")
        self.assertEqual([c["chunk_id"] for c in session["chunks"]], ["c001", "c002", "c004"])
        self.assertEqual(session["failed_intervals"][0]["reason"], "non_finite_scores")

    def test_no_text_at_all_is_a_failure(self):
        with self.assertRaisesRegex(RuntimeError, "^asr failed"):
            self.partial(empty=["c001", "c002", "c003", "c004"])
        self.assertEqual(read(self.out / "state.json")["status"], "failed")

    def test_replay_cannot_hide_a_gap(self):
        session = self.partial(empty=["c002"])
        source = self.out / "session.json"
        again = self.run_it(self.root / "again", chunks_path=source)
        self.assertEqual(again["failed_intervals"], session["failed_intervals"])
        self.assertEqual(again["status"], "incomplete")
        flags = [f for f in again["review_flags"] if f["issue"] == "asr_window_failed"]
        self.assertEqual(len(flags), 1)
        with self.assertRaisesRegex(ValueError, "failed intervals"):
            px.load_chunks(source, SECONDS * RATE)
        self.assertEqual(len(px.load_chunks(source, SECONDS * RATE, allow_partial=True)), 3)
        self.cfg = CFG
        with self.assertRaisesRegex(ValueError, "failed intervals"):
            self.run_it(self.root / "strict", chunks_path=source)
        self.cfg = replace(CFG, failure_policy="partial")
        gap = session["failed_intervals"][0]
        for i, change in enumerate(
            (
                {"failed_intervals": []},
                {"status": "review_required"},
                {"failed_intervals": [{**gap, "chunk_id": "c001"}]},
                {"failed_intervals": [{**gap, "reason": "Free text"}]},
                {"failed_intervals": [{**session["chunks"][0], "reason": "token_limit"}]},
                {"failed_intervals": "c002"},
            )
        ):
            bad = self.root / f"bad{i}.json"
            bad.write_text(json.dumps({**session, **change}))
            with self.subTest(change=i), self.assertRaises(ValueError):
                self.run_it(self.root / f"bad{i}", chunks_path=bad)

    def test_utterance_never_spans_a_gap(self):
        chunks = [Chunk("c001", Span(0, 100), "a"), Chunk("c003", Span(200, 300), "b")]
        words = [Word("c001", "a", Span(0, 100)), Word("c003", "b", Span(200, 300))]
        timeline = Timeline([Turn(Span(0, 300), "A")])
        for failed, count in (([], 1), ([FailedWindow("c002", Span(100, 200), "token_limit")], 2)):
            session = make_session(
                session_id="s",
                source="x",
                length=300,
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
            self.assertEqual(len(session["utterances"]), count)

    def test_evaluation_reports_gaps(self):
        session = self.partial(empty=["c002"])
        self.assertEqual(evaluate(session, {"transcript": "text"})["failed_windows"], 1)
        old = read(FIXTURE / "run/session.json")
        self.assertEqual(evaluate(old, {"transcript": "one"})["failed_windows"], 0)
        self.assertEqual(compare(session, session)["failed_windows"], [1, 1])

    def test_direct_calls_stay_strict_and_need_no_storage(self):
        class Empty:
            max_batch_size = 1

            def transcribe_batch(self, clips):
                return dict.fromkeys(clips, " ")

        spans = [Span(0, 1), Span(1, 2)]
        # Earlier releases raised ValueError for empty text and RuntimeError for the token cap.
        for kind in (ValueError, RuntimeError):
            with self.assertRaises(kind):
                transcribe_windows([1, 2], spans, Empty())


class InterruptionTests(RunCase):
    def start(self):
        self.plan(sleep="c003")
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); import test_recovery as t, parrotletx as p\n"
            "if __name__ == '__main__':\n"
            # A shell that starts tests in the background makes them ignore SIGINT.
            "    import signal as s; s.signal(s.SIGINT, s.default_int_handler)\n"
            "    p.run_pipeline(sys.argv[2], sys.argv[3], t.CFG, registry=t.REGISTRY,"
            " registry_revision='1')\n"
        )
        script = self.root / "job.py"
        script.write_text(code)
        args = [str(Path(__file__).parent), str(self.audio), str(self.out)]
        job = subprocess.Popen(
            [sys.executable, str(script), *args], stderr=subprocess.PIPE, text=True
        )
        self.addCleanup(job.stderr.close)
        self.addCleanup(job.wait)
        self.addCleanup(job.kill)
        self.wait(lambda: ["c003"] in self.calls())
        self.assertTrue(list(self.out.glob(".worker-*/audio.npy")))
        return job

    def wait(self, ready, seconds=40):
        end = time.monotonic() + seconds
        while not ready():
            self.assertLess(time.monotonic(), end, "timed out")
            time.sleep(0.05)

    def children(self, job):
        found = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True)
        rows = [x.split() for x in found.stdout.splitlines()]
        return [int(pid) for pid, parent in rows if parent == str(job.pid)]

    def gone(self, pids):
        shown = subprocess.run(["ps", "-A", "-o", "pid=,stat="], capture_output=True, text=True)
        rows = dict(x.split()[:2] for x in shown.stdout.splitlines())
        return all(rows.get(str(p), "Z").startswith("Z") for p in pids)

    def test_termination_signal_cleans_up(self):
        job = self.start()
        workers = self.children(job)
        self.assertTrue(workers)
        job.send_signal(signal.SIGTERM)
        self.assertEqual(job.wait(20), 128 + signal.SIGTERM)
        self.assertEqual(list(self.out.glob(".worker-*")), [])
        self.wait(lambda: self.gone(workers), 10)
        state = read(self.out / "state.json")
        self.assertEqual((state["status"], state["error_type"]), ("failed", "Interrupted"))
        self.plan()
        self.run_it(resume=True)
        self.assertEqual(self.calls(), [["c003"], ["c004"]])

    def test_keyboard_interrupt_cleans_up(self):
        job = self.start()
        workers = self.children(job)
        for pid in (job.pid, *workers):
            os.kill(pid, signal.SIGINT)
        self.assertNotEqual(job.wait(20), 0)
        self.wait(lambda: self.gone(workers), 10)
        self.assertEqual(list(self.out.glob(".worker-*")), [])
        self.assertEqual(read(self.out / "state.json")["error_type"], "KeyboardInterrupt")

    def test_killed_worker_is_explained_and_resumable(self):
        self.plan(die="c003")
        with self.assertRaisesRegex(RuntimeError, "signal 9.*host memory.*--resume"):
            self.run_it()
        self.assertEqual(list(self.out.glob(".worker-*")), [])
        self.plan()
        self.run_it(resume=True)
        self.assertEqual(self.calls(), [["c003"], ["c004"]])

    def test_killed_parent_leaves_no_worker_or_audio(self):
        job = self.start()
        workers = self.children(job)
        job.kill()
        job.wait(20)
        self.wait(lambda: self.gone(workers) and not list(self.out.glob(".worker-*")), 10)
        self.assertEqual(self.saved(), ["c001", "c002"])

    def test_resume_removes_leftovers_from_a_crash(self):
        self.plan(empty=["c003"])
        with self.assertRaises(RuntimeError):
            self.run_it()
        stale = self.out / ".worker-old"
        stale.mkdir()
        (stale / "audio.npy").write_bytes(b"private")
        (self.out / ".px-half").write_text("private")
        (self.out / WINDOWS / ".px-half").write_text("private")
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "keep").touch()
        (self.out / ".worker-link").symlink_to(elsewhere)
        self.plan()
        self.run_it(resume=True)
        self.assertEqual([p.name for p in self.out.glob(".worker-*")], [".worker-link"])
        self.assertTrue((elsewhere / "keep").exists())
        self.assertEqual(list(self.out.rglob(".px-*")), [])

    def test_application_signal_handler_wins(self):
        from parrotletx.workers import Interrupted, stoppable

        old = signal.signal(signal.SIGTERM, lambda *_: None)
        self.addCleanup(signal.signal, signal.SIGTERM, old)
        mine = signal.getsignal(signal.SIGTERM)
        with stoppable():
            self.assertIs(signal.getsignal(signal.SIGTERM), mine)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        with self.assertRaises(Interrupted) as caught, stoppable():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(1)
        self.assertEqual(caught.exception.code, 143)
        self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)


class ProvenanceTests(RunCase):
    def test_direct_run_records_what_ran(self):
        self.cfg = replace(CFG, batch_size=2, precision="float32")
        asr = self.run_it()["provenance"]["asr"]
        self.assertEqual(asr["origin"], "pipeline")
        self.assertEqual((asr["provider"], asr["model"]), ("custom_a", None))
        self.assertEqual((asr["compute_type"], asr["batch_size"]), ("float32", 2))
        self.assertEqual(asr["effective_batch_sizes"], [2])
        self.assertTrue(asr["executed"])

    def test_silence_did_not_execute_recognition(self):
        recording(self.audio, 1)
        silent = self.root / "silent.wav"
        recording(silent, 1, 0)
        cfg = px.Settings(device="cpu", vad="energy", alignment="none", diarization="none")
        session = px.run_pipeline(silent, self.out, cfg)
        self.assertEqual(session["status"], "no_speech")
        self.assertFalse(session["provenance"]["asr"]["executed"])

    def test_replay_keeps_the_original_recognition(self):
        self.cfg = replace(CFG, batch_size=2, precision="float32")
        first = self.run_it()
        self.cfg = CFG
        second = self.run_it(self.root / "b", chunks_path=self.out / "session.json")
        third = self.run_it(self.root / "c", chunks_path=self.root / "b/session.json")
        for session in (second, third):
            self.assertEqual(session["provenance"]["asr"], first["provenance"]["asr"])
            self.assertIn("precision", session["provenance"]["settings_not_applied"])
        self.assertEqual(first["provenance"]["settings_not_applied"], [])
        legacy = self.root / "legacy.json"
        legacy.write_text(json.dumps([dict(chunk_start=0, chunk_end=1, text="hello")]))
        session = self.run_it(self.root / "d", chunks_path=legacy)
        self.assertEqual(session["provenance"]["asr"], {"origin": "unrecorded", "revision": None})


class CompatibilityTests(RunCase):
    """The fixture was written by the released 0.3.0 code on one second of synthetic audio."""

    def setUp(self):
        super().setUp()
        recording(self.audio, 1, 1234)
        self.cfg = px.Settings(device="cpu", alignment="none", diarization="none")

    def test_existing_run_still_verifies(self):
        run = self.root / "run"
        shutil.copytree(FIXTURE / "run", run)
        (run / ".lock").touch()
        session = px.read_verified_run(run)
        self.assertEqual(session["transcript"], "one <is> two.")
        self.assertNotIn("failed_intervals", session)
        run.chmod(0o700)
        again = px.run_pipeline(
            self.audio, run, self.cfg, resume=True, chunks_path=run / "session.json"
        )
        self.assertEqual(again["session_id"], session["session_id"])
        self.assertEqual(again["transcript"], session["transcript"])

    def test_existing_sources_still_replay(self):
        for i, name in enumerate(("asr.json", "run/session.json")):
            session = px.run_pipeline(
                self.audio, self.root / str(i), self.cfg, chunks_path=FIXTURE / name
            )
            self.assertEqual(session["transcript"], "one <is> two.")
            self.assertEqual(session["status"], "review_required")
        result = px.run_pipeline(
            self.audio, self.root / "asr", self.cfg, transcription=read(FIXTURE / "asr.json")
        )
        asr = result["provenance"]["asr"]
        self.assertEqual((asr["origin"], asr["package"]), ("transcription", "0.3.0"))
        # That release recorded replay defaults as if they were recognition settings.
        self.assertEqual(session["provenance"]["asr"]["origin"], "unrecorded")


if __name__ == "__main__":
    unittest.main()
