"""A worker in real processes that crash, hang, run out of memory or are stopped on purpose."""

import atexit
import errno
import io
import multiprocessing as mp
import os
import runpy
import signal
import sys
import tempfile
import time
import unittest
import wave
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import parrotletx as px
from parrotletx import service
from parrotletx.asr.api import ASRPipeline
from parrotletx.jobs import JobQueue
from parrotletx.schema import RATE, Span
from parrotletx.storage import read, read_verified_run, write

SECRET = "spoken-secret"


class OutOfMemoryError(RuntimeError):
    """Named like the exception of PyTorch, which is matched by class name."""


def lost_gpu(*_):
    raise RuntimeError("CUDA error: device lost")


class Detector:
    def detect(self, audio):
        """One second of speech in every four."""
        return [Span(i, i + RATE) for i in range(0, len(audio) - RATE, 4 * RATE)]


class Recognizer:
    """Writes its letters and process into the text. A file per window can cause trouble once."""

    max_batch_size = 1

    def __init__(self, folder):
        self.folder = Path(folder)
        self.letters = None

    def restrict(self, languages):
        self.letters = languages

    def transcribe_batch(self, clips):
        ((key, clip),) = clips.items()
        name = f"{int(clip[0] * 32768 + 0.5)}-{key}"
        with (self.folder / "decoded.txt").open("a") as stream:
            stream.write(name + "\n")
        for path in self.folder.glob(f"{name}.*"):
            kind = path.suffix[1:]
            if kind != "always":
                path.unlink()
            if kind in ("kill", "always"):
                os.kill(os.getpid(), signal.SIGKILL)
            if kind == "memory":
                raise OutOfMemoryError(SECRET)
            if kind == "hang":
                time.sleep(60)
            if kind == "slow":
                (self.folder / "reached").touch()
                time.sleep(3)
            if kind == "empty":
                return {key: ""}
            if kind == "bug":
                raise KeyError(SECRET)
            if kind == "disk":
                raise OSError(errno.ENOSPC, SECRET)
            if kind == "gpu":
                # After such an error every further call of PyTorch fails in the same way.
                cuda = SimpleNamespace(is_initialized=lambda: True, empty_cache=lost_gpu)
                sys.modules["torch"] = SimpleNamespace(cuda=cuda)
                raise RuntimeError(f"CUDA error: unspecified launch failure {SECRET}")
        return {key: f"{SECRET} {key} {'+'.join(self.letters or ['all'])} {os.getpid()}"}


def loader(config):
    folder = Path(config.models)
    with (folder / "loaded.txt").open("a") as stream:
        stream.write(f"{os.getpid()}\n")
    if (folder / "broken-model").exists():
        raise ValueError(SECRET)
    if (folder / "hanging-exit").exists():
        (folder / "hanging-exit").unlink()
        # Like a driver that does not return while the process ends.
        atexit.register(time.sleep, 60)
    if (folder / "full-disk").exists():
        service.FREE_DISK = float("inf")
    time.sleep(0.05)
    return ASRPipeline(config, Recognizer(folder), Detector(), None)


def serve(folder, cfg, drain=True):
    registry = {"custom_asr": Recognizer}
    options = dict(loader=loader, registry=registry, registry_revision="1")
    return px.serve(JobQueue(folder / "queue"), folder / "runs", cfg, drain=drain, **options)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.queue = JobQueue(self.root / "queue")
        self.cfg = px.Settings(
            models=str(self.root),
            device="cpu",
            asr="custom_asr",
            alignment="none",
            diarization="none",
            padding_ms=0,
            merge_gap_ms=0,
            script_lock=True,
        )

    def submit(self, number, languages=None, seconds=12):
        """The first sample carries the number, so that the recognizer knows the recording."""
        path = self.root / f"visit{number}.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", ""))
            stream.writeframes(np.full(seconds * RATE, number, "<i2").tobytes())
        return self.queue.submit(path, languages)["id"]

    def trouble(self, number, window, kind):
        (self.root / f"{number}-{window}.{kind}").touch()

    def lines(self, name):
        path = self.root / name
        return path.read_text().split() if path.exists() else []

    def job(self, key):
        return next(j for j in self.queue.jobs() if j["id"] == key)

    def session(self, key):
        return read(self.root / "runs" / key / "session.json")

    def drain(self, **changes):
        output = io.StringIO()
        with redirect_stdout(output):
            result = serve(self.root, px.Settings(**{**vars(self.cfg), **changes}))
        self.assertNotIn(SECRET, output.getvalue())
        self.assertNoLeftovers()
        return result

    def assertNoLeftovers(self):
        self.assertEqual(list((self.root / "runs").glob("*/.worker-*")), [])
        self.assertEqual(list((self.root / "queue/processing").iterdir()), [])
        self.assertNotIn(SECRET, "".join(p.read_text() for p in self.queue.folder.rglob("*.json")))

    def test_one_model_for_many_recordings(self):
        wanted = [("hi", "en"), ("en",), None, ("kn", "en")]
        keys = [self.submit(i, x) for i, x in enumerate(wanted, 1)]
        self.assertEqual(self.drain(), {"review_required": 4})
        self.assertEqual(len(self.lines("loaded.txt")), 1)
        texts = [self.session(key)["chunks"][0]["text"].split() for key in keys]
        # Every recording has its own letters, and None means those of the profile.
        self.assertEqual([t[2] for t in texts], ["hi+en", "en", "hi+en", "kn+en"])
        self.assertEqual(len({t[3] for t in texts}), 1)
        for key, languages in zip(keys, wanted):
            session = read_verified_run(self.root / "runs" / key)
            expected = list(languages or ("hi", "en"))
            self.assertEqual(session["provenance"]["asr"]["script_lock"], expected)
            self.assertEqual(session["source"], "custom_asr")
        measured = [self.job(key)["metrics"] for key in keys]
        self.assertTrue(measured[0]["model_load_seconds"] > 0)
        self.assertEqual([m["model_load_seconds"] for m in measured[1:]], [0, 0, 0])
        self.assertEqual(set(measured[0]["stage_seconds"]), {"vad", "asr"})
        self.assertTrue(all(m["queue_seconds"] >= 0 for m in measured))
        self.assertTrue(all(m["processing_seconds"] > 0 for m in measured))
        self.assertIn("host_free_gib", measured[0])

    def test_crash_continues_with_saved_windows(self):
        first, second, third = (self.submit(i) for i in (1, 2, 3))
        self.trouble(2, "c002", "kill")
        self.assertEqual(self.drain(), {"review_required": 3})
        self.assertEqual(len(self.lines("loaded.txt")), 2)
        job = self.job(second)
        self.assertEqual((job["attempts"], [e["kind"] for e in job["errors"]]), (2, ["crashed"]))
        # Window one was saved before the crash and is not decoded again.
        decoded = [x for x in self.lines("decoded.txt") if x.startswith("2-")]
        self.assertEqual(decoded, ["2-c001", "2-c002", "2-c002", "2-c003"])
        self.assertEqual(len(self.session(second)["chunks"]), 3)
        self.assertEqual([self.job(k)["attempts"] for k in (first, third)], [1, 1])

    def test_a_job_that_always_crashes_is_given_up(self):
        bad, good = self.submit(1), self.submit(2)
        self.trouble(1, "c001", "always")
        self.assertEqual(self.drain(), {"failed": 1, "review_required": 1})
        self.assertEqual([e["kind"] for e in self.job(bad)["errors"]], ["crashed", "crashed"])
        self.assertEqual(self.job(good)["state"], "review_required")

    def test_errors_are_told_apart(self):
        cases = {
            # kind, number of attempts, number of model loads, final state
            "memory": ("out_of_memory", 2, 2, "review_required"),
            "gpu": ("gpu_error", 2, 2, "review_required"),
            "disk": ("disk_full", 2, 2, "review_required"),
            "bug": ("internal", 1, 2, "failed"),
            "empty": ("no_text", 1, 1, "failed"),
        }
        for number, (trouble, expected) in enumerate(cases.items(), 1):
            kind, attempts, loads, state = expected
            with self.subTest(trouble):
                (self.root / "loaded.txt").unlink(missing_ok=True)
                key, after = self.submit(number * 10), self.submit(number * 10 + 1)
                self.trouble(number * 10, "c002", trouble)
                self.drain()
                job = self.job(key)
                self.assertEqual((job["state"], job["attempts"]), (state, attempts))
                self.assertEqual([e["kind"] for e in job["errors"]], [kind])
                self.assertIn("asr failed", job["errors"][0]["message"])
                self.assertEqual(len(self.lines("loaded.txt")), loads)
                self.assertEqual(self.job(after)["state"], "review_required")

    def test_bad_recordings_do_not_disturb_others(self):
        broken = self.root / "broken.wav"
        broken.write_text(SECRET)
        keys = [self.queue.submit(broken)["id"], self.submit(1), self.submit(2), self.submit(3)]
        (self.root / "visit1.wav").write_bytes(b"other")
        (self.root / "visit2.wav").unlink()
        self.assertEqual(self.drain(), {"failed": 3, "review_required": 1})
        for key in keys[:3]:
            error = self.job(key)["errors"][0]
            self.assertEqual(error["kind"], "invalid_input")
            # Messages of FFmpeg and Python contain the path of the recording.
            self.assertNotIn(str(self.root), error["message"])
        self.assertIn("changed after", self.job(keys[1])["errors"][0]["message"])
        self.assertEqual(len(self.lines("loaded.txt")), 1)

    def test_missing_timing_model_fails_before_recognition(self):
        key = self.submit(1, ["kn", "en"])
        self.assertEqual(self.drain(alignment="wav2vec2"), {"failed": 1})
        error = self.job(key)["errors"][0]
        self.assertEqual(error["kind"], "model_files")
        self.assertIn("kn/", error["message"])
        self.assertEqual(self.lines("decoded.txt"), [])

    def test_incomplete_recording_can_be_completed(self):
        key = self.submit(1)
        self.trouble(1, "c002", "empty")
        self.assertEqual(self.drain(failure_policy="partial"), {"incomplete": 1})
        self.assertEqual(len(self.session(key)["failed_intervals"]), 1)
        self.assertEqual(set(self.job(key)["metrics"]["stage_seconds"]), {"vad", "asr"})
        self.assertEqual(self.queue.submit(self.root / "visit1.wav")["id"], key)
        # A failed attempt does not show the times of the one before.
        self.trouble(1, "c002", "bug")
        self.assertEqual(self.drain(failure_policy="partial"), {"failed": 1})
        self.assertEqual(self.job(key)["metrics"]["stage_seconds"], {})
        self.queue.submit(self.root / "visit1.wav")
        self.assertEqual(self.drain(failure_policy="partial"), {"review_required": 1})
        self.assertEqual(self.lines("decoded.txt").count("1-c001"), 1)

    def test_hanging_engine_is_replaced(self):
        key = self.submit(1)
        self.trouble(1, "c002", "hang")
        with patch.object(service, "GRACE", 1):
            self.assertEqual(self.drain(worker_timeout=1), {"review_required": 1})
        self.assertEqual([e["kind"] for e in self.job(key)["errors"]], ["timeout"])

    def test_engine_that_hangs_while_it_ends_is_replaced(self):
        key = self.submit(1)
        (self.root / "hanging-exit").touch()
        started = time.monotonic()
        with patch.object(service, "GRACE", 1):
            self.assertEqual(self.drain(), {"review_required": 1})
        self.assertLess(time.monotonic() - started, 40)
        self.assertEqual((self.job(key)["attempts"], self.job(key)["errors"]), (1, []))

    def test_full_disk_stops_the_worker_before_the_next_job(self):
        first, second = self.submit(1), self.submit(2)
        self.trouble(1, "c002", "disk")
        with patch.object(service, "_disk_is_low", side_effect=[False, True]):
            with self.assertRaisesRegex(RuntimeError, "disk space is free") as caught:
                self.drain()
        # Nothing is lost, and the reason is there for the next look at the queue.
        self.assertEqual([self.job(k)["state"] for k in (first, second)], ["queued", "queued"])
        status = read(self.queue.folder / "worker.json")
        self.assertEqual((status["state"], status["message"]), ("stopped", str(caught.exception)))
        # The engine looks before every job, so that not one of them has to fail.
        decoded = self.lines("decoded.txt")
        (self.root / "full-disk").touch()
        with patch.object(service, "_disk_is_low", side_effect=[False, True]):
            with self.assertRaisesRegex(RuntimeError, "disk space is free"):
                self.drain()
        self.assertEqual(self.lines("decoded.txt"), decoded)
        (self.root / "full-disk").unlink()
        self.assertEqual(self.drain(), {"review_required": 2})
        self.assertEqual(self.lines("decoded.txt").count("1-c001"), 1)
        with patch.object(service.shutil, "disk_usage") as usage:
            usage.return_value.free = service.FREE_DISK
            self.assertFalse(service._disk_is_low(self.root))
            usage.return_value.free -= 1
            self.assertTrue(service._disk_is_low(self.root))

    def test_broken_model_stops_the_worker(self):
        key = self.submit(1)
        (self.root / "broken-model").touch()
        with self.assertRaisesRegex(RuntimeError, "Check models, device and profile") as caught:
            self.drain()
        self.assertNotIn(SECRET, str(caught.exception))
        self.assertIn("Check models", read(self.queue.folder / "worker.json")["message"])
        self.assertEqual((self.job(key)["state"], self.job(key)["attempts"]), ("queued", 0))
        self.assertEqual(len(self.lines("loaded.txt")), 1)

    def test_worker_gives_up_when_nothing_works(self):
        keys = [self.submit(i) for i in (1, 2, 3)]
        for number in (1, 2, 3):
            self.trouble(number, "c001", "always")
        with patch.object(service, "RESTARTS", 2), patch.object(service.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "several times in a row"):
                self.drain()
        # A broken GPU must not use up the whole queue.
        self.assertEqual(self.job(keys[2])["state"], "queued")


class MeterTests(unittest.TestCase):
    def test_lost_gpu_has_no_values(self):
        with patch.object(service, "gpu_free", lost_gpu):
            meter = service.Meter("cuda")
            meter.start()
            time.sleep(0.6)
            report = meter.finish()
        self.assertEqual(report["gpu_free_gib"], dict(before=None, lowest=None, after=None))

    def test_lowest_value(self):
        values = iter([8, 5, 2])
        with patch.object(service, "gpu_free", lambda: next(values, 6) * service.GIB):
            meter = service.Meter("cuda")
            meter.start()
            time.sleep(1.2)
            report = meter.finish()
        self.assertEqual(report["gpu_free_gib"], dict(before=8, lowest=2, after=6))


class StabilityToolTests(unittest.TestCase):
    """The verdict of examples/stability.py. The worker only pretends here."""

    def verdict(self, trouble=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)

        def serve(queue, runs, cfg, drain):
            counts = Counter()
            for number in range(14):
                job, special = queue.claim(), number == 9
                if trouble == "failure" and special:
                    counts[queue.fail(job, "no_text", "text", retry=False)] += 1
                    continue
                if trouble == "retry" and special:
                    queue.fail(job, "gpu_error", "text", retry=True)
                    job = queue.claim()
                word = dict(text="word", start_sample=0, end_sample=1, speaker_id=None)
                if trouble in word and special:
                    word[trouble] = "other"
                (runs / job["id"]).mkdir(parents=True)
                write(runs / job["id"] / "session.json", {"words": [word]})
                free = 4 - number / 10 * (trouble == "memory")
                metrics = dict(
                    processing_seconds=1.0,
                    stage_seconds={"asr": 1.0},
                    gpu_peak_gib={"align_hi": 1 + number / 10},
                    gpu_free_gib=dict(before=free, lowest=free - 2, after=free),
                )
                counts[queue.finish(job, "review_required", metrics=metrics)] += 1
            return dict(counts)

        arguments = ["stability.py", "--jobs", "14"]
        for name in ("queue", "runs"):
            arguments += [f"--{name}", str(root / name)]
        for name, languages in (("a", "hi,en"), ("b", "en")):
            (root / f"{name}.wav").write_text(name)
            arguments.append(f"{root}/{name}.wav={languages}")
        output = io.StringIO()
        script = Path(__file__).resolve().parents[1] / "examples/stability.py"
        with patch.object(sys, "argv", arguments), patch.object(px, "serve", serve):
            with redirect_stdout(output):
                failed = runpy.run_path(str(script))["main"]()
        report = read(root / "runs/report.json")
        self.assertEqual(failed, bool(report["problems"]))
        self.assertEqual(report["gpu_peak_gib"], {"align_hi": 2.3})
        return output.getvalue().splitlines()[-1]

    def test_verdict(self):
        cases = {
            None: "STABLE",
            "failure": "NOT STABLE: not every job was completed",
            "retry": "NOT STABLE: a job needed a second attempt",
            "text": "NOT STABLE: b gave different results",
            "start_sample": "NOT STABLE: b gave different results",
            "speaker_id": "NOT STABLE: b gave different results",
            "memory": "NOT STABLE: gpu_free_gib shrinks from job to job",
        }
        for trouble, expected in cases.items():
            with self.subTest(trouble):
                self.assertEqual(self.verdict(trouble), expected)


class SignalTests(WorkerTests):
    """The worker itself is stopped or killed from outside."""

    def start(self):
        process = mp.get_context("spawn").Process(target=serve, args=(self.root, self.cfg, False))
        process.start()
        self.addCleanup(process.join)
        self.addCleanup(process.kill)
        return process

    def wait(self, condition, what):
        end = time.monotonic() + 40
        while not condition():
            self.assertLess(time.monotonic(), end, what)
            time.sleep(0.02)

    def test_orderly_stop_returns_the_job(self):
        key = self.submit(1)
        self.trouble(1, "c002", "slow")
        process = self.start()
        self.wait((self.root / "reached").exists, "no window reached")
        os.kill(process.pid, signal.SIGTERM)
        process.join(40)
        self.assertEqual(process.exitcode, 128 + signal.SIGTERM)
        job = self.job(key)
        self.assertEqual((job["state"], job["attempts"], job["errors"]), ("queued", 0, []))
        self.assertNoLeftovers()
        self.assertEqual(self.drain(), {"review_required": 1})
        self.assertEqual(self.lines("decoded.txt").count("1-c001"), 1)

    def test_killed_supervisor(self):
        key = self.submit(1)
        self.trouble(1, "c002", "slow")
        process = self.start()
        self.wait((self.root / "reached").exists, "no window reached")
        engine = int(self.lines("loaded.txt")[0])
        process.kill()
        process.join()
        self.assertEqual(self.job(key)["state"], "processing")

        def gone():
            try:
                os.kill(engine, 0)
            except ProcessLookupError:
                return True

        self.wait(gone, "The engine outlived its supervisor")
        self.assertEqual(self.drain(), {"review_required": 1})
        self.assertEqual([e["kind"] for e in self.job(key)["errors"]], ["crashed"])

    def test_waiting_worker_takes_a_new_recording(self):
        process = self.start()
        status = self.queue.folder / "worker.json"
        self.wait(lambda: status.exists() and read(status)["state"] == "ready", "not ready")
        for number in (1, 2):
            key = self.submit(number, ["en"])
            self.wait(lambda: self.job(key)["state"] == "review_required", "no result")
            # The model was there before the recording, so this one did not wait for it.
            self.assertEqual(self.job(key)["metrics"]["model_load_seconds"], 0)
        self.assertEqual(len(self.lines("loaded.txt")), 1)
        os.kill(process.pid, signal.SIGTERM)
        process.join(40)
        self.assertNoLeftovers()

    def test_cancel_a_running_job(self):
        first, second = self.submit(1), self.submit(2)
        self.trouble(1, "c002", "slow")
        process = self.start()
        self.wait((self.root / "reached").exists, "no window reached")
        with self.assertRaisesRegex(RuntimeError, "Another worker"):
            serve(self.root, self.cfg)
        self.assertEqual(self.queue.cancel(first), "requested")
        self.wait(lambda: self.job(second)["state"] == "review_required", "second job")
        self.assertEqual(self.job(first)["state"], "cancelled")
        self.assertEqual(self.job(first)["errors"], [])
        self.assertEqual(len(self.lines("loaded.txt")), 1)
        os.kill(process.pid, signal.SIGTERM)
        process.join(40)
        self.assertNoLeftovers()


for name in [n for n in vars(WorkerTests) if n.startswith("test_")]:
    # The signal tests share the helpers, not the tests.
    setattr(SignalTests, name, None)
del name


if __name__ == "__main__":
    unittest.main()
