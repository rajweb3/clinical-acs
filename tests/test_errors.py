"""Messages stay useful without repeating paths, transcripts or third-party text."""

import ast
import errno
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import parrotletx as px
from parrotletx import __main__ as cli
from parrotletx import resources
from parrotletx.errors import (
    PACKAGE,
    REASONS,
    ModelFileError,
    StageError,
    StageTimeout,
    WindowFailure,
    explain,
    kind_of,
)
from parrotletx.models import verify
from parrotletx.storage import write

SECRET = "patient-name"


def caught(action):
    try:
        action()
    except Exception as exc:
        return exc
    raise AssertionError("expected an exception")


class ExplainTests(unittest.TestCase):
    def test_own_message_is_kept(self):
        exc = caught(lambda: px.Settings(failure_policy="ignore"))
        self.assertEqual(explain(exc), "Use failure_policy strict or partial")
        self.assertIn("c002: Token limit", str(WindowFailure({"c002": "token_limit"})))

    def test_foreign_text_is_never_kept(self):
        def foreign():
            raise ValueError(SECRET)

        self.assertIsNone(explain(caught(foreign)))
        # Same built-in type and our own frame, but raised by the interpreter with user data.
        with patch("parrotletx.models.location", side_effect=foreign):
            self.assertIsNone(explain(caught(lambda: verify(px.Settings(), "hi"))))
        with patch("parrotletx.evaluation._normalized", int):
            from parrotletx.evaluation import evaluate

            exc = caught(lambda: evaluate({"transcript": "a"}, {"transcript": SECRET}))
            self.assertIn(SECRET, str(exc))
            self.assertIsNone(explain(exc))
        hint = explain(caught(lambda: json.loads(SECRET)))
        self.assertIn("Invalid JSON", hint)
        self.assertNotIn(SECRET, hint)
        hint = explain(caught(lambda: open(f"/missing/{SECRET}")))
        self.assertNotIn(SECRET, hint)

    def test_every_dynamic_message_is_reviewed(self):
        """A new value inside a raised message needs a decision that it cannot be private."""
        reviewed = {
            "MODEL_ID",
            "field.name",
            "key",
            "name",
            "stage",
            # One of the fixed job states.
            "state",
            "resume",
            "message",
            "process.exitcode",
            "-process.exitcode",
            "body['error']",
            "body['location']",
        }
        found = set()
        for path in PACKAGE.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Raise):
                    for part in ast.walk(node):
                        if isinstance(part, ast.FormattedValue):
                            found.add(ast.unparse(part.value))
        self.assertEqual(found - reviewed, set())


class KindTests(unittest.TestCase):
    def test_kinds_for_programs(self):
        named = type("AcceleratorError", (RuntimeError,), {})
        memory = type("OutOfMemoryError", (RuntimeError,), {})
        for exc, expected in (
            (memory("CUDA out of memory"), "out_of_memory"),
            (MemoryError(), "out_of_memory"),
            (named("CUDA error: illegal memory access"), "gpu_error"),
            (RuntimeError("CUDA error: device-side assert triggered"), "gpu_error"),
            (RuntimeError("cuDNN error: CUDNN_STATUS_NOT_INITIALIZED"), "gpu_error"),
            # The driver reports missing memory in this form before PyTorch can allocate.
            (named("CUDA error: out of memory"), "out_of_memory"),
            (RuntimeError("CUDA error: out of memory"), "out_of_memory"),
            (OSError(errno.ENOSPC, "x"), "disk_full"),
            (OSError(errno.EIO, "x"), "internal"),
            (WindowFailure({"c002": "token_limit"}), "no_text"),
            (ModelFileError("x"), "model_files"),
            (subprocess.CalledProcessError(1, "ffmpeg"), "invalid_input"),
            (ImportError(), "configuration"),
            (StageError("x", stage="asr", kind="timeout"), "timeout"),
            # A wrong setting or a bug is never taken for a memory problem.
            (ValueError("batch_size"), "internal"),
            (KeyError("memory"), "internal"),
        ):
            with self.subTest(exc=repr(exc)):
                self.assertEqual(kind_of(exc), expected)
        self.assertTrue(
            issubclass(StageTimeout, TimeoutError) and issubclass(ModelFileError, ValueError)
        )
        for exc, hint in (
            (named(f"CUDA error: out of memory {SECRET}"), "GPU memory exhausted"),
            (RuntimeError(f"CUDA error: {SECRET}"), "The GPU reported an error"),
            (OSError(errno.ENOSPC, SECRET), "The disk is full"),
        ):
            with self.subTest(hint):
                self.assertIn(hint, explain(exc))
                self.assertNotIn(SECRET, explain(exc))


class CommandTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / SECRET
        self.root.mkdir()
        self.audio = self.root / "a.wav"
        with wave.open(str(self.audio), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(b"\1\0" * 32000)
        self.chunks = self.root / "c.json"
        self.chunks.write_text(json.dumps([dict(chunk_start=0, chunk_end=1, text=SECRET)]))

    def call(self, *args):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with patch.object(sys, "argv", ["parrotletx", *map(str, args)]):
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    cli.main()
                except SystemExit as exc:
                    code = exc.code
        self.assertNotIn(SECRET, err.getvalue())
        return code, out.getvalue(), err.getvalue()

    def replay(self, out, *extra, source=None):
        return self.call(
            *("run", self.audio, "--chunks", source or self.chunks, "--device", "cpu"),
            *("--no-align", "--no-diarize", "--out", out, *extra),
        )

    def test_actionable_messages(self):
        out = self.root / "run"
        self.assertEqual(self.replay(out)[0], 0)
        self.assertIn("use --resume", self.replay(out)[2])
        public = self.root / "public"
        public.mkdir()
        public.chmod(0o755)
        self.assertIn("mode 0700", self.replay(public)[2])
        broken = self.root / "broken.wav"
        broken.write_text(SECRET)
        self.assertIn("FFmpeg could not decode", self.call("inspect", broken)[2])
        self.assertIn("missing", self.call("inspect", self.root / "none.wav")[2])

    def test_partial_run_has_its_own_exit_status(self):
        partial = self.root / "partial.json"
        row = dict(chunk_id="c001", start_seconds=0, end_seconds=1, text="one")
        gap = dict(chunk_id="c002", start_seconds=1, end_seconds=2, reason="token_limit")
        partial.write_text(
            json.dumps(dict(status="incomplete", chunks=[row], failed_intervals=[gap]))
        )
        out = self.root / "run"
        self.assertIn("failed intervals", self.replay(self.root / "strict", source=partial)[2])
        code, text, _ = self.replay(out, "--failure-policy", "partial", source=partial)
        self.assertEqual(code, cli.INCOMPLETE)
        self.assertEqual(json.loads(text)["status"], "incomplete")
        code, _, err = self.call("check-run", out)
        self.assertEqual(code, 1)
        self.assertIn("incomplete", err)
        code, text, _ = self.call("check-run", out, "--allow-incomplete")
        self.assertEqual((code, json.loads(text)["complete"]), (0, False))
        report = json.loads(self.call("inspect", self.audio, partial)[1])
        self.assertEqual(report["failed_intervals"], 1)

    def test_queue_commands(self):
        queue = self.root / "queue"
        code, text, _ = self.call("submit", self.audio, "--queue", queue, "--languages", "hi", "en")
        (key,) = json.loads(text)["submitted"]
        self.assertEqual(code, 0)
        code, _, error = self.call(
            "submit", self.audio, "--queue", queue, "--languages", "hi", "en"
        )
        self.assertEqual(code, 1)
        self.assertIn("already in the queue with state queued", error)
        text = self.call("jobs", "--queue", queue)[1]
        self.assertIn("worker: not running\n", text)
        write(queue / "worker.json", {"state": "stopped", "message": "The reason"})
        self.assertIn("worker: not running. The reason\n", self.call("jobs", "--queue", queue)[1])
        self.assertRegex(text, rf"queued +- +-  hi en +{key}\n")
        listed = json.loads(self.call("jobs", "--queue", queue, "--json")[1])
        self.assertEqual((listed["jobs"][0]["id"], listed["worker"]["state"]), (key, "not running"))
        self.assertEqual(
            json.loads(self.call("cancel", key, "--queue", queue)[1])["state"], "cancelled"
        )
        self.assertEqual(self.call("cancel", key, "--queue", queue)[0], 1)
        with patch.object(cli, "serve", return_value={"failed": 1, "incomplete": 1}) as serve:
            arguments = ("worker", "--queue", queue, "--runs", self.root / "runs", "--drain")
            self.assertEqual(self.call(*arguments)[0], 1)
            serve.return_value = {"incomplete": 1, "review_required": 2}
            self.assertEqual(self.call(*arguments)[0], cli.INCOMPLETE)
            serve.return_value = {"review_required": 2}
            self.assertEqual(self.call(*arguments)[0], 0)
            self.assertTrue(serve.call_args.kwargs["drain"])

    def test_doctor_reports_each_problem(self):
        gib = resources.GIB
        with (
            patch.object(cli, "software", return_value={"torch": None}),
            patch.object(resources, "host_free", return_value=2 * gib),
        ):
            code, text, _ = self.call("doctor", "--device", "cpu")
            self.assertEqual((code, json.loads(text)["ready"]), (0, True))
            self.assertEqual(json.loads(text)["free_ram_gib"], 2)
            profile = Path(__file__).parents[1] / "configs/t4.yaml"
            code, text, _ = self.call("doctor", "--config", profile)
            self.assertEqual(code, 1)
            problems = " ".join(json.loads(text)["problems"])
            self.assertIn("2.0 GiB host memory free, 10 GiB required", problems)
            self.assertIn("PyTorch is not installed", problems)


class ResourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "meminfo").write_text("MemTotal: 16000000 kB\nMemAvailable: 8388608 kB\n")

    def free(self):
        return resources.host_free(self.root, self.root) / resources.GIB

    def test_container_limit_applies(self):
        self.assertEqual(self.free(), 8)
        gib = resources.GIB
        (self.root / "memory.current").write_text(str(5 * gib))
        (self.root / "memory.stat").write_text(f"anon 1\ninactive_file {2 * gib}\n")
        (self.root / "memory.max").write_text("max\n")
        self.assertEqual(self.free(), 8)
        (self.root / "memory.max").write_text(str(6 * gib))
        self.assertEqual(self.free(), 3)
        self.assertIsNone(resources.host_free(self.root / "none", self.root))

    def test_checks_are_independent(self):
        gib = resources.GIB
        cfg = px.Settings(asr_min_free_gpu_gib=12, asr_min_free_ram_gib=10)
        for gpu, ram, expected in (
            (13, 11, []),
            (7, 11, ["GPU memory"]),
            (13, 9, ["host memory"]),
            (7, 9, ["GPU memory", "host memory"]),
            (None, 9, ["CUDA unavailable", "host memory"]),
            (13, None, []),
        ):
            with (
                self.subTest(gpu=gpu, ram=ram),
                patch.object(resources, "gpu_free", return_value=gpu and gpu * gib),
                patch.object(resources, "host_free", return_value=ram and ram * gib),
            ):
                _, problems = resources.survey(cfg)
                self.assertEqual(len(problems), len(expected))
                self.assertTrue(all(e in p for e, p in zip(expected, problems)))
                # Without a configured limit only a missing GPU stops a recognizer.
                _, problems = resources.survey(px.Settings())
                self.assertEqual(problems != [], gpu is None)

    def test_limits_are_validated(self):
        for value in (-1, True, float("nan"), float("inf"), "12"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                px.Settings(asr_min_free_ram_gib=value)
        profile = px.Settings.load(Path(__file__).parents[1] / "configs/t4.yaml")
        self.assertEqual((profile.failure_policy, profile.batch_size), ("strict", 1))
        self.assertEqual(profile.precision, "bfloat16")
        self.assertEqual(profile.asr_min_free_gpu_gib, 12)

    def test_reason_codes_are_stable(self):
        self.assertEqual(set(REASONS), {"empty_transcript", "token_limit", "non_finite_scores"})


if __name__ == "__main__":
    os.umask(0o077)
    unittest.main()
