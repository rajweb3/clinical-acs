"""Messages stay useful without repeating paths, transcripts or third-party text."""

import ast
import io
import json
import os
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
from parrotletx.errors import PACKAGE, REASONS, WindowFailure, explain
from parrotletx.models import verify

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
