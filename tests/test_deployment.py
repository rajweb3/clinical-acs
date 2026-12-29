"""Validate container boundaries and CLI arguments without running Docker."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from parrotletx.__main__ import parser


@unittest.skipUnless(shutil.which("flock") and shutil.which("bash"), "Linux deployment tools")
class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inputs = self.root / "input data"
        self.inputs.mkdir()
        for suffix in (".wav", ".json"):
            (self.inputs / ("sample" + suffix)).touch()
        fake = self.root / "docker"
        fake.write_text("""#!/bin/bash
printf '%s\\0' "$@"
""")
        fake.chmod(0o700)
        self.env = dict(
            PATH=f"{self.root}:" + os.environ["PATH"],
            HOME=str(self.root),
            PX_IMAGE="local-test",
            PX_TAG="test",
            PX_DATA=str(self.inputs),
            PX_RUNS=str(self.root / "out"),
        )

    def invoke(self, *args, fail=False):
        helper = Path(__file__).resolve().parents[1] / "deploy/ec2.sh"
        cmd = subprocess.run(["bash", str(helper), *args], capture_output=True, env=self.env)
        if fail:
            self.assertNotEqual(cmd.returncode, 0)
            self.assertEqual(cmd.stdout, b"")
            return
        self.assertEqual(cmd.returncode, 0, cmd.stderr)
        flags = cmd.stdout.decode().split("\0")[:-1]
        image = flags.index("local-test")
        if args[0] == "asr":
            return flags[:image], flags[image + 1 :]
        return flags[:image], parser().parse_args(flags[image + 1 :])

    def test_persistent_asr(self):
        (self.inputs / "second.wav").touch()
        flags, args = self.invoke("asr", "sample", "second")
        self.assertEqual(
            args,
            [
                "/app/examples/reuse_model.py",
                "--checkpoint",
                "/asr",
                "--batch-size",
                "1",
                "/input-0.wav",
                "/input-1.wav",
            ],
        )
        self.assertEqual(flags[flags.index("--entrypoint") + 1], "python")
        self.assertEqual(flags[flags.index("--network") + 1], "none")
        self.assertNotIn("HF_TOKEN", flags)
        self.assertIn("--read-only", flags)
        self.assertEqual(len([f for f in flags if f.startswith("type=bind")]), 3)
        self.assertTrue(all(f.endswith(",readonly") for f in flags if f.startswith("type=bind")))
        self.env["PX_BATCH_SIZE"] = "2"
        self.assertEqual(self.invoke("asr", "sample")[1][4], "2")
        self.invoke("asr", "sample", "missing", fail=True)
        self.env["PX_BATCH_SIZE"] = "0"
        self.invoke("asr", "sample", fail=True)

    def test_model_fetch_is_separate(self):
        flags, args = self.invoke("fetch", "hi", "en", "pyannote")
        self.assertEqual(args.assets, ["hi", "en", "pyannote"])
        self.assertIn("HF_TOKEN", flags)
        self.assertNotIn(str(self.inputs), " ".join(flags))
        self.assertNotIn("/output", " ".join(flags))

    def test_replay_mounts_and_resume(self):
        flags, args = self.invoke("replay", "sample")
        self.assertEqual(args.chunks, "/chunks.json")
        self.assertNotIn("HF_TOKEN", flags)
        self.assertEqual(flags[flags.index("--network") + 1], "none")
        self.assertIn("--read-only", flags)
        self.assertNotIn("/asr", " ".join(flags))
        target = self.root / "out/test-replay-sample"
        self.assertEqual(target.stat().st_mode & 0o777, 0o700)
        self.assertIn(f"type=bind,src={target},dst=/output", flags)
        self.assertEqual(args.out, Path("/output"))
        for name, mount in (("sample.wav", "input.wav"), ("sample.json", "chunks.json")):
            self.assertIn(f"type=bind,src={self.inputs / name},dst=/{mount},readonly", flags)
        (target / "run.json").write_text("{}")
        self.invoke("replay", "sample", fail=True)
        self.env["PX_RESUME"] = "1"
        self.assertTrue(self.invoke("replay", "sample")[1].resume)

    def test_offline_actions(self):
        self.invoke("replay", "../sample", fail=True)
        for action in ("control", "full", "batch", "verify"):
            flags, args = self.invoke(action, "sample")
            self.assertIn(f"type=bind,src={self.inputs}/model,dst=/asr,readonly", flags)
            self.assertEqual(args.asr_dir, "/asr")
            self.assertNotIn("HF_TOKEN", flags)
            self.assertEqual(flags[flags.index("--network") + 1], "none")
            if action != "verify":
                self.assertIsNone(args.chunks)
                self.assertEqual(args.batch_size, {"control": 1, "batch": 2}.get(action))
                self.assertEqual(args.vad, "energy" if action == "control" else None)
