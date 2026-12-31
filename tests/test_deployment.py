"""Validate container boundaries and CLI arguments without running Docker."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from parrotletx.__main__ import parser


class ImageTests(unittest.TestCase):
    def test_every_copied_file_reaches_the_build(self):
        root = Path(__file__).resolve().parents[1]
        allowed = {x[1:] for x in (root / ".dockerignore").read_text().split() if x[0] == "!"}
        lines = (root / "Dockerfile").read_text().splitlines()
        copied = {name for x in lines if x.startswith("COPY ") for name in x.split()[1:-1]}
        self.assertIn("deploy/speaker.lock", copied)
        for name in copied:
            with self.subTest(name=name):
                self.assertTrue((root / name).exists())
                self.assertIn(name + "/" * (root / name).is_dir(), allowed)
        for profile in (root / "configs").glob("*.yaml"):
            self.assertIn(f"configs/{profile.name}", allowed)


class WorkflowTests(unittest.TestCase):
    def test_workflow_file_can_be_read(self):
        path = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
        jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
        steps = [step for job in jobs.values() for step in job["steps"]]
        self.assertTrue(steps and all(("run" in s) != ("uses" in s) for s in steps))
        self.assertTrue(any("deploy/speaker.lock" in s.get("run", "") for s in steps))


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
[[ -z "${FAKE_CALLS:-}" ]] || echo "$*" >> "$FAKE_CALLS"
if [[ "$1" == container ]]; then
  [[ -n "${FAKE_WORKER:-}" ]] || exit 1
  echo "$FAKE_WORKER"; exit 0
fi
if [[ "$1" == stop || "$1" == rm || "$1" == logs ]]; then exit 0; fi
if [[ "$*" == *" -d --name "* && -n "${FAKE_READY:-}" ]]; then echo '  "state": "ready",' > "$FAKE_READY"; fi
[[ -z "${FAKE_LOG:-}" ]] || echo run >> "$FAKE_LOG"
printf '%s\\0' "$@"
exit "${FAKE_STATUS:-0}"
""")
        fake.chmod(0o700)
        for name, body in (
            (
                "nvidia-smi",
                '[[ "$*" == *compute-apps* ]] && echo -n "${FAKE_BUSY:-}" || echo "${FAKE_GPU:-15000}"',
            ),
            ("free", 'echo "Mem: 15000 1 1 1 1 ${FAKE_RAM:-14000}"'),
        ):
            tool = self.root / name
            tool.write_text(f"#!/bin/bash\n{body}\n")
            tool.chmod(0o700)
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
            return cmd.stderr.decode()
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
        del self.env["PX_BATCH_SIZE"]
        helper = Path(__file__).resolve().parents[1] / "deploy/ec2.sh"
        for status in (0, 1, 3):
            env = {**self.env, "FAKE_STATUS": str(status)}
            done = subprocess.run(
                ["bash", str(helper), "asr", "sample"], capture_output=True, env=env
            )
            self.assertEqual(done.returncode, status)
            self.assertEqual(b"speech without text" in done.stderr, status == 3)

    def test_external_profile(self):
        profile = self.root / "my profile.yaml"
        profile.write_text("batch_size: 2")
        mount = f"type=bind,src={profile},dst=/config.yaml,readonly"
        self.env["PX_CONFIG"] = str(profile)
        for action in ("replay", "full", "control", "batch", "verify", "doctor"):
            with self.subTest(action=action):
                flags, args = self.invoke(action, *([] if action == "doctor" else ["sample"]))
                self.assertIn(mount, flags)
                self.assertEqual(args.config, Path("/config.yaml"))
        flags, args = self.invoke("asr", "sample")
        self.assertIn(mount, flags)
        self.assertEqual(args[1:], ["--checkpoint", "/asr", "--config", "/config.yaml", args[-1]])
        self.env["PX_BATCH_SIZE"] = "1"
        self.assertIn("--batch-size", self.invoke("asr", "sample")[1])
        for bad in ("relative.yaml", str(self.root / "none.yaml"), str(self.root)):
            self.env["PX_CONFIG"] = bad
            self.assertIn("absolute path", self.invoke("full", "sample", fail=True))
        del self.env["PX_CONFIG"]
        self.env["PX_TAG"] = "default"
        self.assertEqual(self.invoke("full", "sample")[1].config, Path("/app/configs/t4.yaml"))

    def test_languages(self):
        self.env["PX_LANGUAGES"] = "kn en"
        for action in ("replay", "full", "control", "batch", "verify"):
            with self.subTest(action=action):
                _, args = self.invoke(action, *([] if action == "verify" else ["sample"]))
                self.assertEqual(args.languages, ["kn", "en"])
        # The option takes several values, so nothing may follow it.
        self.assertEqual(self.invoke("asr", "sample")[1][-3:], ["--languages", "kn", "en"])
        for bad in ("hindi", "hi,en", "hi  en", " hi", "en; true"):
            with self.subTest(bad=bad):
                self.env["PX_LANGUAGES"] = bad
                self.assertIn("PX_LANGUAGES", self.invoke("full", "sample", fail=True))

    def run_helper(self, *args, **extra):
        helper = Path(__file__).resolve().parents[1] / "deploy/ec2.sh"
        env = {**self.env, "PX_QUEUE": str(self.root / "queue"), **extra}
        return subprocess.run(["bash", str(helper), *args], capture_output=True, text=True, env=env)

    def test_queue_commands_need_no_gpu_and_no_model(self):
        # They must work while a worker uses the GPU and all of its memory.
        busy = dict(FAKE_BUSY="4242", FAKE_GPU="100", PX_LANGUAGES="hi en")
        done = self.run_helper("submit", "sample", **busy)
        self.assertEqual(done.returncode, 0, done.stderr)
        flags = done.stdout.split("\0")[:-1]
        self.assertFalse({"--gpus", "HF_TOKEN", "/models", "/asr"} & set(flags))
        self.assertEqual(flags[flags.index("--network") + 1], "none")
        self.assertIn(f"type=bind,src={self.inputs},dst=/audio,readonly", flags)
        args = parser().parse_args(flags[flags.index("local-test") + 1 :])
        self.assertEqual((args.audio, args.languages), (["/audio/sample.wav"], ["hi", "en"]))
        self.assertFalse(args.again)
        self.assertEqual((self.root / "queue").stat().st_mode & 0o777, 0o700)
        self.assertIn("--again", self.run_helper("submit", "sample", PX_AGAIN="1").stdout)
        for action in (["jobs"], ["jobs", "--json"], ["cancel", "sample-1a2b3c4d"]):
            done = self.run_helper(*action, **busy)
            self.assertEqual(done.returncode, 0, done.stderr)
            flags = done.stdout.split("\0")[:-1]
            self.assertEqual(
                parser().parse_args(flags[flags.index("local-test") + 1 :]).command, action[0]
            )
        for bad in (["submit"], ["submit", "../sample"], ["submit", "missing"]):
            self.assertNotEqual(self.run_helper(*bad).returncode, 0)
        self.assertIn("no queue", self.run_helper("jobs", PX_QUEUE=str(self.root / "none")).stderr)

    def test_worker_starts_once_and_waits_until_it_is_ready(self):
        calls, queue = self.root / "calls", self.root / "queue"
        extra = dict(FAKE_CALLS=str(calls), FAKE_READY=str(queue / "worker.json"))
        done = self.run_helper("worker", **extra)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("ready after", done.stdout)
        (started,) = [x for x in calls.read_text().splitlines() if " -d " in x]
        self.assertNotIn("--rm", started)
        self.assertIn("--name parrotletx-worker", started)
        for part in ("--network none", "--read-only", "--gpus device=0", "--memory 13g"):
            self.assertIn(part, started)
        for mount in (f"src={self.inputs},dst=/audio,readonly", f"src={queue},dst=/queue"):
            self.assertIn(mount, started)
        args = parser().parse_args(started.split("local-test ")[1].split())
        self.assertEqual((args.command, args.drain), ("worker", False))
        self.assertEqual(args.config, Path("/app/configs/clinic.yaml"))
        self.assertEqual((args.queue, args.runs), (Path("/queue"), Path("/runs")))
        done = self.run_helper("worker", FAKE_WORKER="true")
        self.assertIn("already running", done.stderr)
        self.assertEqual(done.returncode, 1)
        # A container that ended is replaced. One that never becomes ready is reported.
        done = self.run_helper("worker", **{**extra, "FAKE_WORKER": "false"})
        self.assertIn("rm parrotletx-worker", calls.read_text())
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("did not start", self.run_helper("worker").stderr)
        self.assertIn("Another process", self.run_helper("worker", FAKE_BUSY="42").stderr)
        calls.unlink()
        self.assertEqual(self.run_helper("stop", FAKE_CALLS=str(calls)).returncode, 0)
        self.assertEqual(calls.read_text().split("\n")[0], "stop -t 60 parrotletx-worker")

    def test_stability_run(self):
        done = self.run_helper("stability", "sample=hi,en", "sample=kn", PX_JOBS="7")
        self.assertEqual(done.returncode, 0, done.stderr)
        flags = done.stdout.split("\0")[:-1]
        rest = flags[flags.index("local-test") + 1 :]
        self.assertEqual(
            rest[:3],
            ["/app/examples/stability.py", "/audio/sample.wav=hi,en", "/audio/sample.wav=kn"],
        )
        self.assertEqual(rest[rest.index("--jobs") + 1], "7")
        self.assertEqual(rest[rest.index("--config") + 1], "/app/configs/clinic.yaml")
        self.assertIn("/runs/v041-full-{name}/session.json", rest)
        self.assertTrue((self.root / "out/stability-test").is_dir())
        for bad in ([], ["sample"], ["sample=xx"], ["missing=en"], ["a/b=en"]):
            with self.subTest(bad=bad):
                self.assertNotEqual(self.run_helper("stability", *bad).returncode, 0)

    def test_capacity_checks_are_independent(self):
        cases = (
            ({"FAKE_BUSY": "4242"}, "Another process", None),
            ({"FAKE_GPU": "9000"}, "9000 MiB free, 12288", None),
            ({"FAKE_RAM": "3000"}, "3000 MiB of memory available, 10240", None),
            ({"FAKE_GPU": "9000", "FAKE_RAM": "3000"}, "9000 MiB free", "3000 MiB of memory"),
            ({"FAKE_GPU": "[N/A]", "FAKE_RAM": "3000"}, "cannot be queried", "3000 MiB of memory"),
            ({"PX_MIN_GPU_MIB": "x"}, "whole MiB", None),
            ({"PX_MEMORY": "lots"}, "PX_MEMORY", None),
        )
        base = dict(self.env)
        for extra, *messages in cases:
            self.env = {**base, **extra}
            for action in ("full", "asr"):
                with self.subTest(extra=extra, action=action):
                    error = self.invoke(action, "sample", fail=True)
                    self.assertTrue(all(m in error for m in messages if m), error)
            # Nothing was started, so no output directory was reserved.
            self.assertFalse((self.root / "out/test-full-sample").exists())
        self.env = {**base, "FAKE_BUSY": "4242", "PX_ALLOW_SHARED_GPU": "1"}
        self.invoke("full", "sample")
        # Replay does not load the recognizer. It needs an idle device, not 12 GiB.
        self.env = {**base, "FAKE_GPU": "5000", "FAKE_RAM": "5000"}
        self.invoke("replay", "sample")

    def test_memory_limit_and_graceful_stop(self):
        for action in ("asr", "full", "verify"):
            flags, _ = self.invoke(action, "sample")
            self.assertEqual(flags[flags.index("--memory") + 1], "13g")
            self.assertEqual(flags[flags.index("--memory-swap") + 1], "13g")
            self.assertEqual(flags[flags.index("--stop-timeout") + 1], "30")

    def test_incomplete_run_does_not_stop_the_queue(self):
        (self.inputs / "second.wav").touch()
        helper = Path(__file__).resolve().parents[1] / "deploy/ec2.sh"
        for status, runs in ((3, 2), (1, 1)):
            log = self.root / f"log{status}"
            env = {**self.env, "FAKE_STATUS": str(status), "FAKE_LOG": str(log)}
            env["PX_TAG"] = f"s{status}"
            cmd = subprocess.run(
                ["bash", str(helper), "full", "sample", "second"], capture_output=True, env=env
            )
            self.assertEqual(cmd.returncode, status)
            self.assertEqual(len(log.read_text().splitlines()), runs)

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
            if action == "verify":
                # The profile decides which models are checked.
                self.assertEqual(args.assets, [])
            else:
                self.assertIsNone(args.chunks)
                self.assertEqual(args.batch_size, {"control": 1, "batch": 2}.get(action))
                self.assertEqual(args.vad, "energy" if action == "control" else None)
                # The control has no speech detector, so it cannot look for quiet voices.
                self.assertEqual(args.quiet_speech, False if action == "control" else None)
