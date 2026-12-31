"""Built-in recognizer, model verification and crash recovery in real worker processes.

Each class builds a miniature random model in a temporary directory. The shipped model lock
must reject it, so the tests pin it in a temporary copy of the package. The repository and
the installed package are only read. No weight or altered checksum is stored.
"""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

import parrotletx as px
from parrotletx.errors import WindowFailure
from parrotletx.schema import RATE
from parrotletx.vads.windows import energy_windows

PACKAGE = Path(px.__file__).resolve().parent
BASE = {
    "device": "cpu",
    "precision": "float32",
    "vad": "energy",
    "alignment": "none",
    "diarization": "none",
    "max_tokens": 2,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def flip(path):
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "optional speech models")
class WorkerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from test_public_native import tiny_snapshot

        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name).resolve()
        cls.original = {p: sha256(p) for p in PACKAGE.rglob("*") if p.suffix in (".py", ".json")}
        cls.copy = cls.root / "copy"
        shutil.copytree(
            PACKAGE, cls.copy / "parrotletx", ignore=shutil.ignore_patterns("__pycache__")
        )
        cls.model = cls.root / "model"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            tiny_snapshot(cls.model)
        cls.trust(cls.copy, cls.model)
        cls.profile = cls.settings("profile.yaml")

    @classmethod
    def tearDownClass(cls):
        changed = [p.name for p, digest in cls.original.items() if sha256(p) != digest]
        assert not changed, f"The tested package was modified: {changed}"

    @staticmethod
    def trust(copy, model, prompt=True):
        """Pin the miniature model, in the temporary package copy only."""
        assert PACKAGE not in (copy, copy / "parrotletx")
        path = copy / "parrotletx/models.lock.json"
        lock = load(path)
        files = {
            f.relative_to(model).as_posix(): {"size": f.stat().st_size, "sha256": sha256(f)}
            for f in model.rglob("*")
            if f.is_file()
        }
        lock["parrotlet"] = {"id": "fixture", "revision": "tiny", "files": files}
        path.write_text(json.dumps(lock))
        if prompt:
            source = copy / "parrotletx/asr/native.py"
            line = f'SOURCE_DIGEST = "{sha256(model / "modelling_speech-llm.py")}"'
            source.write_text(re.sub(r'SOURCE_DIGEST = "\w+"', line, source.read_text()))

    @classmethod
    def settings(cls, name, **changes):
        path = cls.root / name
        path.write_text("\n".join(f"{k}: {v}" for k, v in {**BASE, **changes}.items()))
        return path

    @classmethod
    def environment(cls, package=None):
        return {
            **os.environ,
            "PYTHONPATH": str(package or cls.copy),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "2",
        }

    @classmethod
    def cli(cls, *args, package=None):
        done = subprocess.run(
            [sys.executable, "-m", "parrotletx", *map(str, args)],
            capture_output=True,
            text=True,
            env=cls.environment(package),
            timeout=120,
        )
        return done.returncode, done.stderr

    @classmethod
    def arguments(cls, audio, out, profile=None, model=None):
        return [
            *("run", cls.root / audio, "--config", profile or cls.profile),
            *("--asr-dir", model or cls.model, "--out", cls.root / out),
        ]

    def assertNoPrivateAudio(self, out):
        self.assertEqual(list((self.root / out).glob(".worker-*")), [])

    @classmethod
    def sound(cls, name, seconds):
        """A different pitch every 26 s with a short gap, so energy cuts are predictable."""
        t = np.arange(seconds * RATE) / RATE
        audio = np.random.default_rng(5).normal(0, 0.003, len(t))
        for n in range(seconds // 26 + 1):
            part = slice(n * 26 * RATE, (n + 1) * 26 * RATE)
            pitch = (180, 700, 1900, 4200, 7000)[n % 5]
            audio[part] += 0.5 * np.sin(2 * np.pi * pitch * t[part])
            audio[max(0, part.start - 800) : part.start + 800] = 0
        with wave.open(str(cls.root / name), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", ""))
            stream.writeframes((audio.clip(-0.9, 0.9) * 32767).astype("<i2").tobytes())


class BuiltInRecognizerTests(WorkerCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.sound("a.wav", 60)

    def test_worker_and_api_agree(self):
        texts = []
        for size in (1, 2):
            profile = self.settings(f"batch{size}.yaml", batch_size=size)
            code, error = self.cli(*self.arguments("a.wav", f"batch{size}", profile))
            self.assertEqual(code, 0, error)
            session = load(self.root / f"batch{size}/session.json")
            stage = load(self.root / f"batch{size}/benchmark.json")["stages"]["asr"]
            self.assertEqual([x["provider"] for x in stage["loads"]], ["parrotlet"])
            self.assertEqual(session["provenance"]["asr"]["revision"], "tiny")
            self.assertEqual(self.cli("check-run", self.root / f"batch{size}")[0], 0)
            self.assertNoPrivateAudio(f"batch{size}")
            texts.append([c["text"] for c in session["chunks"]])
        program = (
            "import json, sys, parrotletx as px\n"
            "with px.load_model(sys.argv[1], config=sys.argv[2]) as m:\n"
            "    print(json.dumps([s['text'] for s in m.transcribe(sys.argv[3])['segments']]))\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", program, self.model, self.profile, self.root / "a.wav"],
            capture_output=True,
            text=True,
            env=self.environment(),
            timeout=120,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        texts.append(json.loads(done.stdout.splitlines()[-1]))
        self.assertEqual(texts[0], texts[1])
        self.assertEqual(texts[0], texts[2])

    def test_queue_worker_gives_the_same_sessions(self):
        self.sound("b.wav", 40)
        profile = self.settings("queue.yaml", script_lock="true")
        queue, runs = self.root / "queue", self.root / "queue-runs"
        wanted = [("a.wav", "hi en"), ("b.wav", "en"), ("a.wav", "en"), ("a.wav", "hi en")]
        keys = []
        for name, languages in wanted:
            arguments = ("submit", self.root / name, "--queue", queue)
            extra = ("--again", "--languages", *languages.split())
            done = subprocess.run(
                [sys.executable, "-m", "parrotletx", *map(str, (*arguments, *extra))],
                capture_output=True,
                text=True,
                env=self.environment(),
            )
            keys += json.loads(done.stdout)["submitted"]
        self.assertEqual(self.cli("submit", *arguments[1:], "--languages", "hi", "en")[0], 1)
        options = ("--config", profile, "--asr-dir", self.model, "--queue", queue, "--runs", runs)
        code, error = self.cli("worker", *options, "--drain")
        self.assertEqual(code, 0, error)
        same = ("chunks", "words", "transcript", "review_flags", "speech_regions", "summary")
        for number, ((name, languages), key) in enumerate(zip(wanted, keys)):
            with self.subTest(name=name, languages=languages, number=number):
                arguments = self.arguments(name, f"alone{number}", profile)
                code, error = self.cli(*arguments, "--languages", *languages.split())
                self.assertEqual(code, 0, error)
                alone, queued = (
                    load(self.root / folder / "session.json")
                    for folder in (f"alone{number}", f"queue-runs/{key}")
                )
                self.assertEqual([alone[k] for k in same], [queued[k] for k in same])
                self.assertEqual(alone["provenance"], queued["provenance"])
                self.assertEqual(self.cli("check-run", runs / key)[0], 0)
                self.assertNoPrivateAudio(f"queue-runs/{key}")

    def test_stability_example(self):
        self.sound("c.wav", 35)
        profile = self.settings("stability.yaml", script_lock="true")
        script = Path(__file__).resolve().parents[1] / "examples/stability.py"

        def run(name, reference):
            options = ("--jobs", 6, "--config", profile, "--asr-dir", self.model)
            folders = ("--queue", self.root / f"{name}-q", "--runs", self.root / name)
            recordings = [f"{self.root}/c.wav=hi,en", f"{self.root}/a.wav=en"]
            return subprocess.run(
                [sys.executable, str(script), *recordings, *map(str, (*options, *folders))]
                + ["--reference", str(reference)],
                capture_output=True,
                text=True,
                env=self.environment(),
                timeout=120,
            )

        done = run("steady", self.root / "none-{name}.json")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertTrue(done.stdout.rstrip().endswith("STABLE"))
        report = load(self.root / "steady/report.json")
        self.assertEqual(
            (report["states"], len(report["model_load_seconds"])), ({"review_required": 6}, 1)
        )
        first = next((self.root / "steady").glob("c-*/session.json"))
        (self.root / "ref").mkdir()
        shutil.copy(first, self.root / "ref/c.json")
        changed = load(first)
        changed["words"][0]["text"] = "other"
        (self.root / "ref/a.json").write_text(json.dumps(changed))
        done = run("changed", self.root / "ref/{name}.json")
        self.assertEqual(done.returncode, 1)
        self.assertIn("NOT STABLE: a differs from the reference", done.stdout)

    def test_corrupted_models_are_rejected(self):
        weights = "decoder/model.safetensors"
        cases = {
            "encoder": (lambda m: flip(m / "encoder/model.safetensors"), "integrity check failed"),
            "decoder": (lambda m: flip(m / weights), "integrity check failed"),
            "projector": (
                lambda m: flip(m / "projector/pytorch_model.bin"),
                "integrity check failed",
            ),
            "tokenizer": (lambda m: flip(m / "decoder/tokenizer.json"), "integrity check failed"),
            "truncated": (
                lambda m: (m / weights).write_bytes((m / weights).read_bytes()[:-1]),
                "wrong-sized",
            ),
            "missing": (lambda m: (m / "projector/config.json").unlink(), "Missing or"),
            "extra": (
                lambda m: shutil.copy(m / weights, m / "decoder/extra.safetensors"),
                "Unexpected inference file",
            ),
            "prompt": (lambda m: flip(m / "modelling_speech-llm.py"), "integrity check failed"),
        }
        program = "import sys, parrotletx as px; px.load_model(sys.argv[1], config=sys.argv[2])"
        for name, (damage, message) in cases.items():
            with self.subTest(name=name):
                model = self.root / f"bad-{name}"
                shutil.copytree(self.model, model)
                damage(model)
                code, error = self.cli("verify", "--asr-dir", model, "parrotlet")
                self.assertEqual(code, 1)
                self.assertIn(message, error)
                code, error = self.cli(*self.arguments("a.wav", f"out-{name}", model=model))
                self.assertEqual(code, 1)
                self.assertIn(message, error)
                self.assertFalse((self.root / f"out-{name}/session.json").exists())
                self.assertNoPrivateAudio(f"out-{name}")
                done = subprocess.run(
                    [sys.executable, "-c", program, model, self.profile],
                    capture_output=True,
                    text=True,
                    env=self.environment(),
                    timeout=120,
                )
                self.assertNotEqual(done.returncode, 0)
                self.assertIn(message, done.stderr)

    def test_shipped_controls_reject_the_miniature_model(self):
        code, _ = self.cli("verify", "--asr-dir", self.model, "parrotlet", package=PACKAGE.parent)
        self.assertEqual(code, 1)
        # The prompt has its own digest. Listing another source in the lock is not enough.
        model = self.root / "other-prompt"
        shutil.copytree(self.model, model)
        (model / "modelling_speech-llm.py").write_text(
            "def get_prompt(self):\n    return '<audio>'\n"
        )
        copy = self.root / "copy-prompt"
        shutil.copytree(self.copy, copy)
        self.trust(copy, model, prompt=False)
        arguments = self.arguments("a.wav", "prompt", model=model)
        code, error = self.cli(*arguments, package=copy)
        self.assertEqual(code, 1)
        self.assertIn("Unreviewed prompt source", error)
        # No window was decoded, so the message must not promise saved work.
        self.assertIn("Any finished windows are saved", error)


class CrashRecoveryTests(WorkerCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.sound("long.wav", 1000)
        code, error = cls.cli(*cls.arguments("long.wav", "whole"))
        assert code == 0, error
        cls.whole = load(cls.root / "whole/session.json")

    def start(self, out):
        """Start a run, wait for saved windows and return it with its worker process ID."""
        command = [sys.executable, "-m", "parrotletx", *self.arguments("long.wav", out)]
        job = subprocess.Popen(
            list(map(str, command)),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=self.environment(),
        )
        self.addCleanup(job.wait)
        self.addCleanup(job.kill)
        end = time.monotonic() + 90
        while len(self.windows(out)) < 3:
            self.assertIsNone(job.poll(), "The run ended before it could be interrupted")
            self.assertLess(time.monotonic(), end, "timed out")
            time.sleep(0.002)
        listing = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid=,command="], capture_output=True, text=True
        ).stdout
        rows = [line.split(None, 2) for line in listing.splitlines()]
        workers = [int(r[0]) for r in rows if r[1] == str(job.pid) and "spawn_main" in r[2]]
        self.assertEqual(len(workers), 1)
        return job, workers[0]

    def windows(self, out):
        return sorted((self.root / out / "asr-windows").glob("c*.json"))

    def test_every_process_killed_at_once(self):
        job, worker = self.start("crash")
        for pid in (job.pid, worker):
            os.kill(pid, signal.SIGKILL)
        job.wait(20)
        time.sleep(0.3)
        out = self.root / "crash"
        saved, total = len(self.windows("crash")), len(self.whole["chunks"])
        self.assertLess(saved, total)
        # No cleanup code could run, so the state is stale and the private audio remains.
        self.assertEqual(load(out / "state.json")["status"], "running")
        self.assertEqual(len(list(out.glob(".worker-*/audio.npy"))), 1)
        self.assertEqual(self.cli("check-run", out)[0], 1)
        for path in self.windows("crash"):
            self.assertIn("text", load(path)["data"])
        code, error = self.cli(*self.arguments("long.wav", "crash"), "--resume")
        self.assertEqual(code, 0, error)
        self.assertNoPrivateAudio("crash")
        self.assertEqual(list(out.rglob(".px-*")), [])
        bench = load(out / "benchmark.json")
        self.assertEqual(
            bench["stages"]["asr"]["windows"], {"planned": total, "reused": saved, "failed": 0}
        )
        self.assertIsNone(bench["speed_multiplier"])
        self.assertEqual(load(out / "session.json")["chunks"], self.whole["chunks"])
        self.assertEqual(self.cli("check-run", out)[0], 0)

    def test_killed_parent_or_worker(self):
        job, worker = self.start("parent")
        job.kill()
        job.wait(20)
        end = time.monotonic() + 15
        while list((self.root / "parent").glob(".worker-*")):
            self.assertLess(time.monotonic(), end, "The worker kept private audio")
            time.sleep(0.05)
        job, worker = self.start("worker")
        os.kill(worker, signal.SIGKILL)
        self.assertEqual(job.wait(30), 1)
        self.assertEqual(load(self.root / "worker/state.json")["status"], "failed")
        self.assertNoPrivateAudio("worker")
        path = self.windows("worker")[0]
        saved = load(path)
        saved["data"]["text"] += " altered"
        path.write_text(json.dumps(saved))
        code, error = self.cli(*self.arguments("long.wav", "worker"), "--resume")
        self.assertEqual(code, 1)
        self.assertIn("Damaged ASR window checkpoint", error)


class PartialSessionTests(WorkerCase):
    GOAL = ["ok", "token_limit", "ok", "empty_transcript", "ok"]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.sound("mixed.wav", 110)
        cls.teach()
        cls.trust(cls.copy, cls.model)

    @classmethod
    def teach(cls):
        """Fit the miniature model until real decoding gives good, endless and empty windows."""
        import torch
        from safetensors.torch import save_file

        from parrotletx.asr.native import load_native

        targets = [[5, 1], [6, 7, 6, 7], [7, 1], [1], [6, 1]]
        audio = px.load_audio(cls.root / "mixed.wav")
        clips = [audio[s.start : s.end] for s in energy_windows(audio)]
        assert len(clips) == len(targets)
        config = cls.model / "decoder/generation_config.json"
        generation = load(config)
        for name in ("forced_eos_token_id", "min_new_tokens"):
            generation.pop(name, None)
        config.write_text(json.dumps(generation))
        digest = sha256(cls.model / "modelling_speech-llm.py")
        with patch("parrotletx.asr.native.SOURCE_DIGEST", digest):
            asr = load_native(cls.model, px.Settings(**{**BASE, "max_tokens": 4}))

        def outcomes():
            result = []
            for clip in clips:
                try:
                    text = asr.transcribe_batch({"w": clip})["w"]
                    result.append("ok" if text else "empty_transcript")
                except WindowFailure as exc:
                    result.append(exc.failures["w"])
            return result

        inputs = []
        with torch.no_grad():
            # A random encoder barely reacts to sound. Let audio outweigh its position signal.
            asr.encoder.conv1.weight.mul_(30)
            asr.encoder.conv2.weight.mul_(30)
            for clip in clips:
                features = asr.extractor(
                    [clip],
                    sampling_rate=RATE,
                    padding="max_length",
                    max_length=30 * RATE,
                    return_tensors="pt",
                ).input_features
                hidden = asr.encoder(features).last_hidden_state
                frames = hidden.shape[1] // asr.k
                inputs.append(hidden[:, : frames * asr.k].reshape(1, frames, -1).clone())
            means = torch.stack([x.mean(1)[0] for x in inputs])
            _, size, axes = torch.linalg.svd(means - means.mean(0), full_matrices=False)
            rows = 2 * axes[:4] / size[:4, None]
            first = asr.projector[0]
            first.weight.copy_(torch.cat((rows, -rows)))
            first.bias.copy_(-first.weight @ means.mean(0))
        weights = [*asr.projector.parameters(), *asr.decoder.parameters()]
        for weight in weights:
            weight.requires_grad_(True)
        optimizer = torch.optim.Adam(weights, 4e-3)
        embed = asr.decoder.get_input_embeddings()
        for step in range(1, 1201):
            optimizer.zero_grad()
            loss = 0
            for acoustic, target in zip(inputs, targets, strict=True):
                prompt = embed(torch.tensor([asr.ids]))
                parts = [
                    prompt[:, : asr.position],
                    asr.projector(acoustic),
                    prompt[:, asr.position + 1 :],
                    embed(torch.tensor([target[:-1]], dtype=torch.long)),
                ]
                logits = asr.decoder(inputs_embeds=torch.cat(parts, 1)).logits
                loss = loss + torch.nn.functional.cross_entropy(
                    logits[0, -len(target) :], torch.tensor(target)
                )
            loss.backward()
            optimizer.step()
            if step % 50 == 0 and outcomes() == cls.GOAL:
                break
        else:
            raise AssertionError("The miniature model did not reach the required outcomes")
        names = {"0.": "linear1.", "2.": "linear2."}
        projector = {names[k[:2]] + k[2:]: v for k, v in asr.projector.state_dict().items()}
        torch.save(projector, cls.model / "projector/pytorch_model.bin")
        asr.decoder.save_pretrained(cls.model / "decoder")
        config.write_text(json.dumps(generation))
        encoder = {k: v.contiguous().clone() for k, v in asr.encoder.state_dict().items()}
        save_file(encoder, cls.model / "encoder/model.safetensors")

    def test_real_decoder_failures_stay_visible(self):
        strict = self.settings("strict.yaml", max_tokens=4)
        partial = self.settings("partial.yaml", max_tokens=4, failure_policy="partial")
        out = self.root / "run"
        code, error = self.cli(*self.arguments("mixed.wav", "run", strict))
        self.assertEqual(code, 1)
        self.assertIn("c002: Token limit reached", error)
        self.assertFalse((out / "session.json").exists())
        code, error = self.cli(*self.arguments("mixed.wav", "run", partial), "--resume")
        self.assertEqual(code, 3, error)
        session = load(out / "session.json")
        gaps = [(x["chunk_id"], x["reason"]) for x in session["failed_intervals"]]
        self.assertEqual(gaps, [("c002", "token_limit"), ("c004", "empty_transcript")])
        self.assertEqual([c["chunk_id"] for c in session["chunks"]], ["c001", "c003", "c005"])
        self.assertEqual(
            load(out / "benchmark.json")["stages"]["asr"]["windows"],
            {"planned": 5, "reused": 1, "failed": 2},
        )
        self.assertEqual((session["status"], session["finalization_blocked"]), ("incomplete", True))
        self.assertFalse((out / "transcript.txt").exists())
        self.assertEqual(self.cli("check-run", out)[0], 1)
        self.assertEqual(self.cli("check-run", out, "--allow-incomplete")[0], 0)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            px.read_verified_run(out)
        source = ("--chunks", out / "session.json")
        self.assertEqual(self.cli(*self.arguments("mixed.wav", "s", strict), *source)[0], 1)
        self.assertEqual(self.cli(*self.arguments("mixed.wav", "p", partial), *source)[0], 3)
        replay = load(self.root / "p/session.json")
        self.assertEqual(replay["failed_intervals"], session["failed_intervals"])


# The shared base has no tests of its own.
del WorkerCase


if __name__ == "__main__":
    unittest.main()
