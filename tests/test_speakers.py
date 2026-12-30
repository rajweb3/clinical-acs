"""The optional speaker model has a library of its own that no other stage can see."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import parrotletx as px
from parrotletx.diarization.nemotron import LIBRARY, speaker_library
from parrotletx.models import LOCK, required
from parrotletx.pipeline import software
from parrotletx.schema import RATE, Span

PACKAGE = Path(px.__file__).resolve().parent
# Stand-in for the newer Transformers. It has only what the speaker stage uses.
FAKE = """
import types
import torch

class Inputs(dict):
    def to(self, device):
        return self

class AutoProcessor:
    @classmethod
    def from_pretrained(cls, folder, local_files_only):
        assert local_files_only
        return cls()
    def __call__(self, audio, sampling_rate):
        assert sampling_rate == 16000
        return Inputs(input_features=torch.zeros(1, len(audio) // 160, 2))
    def extract_speaker_dict(self, logits, mask):
        rows = [(0.0, 0.5, 0), (0.5, 99.0, 1)]
        return [[{"Start": a, "End": b, "Speaker": k} for a, b, k in rows]]

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
    def forward(self, input_features):
        return types.SimpleNamespace(logits=input_features)

class AutoModelForAudioFrameClassification:
    @classmethod
    def from_pretrained(cls, folder, **options):
        assert options["local_files_only"] and options["use_safetensors"]
        return Model(), {"missing_keys": [], "mismatched_keys": []}
"""


def library(folder, version, code=FAKE):
    (folder / "transformers").mkdir(parents=True, exist_ok=True)
    (folder / "transformers/__init__.py").write_text(code)
    for old in folder.glob("*.dist-info"):
        shutil.rmtree(old)
    info = folder / f"transformers-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: transformers\nVersion: {version}\n"
    )
    return folder


class SettingsTests(unittest.TestCase):
    def test_provider_choice(self):
        with self.assertRaisesRegex(ValueError, "counts the speakers itself"):
            px.Settings(diarization="nemotron", num_speakers=2)
        self.assertEqual(px.Settings().diarization, "pyannote")
        self.assertEqual(required(px.Settings()), ["parrotlet", "hi", "en", "pyannote"])
        clinic = px.Settings.load(
            Path(__file__).parents[1] / "configs/clinic.yaml", languages=["kn", "en"]
        )
        self.assertEqual(required(clinic), ["parrotlet", "kn", "en", "nemotron"])
        self.assertTrue(clinic.script_lock)
        self.assertEqual((clinic.word_times, clinic.batch_size), ("extended", 1))
        off = px.Settings(asr="custom_a", alignment="none", diarization="none")
        self.assertEqual(required(off), [])
        self.assertEqual(LOCK["nemotron"]["files"]["model.safetensors"]["size"], 396954592)

    def test_library_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.dict(os.environ, {LIBRARY: tmp}):
                self.assertRaisesRegex(ImportError, LIBRARY, speaker_library)
                for version, valid in (("4.57.3", False), ("5.17.9", False), ("5.18.0.dev0", True)):
                    library(folder, version)
                    with self.subTest(version=version):
                        if valid:
                            self.assertEqual(speaker_library(), version)
                        else:
                            self.assertRaisesRegex(ImportError, "5.18", speaker_library)


@unittest.skipUnless(find_spec("torch"), "optional PyTorch")
class DiarizerTests(unittest.TestCase):
    def test_turns_stay_inside_the_recording(self):
        import torch

        scores = torch.zeros(1, 9, 2)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

            def forward(self, input_features):
                return SimpleNamespace(logits=scores)

        class Processor:
            def __call__(self, audio, sampling_rate):
                assert sampling_rate == RATE
                return self

            def to(self, device):
                return {"input_features": scores}

            def extract_speaker_dict(self, logits, mask):
                rows = [(0.01, 0.52, 3), (0.5, 4.0, 0), (3.0, 3.5, 1), (0.2, 0.2, 2)]
                return [[{"Start": a, "End": b, "Speaker": k} for a, b, k in rows]]

        diarizer = px.NemotronDiarizer(Processor(), Model())
        timeline = diarizer.diarize(np.zeros(RATE, "float32"))
        self.assertIsNone(timeline.exclusive)
        self.assertEqual(
            [(t.span, t.speaker) for t in timeline.regular],
            [(Span(160, 8320), "SPEAKER_03"), (Span(8000, RATE), "SPEAKER_00")],
        )
        scores[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "speaker scores"):
            diarizer.diarize(np.zeros(RATE, "float32"))


@unittest.skipUnless(find_spec("torch"), "optional PyTorch")
class WorkerTests(unittest.TestCase):
    """Command line, worker and session with a stand-in library and a temporary model lock."""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name).resolve()
        cls.copy = cls.root / "copy"
        shutil.copytree(
            PACKAGE, cls.copy / "parrotletx", ignore=shutil.ignore_patterns("__pycache__")
        )
        weights = cls.root / "models/nemotron/config.json"
        weights.parent.mkdir(parents=True)
        weights.write_text("{}")
        path = cls.copy / "parrotletx/models.lock.json"
        lock = json.loads(path.read_text())
        spec = {"size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}
        lock["nemotron"] = {"id": "fixture", "revision": "tiny", "files": {"config.json": spec}}
        path.write_text(json.dumps(lock))
        with wave.open(str(cls.root / "a.wav"), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", ""))
            stream.writeframes(np.full(RATE, 300, "<i2").tobytes())
        rows = [dict(chunk_start=0, chunk_end=1, text="one two")]
        (cls.root / "c.json").write_text(json.dumps(rows))

    def cli(self, *args, libs=None):
        env = {k: v for k, v in os.environ.items() if k != LIBRARY}
        env.update(PYTHONPATH=str(self.copy), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
        if libs:
            env[LIBRARY] = str(libs)
        command = [sys.executable, "-m", "parrotletx", *map(str, args)]
        done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=90)
        return done.returncode, done.stdout, done.stderr

    def arguments(self, out, *extra):
        return [
            *("run", self.root / "a.wav", "--chunks", self.root / "c.json", "--device", "cpu"),
            *("--models", self.root / "models", "--diarization", "nemotron", "--no-align"),
            *("--out", self.root / out, *extra),
        ]

    def load(self, name):
        return json.loads((self.root / name).read_text())

    def test_library_is_used_by_the_speaker_stage_only(self):
        libs = library(self.root / "libs", "5.99.1")
        code, _, error = self.cli(*self.arguments("run"), libs=libs)
        self.assertEqual(code, 0, error)
        session = self.load("run/session.json")
        self.assertEqual(
            [
                (t["start_sample"], t["end_sample"], t["speaker_id"])
                for t in session["speaker_turns"]
            ],
            [(0, 8000, "SPEAKER_00"), (8000, RATE, "SPEAKER_01")],
        )
        provenance = session["provenance"]
        self.assertEqual(provenance["speaker_runtime"], {"transformers": "5.99.1"})
        self.assertEqual(provenance["runtime"], software())
        self.assertEqual(provenance["models"], {"nemotron": {"id": "fixture", "revision": "tiny"}})
        self.assertEqual(self.cli("check-run", self.root / "run")[0], 0)
        # A newer library changes the speaker result, so that stage must run again.
        for version, cached in (("5.99.1", True), ("5.99.2", False)):
            library(libs, version)
            code, _, error = self.cli(*self.arguments("run", "--resume"), libs=libs)
            self.assertEqual(code, 0, error)
            stage = self.load("run/benchmark.json")["stages"]["diarization"]
            self.assertEqual(stage["cached"], cached)

    def test_problems_are_reported_before_any_stage(self):
        old = library(self.root / "old", "4.57.3")
        for name, libs in (("missing", self.root / "none"), ("old", old)):
            with self.subTest(name):
                code, _, error = self.cli(*self.arguments(f"bad-{name}"), libs=libs)
                self.assertEqual(code, 1)
                self.assertIn("PARROTLETX_SPEAKER_LIBS", error)
                saved = {p.name for p in (self.root / f"bad-{name}").glob("*.json")}
                self.assertEqual(saved, {"run.json", "state.json"})
                self.assertEqual(self.load(f"bad-{name}/state.json")["status"], "failed")
        profile = self.root / "p.yaml"
        profile.write_text("device: cpu\ndiarization: nemotron\n")
        report = json.loads(self.cli("doctor", "--config", profile, libs=old)[1])
        self.assertFalse(report["ready"])
        self.assertIn("deploy/speaker.lock", " ".join(report["problems"]))
        library(self.root / "good", "5.18.0")
        report = json.loads(self.cli("doctor", "--config", profile, libs=self.root / "good")[1])
        self.assertEqual(report["speaker_transformers"], "5.18.0")

    def test_verify_without_names_uses_the_profile(self):
        profile = self.root / "v.yaml"
        profile.write_text("asr: custom_x\nalignment: none\ndiarization: nemotron\n")
        arguments = ("--config", profile, "--models", self.root / "models")
        code, text, error = self.cli("verify", *arguments)
        self.assertEqual((code, json.loads(text)), (0, {"verified": ["nemotron"]}), error)
        code, _, error = self.cli("verify", *arguments, "unknown")
        self.assertEqual(code, 1)
        self.assertIn("Unknown model name", error)


REAL = """
import sys
from pathlib import Path
import numpy as np
import torch
from parrotletx.diarization import nemotron
folder = Path(sys.argv[1])
sys.path.insert(0, __import__("os").environ[nemotron.LIBRARY])
from transformers import Nemotron3DiarizationConfig as Config
from transformers import Nemotron3DiarizationForAudioFrameClassification as Model
from transformers import Nemotron3DiarizationProcessor as Processor
from transformers import NemotronAsrStreamingFeatureExtractor as Extractor
sizes = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1)
sizes.update(num_attention_heads=2, num_key_value_heads=2)
torch.manual_seed(1)
model = Model(Config(audio_config=sizes, head_config=dict(audio_hidden_size=16, hidden_size=8)))
model.save_pretrained(folder)
Processor(Extractor(feature_size=128)).save_pretrained(folder)
audio = np.random.default_rng(1).normal(0, 0.1, 40 * 16000).astype("float32")
timeline = nemotron.load_nemotron(folder, "cpu").diarize(audio)
assert all(0 <= t.span.start < t.span.end <= len(audio) for t in timeline.regular)
assert all(t.speaker[:8] == "SPEAKER_" for t in timeline.regular)
print("ok", len(timeline.regular))
"""


@unittest.skipUnless(os.environ.get(LIBRARY) and find_spec("torch"), f"{LIBRARY} with real files")
class RealLibraryTests(unittest.TestCase):
    def test_random_model_through_the_real_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "PYTHONPATH": str(PACKAGE.parent), "HF_HUB_OFFLINE": "1"}
            done = subprocess.run(
                [sys.executable, "-c", REAL, tmp],
                capture_output=True,
                text=True,
                env=env,
                timeout=90,
            )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertTrue(done.stdout.startswith("ok"))


if __name__ == "__main__":
    unittest.main()
