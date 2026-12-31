"""The script lock limits letters, never edits text, and reports every window it changed."""

import json
import tempfile
import unittest
import wave
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import parrotletx as px
from parrotletx.asr.api import ASRPipeline
from parrotletx.asr.native import NativeASR
from parrotletx.asr.scripts import ScriptLock, blocked_tokens
from parrotletx.batching import transcribe_windows
from parrotletx.schema import RATE, Span
from parrotletx.storage import WindowStore, read

VOCAB = {
    "<eos>": 1,
    "▁hello": 2,
    "▁650": 3,
    "₹": 4,
    "é": 5,
    "▁नमस्ते": 6,
    "।": 7,
    "ನೋವು": 8,
    "ക": 9,
    "हाello": 10,
    "ಕद": 11,
    "<0xE0>": 12,
    "<0x41>": 13,
    "中": 14,
    "م": 15,
}


class VocabularyTests(unittest.TestCase):
    def test_letters_per_language(self):
        common = {8, 9, 11, 12, 14, 15}
        for languages, expected in (
            (("en",), common | {6, 7, 10}),
            (("hi", "en"), common),
            (("hi",), common),
            (("kn", "en"), {6, 9, 10, 11, 12, 14, 15}),
            (("hi", "kn"), {9, 12, 14, 15}),
        ):
            with self.subTest(languages=languages):
                self.assertEqual(blocked_tokens(VOCAB, languages), sorted(expected))


@unittest.skipUnless(find_spec("torch"), "optional PyTorch")
class LockTests(unittest.TestCase):
    def test_only_blocked_choices_change(self):
        import torch

        lock = ScriptLock([2, 99], end=1)
        scores = torch.tensor([[0.0, 1.0, 5.0, 2.0], [0.0, 1.0, 2.0, 5.0]])
        before = scores.clone()
        out = lock(torch.zeros((2, 0), dtype=torch.long), scores)
        self.assertEqual(out.argmax(-1).tolist(), [3, 3])
        self.assertEqual(lock.limited.tolist(), [True, False])
        self.assertTrue(torch.equal(scores, before))
        self.assertEqual(out[1].tolist(), [0.0, 1.0, float("-inf"), 5.0])
        # The second row has ended. Its later scores are padding, not a choice.
        lock(torch.tensor([[3], [1]]), torch.tensor([[0.0, 9.0, 1.0, 1.0], [0.0, 1.0, 5.0, 2.0]]))
        self.assertEqual(lock.limited.tolist(), [True, False])

    def recognizer(self, **settings):
        import torch

        class Tokenizer:
            eos_token_id, pad_token_id = 1, 0

            def __call__(self, prompt, **kwargs):
                return {"input_ids": [2, 3, 4]}

            def convert_tokens_to_ids(self, token):
                return 3

            def get_vocab(self):
                return VOCAB

            def decode(self, row, **kwargs):
                names = {v: k for k, v in VOCAB.items()}
                return " ".join(names[i] for i in row if i > 1)

        class Decoder:
            def get_input_embeddings(self):
                return lambda ids: torch.zeros(*ids.shape, 4)

            def generate(self, logits_processor, max_new_tokens, **kwargs):
                """Greedy decoding of fixed scores, with the same filter calls as Transformers."""
                self.filters = logits_processor
                ids = torch.zeros((len(kwargs["inputs_embeds"]), 0), dtype=torch.long)
                for step in range(max_new_tokens):
                    scores = self.scores[:, step].clone()
                    for item in logits_processor:
                        scores = item(ids, scores)
                    ids = torch.cat((ids, scores.argmax(-1, keepdim=True)), 1)
                return ids

        decoder = Decoder()
        asr = NativeASR(
            lambda x: SimpleNamespace(last_hidden_state=torch.ones(len(x), 4, 2)),
            lambda x: x,
            decoder,
            Tokenizer(),
            lambda audio, **kw: SimpleNamespace(input_features=torch.ones(len(audio), 1)),
            "",
            2,
            px.Settings(device="cpu", max_tokens=2, **settings),
        )
        # The first window prefers Malayalam and then Devanagari. The second is plain English.
        steps = torch.zeros(2, 2, 16)
        steps[0, 0, 9], steps[0, 0, 2] = 5, 4
        steps[1, 0, 2] = 5
        steps[:, 1, 1] = 5
        decoder.scores = steps
        return asr, decoder

    def test_letters_can_change_between_recordings(self):
        clips = {"c001": np.ones(9), "c002": np.ones(9)}
        asr, _ = self.recognizer(script_lock=True, languages=("en",))
        english = asr.blocked
        self.assertEqual(asr.transcribe_batch(clips)["c001"], "▁hello")
        self.assertEqual(asr.limited, {"c001"})
        asr.restrict(None)
        self.assertEqual((asr.blocked, asr.limited), (None, frozenset()))
        self.assertEqual(asr.transcribe_batch(clips)["c001"], "ക")
        asr.restrict(["kn", "en"])
        self.assertNotEqual(asr.blocked, english)
        first = asr.blocked
        # The vocabulary is searched once per set of languages, in any order.
        asr.restrict(["en", "kn"])
        self.assertIs(asr.blocked, first)
        asr.restrict(("en",))
        self.assertIs(asr.blocked, english)

    def test_recognizer_reports_limited_windows(self):
        import torch

        clips = {"c001": np.ones(9), "c002": np.ones(9)}
        asr, decoder = self.recognizer()
        self.assertEqual(asr.transcribe_batch(clips), {"c001": "ക", "c002": "▁hello"})
        self.assertEqual((len(decoder.filters), asr.limited), (1, frozenset()))
        asr, decoder = self.recognizer(script_lock=True, languages=("en",))
        self.assertEqual(asr.transcribe_batch(clips), {"c001": "▁hello", "c002": "▁hello"})
        self.assertEqual(asr.limited, {"c001"})
        chunks = transcribe_windows(np.ones(20), [Span(0, 9), Span(9, 20)], asr, 2)
        self.assertEqual([c.script_limited for c in chunks], [True, False])
        # Broken scores must still be noticed. The lock would hide them as unavailable letters.
        decoder.scores = torch.full((2, 2, 16), float("nan"))
        with self.assertRaises(FloatingPointError):
            asr.transcribe_batch(clips)
        self.assertEqual(asr.limited, frozenset())

    @unittest.skipUnless(find_spec("transformers"), "optional Transformers")
    def test_real_decoding(self):
        import torch
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig

        config = Gemma3TextConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            head_dim=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
            layer_types=["full_attention"],
            bos_token_id=2,
            eos_token_id=1,
            pad_token_id=0,
        )

        def decode(model, blocked):
            lock = ScriptLock(blocked, end=1)
            ids = model.generate(
                inputs_embeds=torch.ones(1, 3, 16),
                attention_mask=torch.ones(1, 3, dtype=torch.long),
                max_new_tokens=6,
                do_sample=False,
                repetition_penalty=1.2,
                logits_processor=[lock],
            )[0].tolist()
            return ids, bool(lock.limited[0])

        changed = 0
        with torch.random.fork_rng(devices=[]):
            for seed in range(6):
                torch.manual_seed(seed)
                model = Gemma3ForCausalLM(config).eval()
                free, limited = decode(model, [])
                self.assertFalse(limited)
                blocked = list(range(8, 20))
                ids, limited = decode(model, blocked)
                self.assertFalse(set(ids) & set(blocked))
                # Text that already used allowed letters only stays exactly the same.
                self.assertEqual(limited, bool(set(free) & set(blocked)))
                if not limited:
                    self.assertEqual(ids, free)
                changed += limited
        self.assertTrue(0 < changed)


class PerRecordingTests(unittest.TestCase):
    """One loaded model, another language for every recording."""

    class Speech:
        def detect(self, audio):
            return [Span(0, RATE)]

    class Letters:
        max_batch_size = 1
        allowed = "never set"

        def restrict(self, languages):
            self.allowed = languages

        def transcribe_batch(self, clips):
            return {k: str(self.allowed) for k in clips}

    def model(self, **settings):
        cfg = px.Settings(device="cpu", languages=("hi", "en"), **settings)
        return ASRPipeline(cfg, self.Letters(), self.Speech(), None)

    def test_languages_apply_to_one_call(self):
        audio = np.ones(RATE, "float32")
        with self.model(script_lock=True) as model:
            results = [
                model.transcribe(audio),
                model.transcribe(audio, languages=["kn", "en"]),
                model.transcribe(audio, languages=("en",)),
                model.transcribe(audio),
            ]
            self.assertEqual(model.settings.languages, ("hi", "en"))
            for bad in (["xx"], [], ["en", "en"], "en"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    model.transcribe(audio, languages=bad)
        expected = [("hi", "en"), ("kn", "en"), ("en",), ("hi", "en")]
        self.assertEqual([r["text"] for r in results], [str(x) for x in expected])
        self.assertEqual(
            [r["provenance"]["script_lock"] for r in results], [list(x) for x in expected]
        )
        # Without the lock no letters are blocked, whatever the languages are.
        with self.model() as model:
            self.assertEqual(model.transcribe(audio, languages=["en"])["text"], "None")

    def test_a_recognizer_without_the_lock_is_not_used_silently(self):
        class Plain(self.Letters):
            restrict = property()

            def transcribe_batch(self, clips):
                return dict.fromkeys(clips, "text")

        audio = np.ones(RATE, "float32")
        for lock in (False, True):
            cfg = px.Settings(device="cpu", script_lock=lock)
            with ASRPipeline(cfg, Plain(), self.Speech(), None) as model:
                if not lock:
                    self.assertEqual(model.transcribe(audio)["text"], "text")
                    continue
                with self.assertRaisesRegex(ValueError, "no script lock"):
                    model.transcribe(audio)

    def test_a_run_borrows_the_model(self):
        with self.model(script_lock=True) as model:
            cfg = replace(model.settings, languages=("en",))
            with model.lend(cfg) as loaded:
                self.assertEqual(loaded["parrotlet"].allowed, ("en",))
                self.assertEqual(set(loaded), {"silero", "parrotlet"})
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    model.transcribe(np.ones(RATE, "float32"))
            for changes in (
                dict(precision="float32"),
                dict(max_tokens=9),
                dict(vad="energy"),
                dict(models="/elsewhere"),
            ):
                with self.subTest(changes=changes):
                    with self.assertRaisesRegex(ValueError, "other settings"):
                        with model.lend(replace(model.settings, **changes)):
                            pass
        with self.assertRaisesRegex(RuntimeError, "closed"):
            with model.lend(model.settings):
                pass
        with self.assertRaisesRegex(ValueError, "replay"):
            px.run_pipeline("a.wav", "out", chunks_path="c.json", recognizer=model)


class Limited:
    """Custom recognizer that reports a limited window and can fail on a later one."""

    max_batch_size = 1

    def __init__(self, cfg):
        self.flag = Path(cfg.models) / "fail"

    def transcribe_batch(self, clips):
        (key,) = clips
        self.limited = {key} & {"c001"}
        if key == "c002" and self.flag.exists():
            return {key: ""}
        return {key: "one two"}


class RunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.audio = self.root / "a.wav"
        tone = 9000 * np.sin(np.arange(40 * RATE) / 5)
        with wave.open(str(self.audio), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", ""))
            stream.writeframes(tone.astype("<i2").tobytes())
        self.cfg = px.Settings(
            device="cpu",
            models=str(self.root),
            vad="energy",
            asr="custom_asr",
            alignment="none",
            diarization="none",
        )

    def run_once(self, cfg, **options):
        session = px.run_pipeline(
            self.audio,
            self.root / "run",
            cfg,
            registry={"custom_asr": Limited},
            registry_revision="1",
            **options,
        )
        return session, read(self.root / "run/benchmark.json")["stages"]["asr"]["cached"]

    def test_flag_survives_a_resume(self):
        (self.root / "fail").touch()
        with self.assertRaisesRegex(RuntimeError, "c002: Missing transcript"):
            self.run_once(self.cfg)
        (self.root / "fail").unlink()
        session, _ = self.run_once(self.cfg, resume=True)
        flags = [f for f in session["review_flags"] if f["issue"] == "script_limited"]
        self.assertEqual(flags, [{"chunk_id": "c001", "issue": "script_limited"}])
        # A replay of the saved session keeps the warning.
        out = self.root / "replay"
        again = px.run_pipeline(
            self.audio,
            out,
            replace(self.cfg, asr="parrotlet"),
            chunks_path=self.root / "run/session.json",
        )
        self.assertIn(flags[0], again["review_flags"])

    def test_setting_is_recorded_and_invalidates_text(self):
        session, cached = self.run_once(self.cfg)
        self.assertFalse(cached)
        self.assertIsNone(session["provenance"]["asr"]["script_lock"])
        # Without the lock, the languages do not influence recognition.
        self.assertTrue(self.run_once(replace(self.cfg, languages=("en",)), resume=True)[1])
        locked = replace(self.cfg, script_lock=True)
        session, cached = self.run_once(locked, resume=True)
        self.assertFalse(cached)
        self.assertEqual(session["provenance"]["asr"]["script_lock"], ["hi", "en"])
        self.assertTrue(self.run_once(locked, resume=True)[1])
        self.assertFalse(self.run_once(replace(locked, languages=("en",)), resume=True)[1])

    def test_window_file_keeps_the_flag(self):
        store = WindowStore(self.root / "windows", "key")
        chunk = px.schema.Chunk("c001", Span(0, 5), "one", True)
        store.save(chunk, 1)
        self.assertEqual(store.load("c001", Span(0, 5)), chunk)
        saved = json.loads((self.root / "windows/c001.json").read_text())
        self.assertTrue(saved["data"]["script_limited"])

    def test_settings(self):
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "script_lock"):
                px.Settings(script_lock=value)
        self.assertFalse(px.Settings().script_lock)


if __name__ == "__main__":
    unittest.main()
