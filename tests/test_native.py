"""No network and no production weights. Exercise tensor assembly and CUDA retry."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from parrotletx.asr.native import NativeASR
from parrotletx.batching import transcribe_windows
from parrotletx.config import Settings
from parrotletx.errors import WindowFailure
from parrotletx.schema import Span


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, prompt, **kwargs):
        return {"input_ids": [2, 3, 4]}

    def convert_tokens_to_ids(self, token):
        return 3

    def decode(self, row, **kwargs):
        return " ".join(str(x) for x in row if x > 1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
class TensorTests(unittest.TestCase):
    def test_batch_embeddings(self):
        import torch

        class Decoder:
            def get_input_embeddings(self):
                return lambda ids: torch.zeros(*ids.shape, 4, dtype=torch.bfloat16)

            def generate(self, **kw):
                self.params = kw
                return torch.tensor([[5, 1, 0], [6, 7, 1]])

        def features(audio, **kw):
            return SimpleNamespace(input_features=torch.tensor([[1.0], [2.0]]))

        def encoder(features):
            return SimpleNamespace(last_hidden_state=features.reshape(2, 1, 1).expand(-1, 4, 2))

        decoder = Decoder()
        asr = NativeASR(
            encoder,
            lambda x: x,
            decoder,
            Tokenizer(),
            features,
            "",
            2,
            Settings(device="cpu", batch_size=2),
        )
        self.assertEqual(
            asr.transcribe_batch({"a": [0.1], "b": [0.1, 0.2]}), {"a": "5", "b": "6 7"}
        )
        p = decoder.params
        self.assertEqual(p["inputs_embeds"].dtype, torch.bfloat16)
        self.assertEqual(p["inputs_embeds"][:, :, 0].tolist(), [[0, 1, 1, 0], [0, 2, 2, 0]])
        self.assertEqual(p["attention_mask"].tolist(), [[1] * 4] * 2)
        with self.assertRaises(FloatingPointError):
            p["logits_processor"][0](None, torch.tensor([[float("nan"), 1.0]]))

    def test_token_limit_names_the_window(self):
        import torch

        class Decoder:
            def get_input_embeddings(self):
                return lambda ids: torch.zeros(*ids.shape, 4)

            def generate(self, **kw):
                return torch.tensor([[5, 1, 0], [6, 7, 8]])

        asr = NativeASR(
            lambda x: SimpleNamespace(last_hidden_state=x.reshape(2, 1, 1).expand(-1, 4, 2)),
            lambda x: x,
            Decoder(),
            Tokenizer(),
            lambda audio, **kw: SimpleNamespace(input_features=torch.ones(2, 1)),
            "",
            2,
            Settings(device="cpu", max_tokens=3),
        )
        with self.assertRaisesRegex(RuntimeError, "b: Token limit reached") as caught:
            asr.transcribe_batch({"a": [0.1], "b": [0.1]})
        self.assertIsInstance(caught.exception, WindowFailure)
        self.assertEqual(caught.exception.failures, {"b": "token_limit"})
        self.assertEqual(caught.exception.completed, {"a": "5"})

    def test_oom_split(self):
        import torch

        class Tight:
            max_batch_size = 2

            def transcribe_batch(self, clips):
                if len(clips) > 1:
                    raise torch.cuda.OutOfMemoryError("test")
                return {k: k for k in clips}

        retries = []
        result = transcribe_windows([1, 2], [Span(0, 1), Span(1, 2)], Tight(), 2, retries=retries)
        self.assertEqual([c.text for c in result], ["c001", "c002"])
        self.assertEqual(len(retries), 1)
        # Memory pressure is not a property of the audio, so it never becomes a recorded gap.
        Tight.transcribe_batch = Mock(side_effect=torch.cuda.OutOfMemoryError("test"))
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            transcribe_windows([1], [Span(0, 1)], Tight(), failures=[])

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
    def test_small_real_networks(self):
        import torch
        from transformers import (
            Gemma3ForCausalLM,
            Gemma3TextConfig,
            WhisperConfig,
            WhisperFeatureExtractor,
        )
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        torch.manual_seed(17)
        enc = WhisperEncoder(
            WhisperConfig(
                d_model=8,
                encoder_layers=1,
                encoder_attention_heads=1,
                encoder_ffn_dim=16,
                max_source_positions=1500,
                num_mel_bins=80,
            )
        ).eval()
        cfg = Gemma3TextConfig(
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
        dec = Gemma3ForCausalLM(cfg).eval()
        # Limit a tiny random network to 2 steps and force a final EOS.
        dec.generation_config.forced_eos_token_id = 1
        asr = NativeASR(
            enc,
            torch.nn.Identity(),
            dec,
            Tokenizer(),
            WhisperFeatureExtractor(),
            "",
            2,
            Settings(device="cpu", batch_size=2, max_tokens=2),
        )
        clips = {"a": np.zeros(16000, dtype="float32"), "b": np.ones(7000, dtype="float32")}
        paired = asr.transcribe_batch(clips)
        singles = {k: asr.transcribe_batch({k: v})[k] for k, v in clips.items()}
        self.assertEqual(paired, singles)
