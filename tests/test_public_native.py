"""Run the public entry point through actual local neural model loading and generation."""

import hashlib
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import parrotletx as px
from parrotletx.models import LOCK


def tiny_snapshot(root):
    """Build a fully local tiny model for control-flow tests, never a production weight."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import (
        Gemma3ForCausalLM,
        Gemma3TextConfig,
        PreTrainedTokenizerFast,
        WhisperConfig,
        WhisperFeatureExtractor,
    )
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    encoder = root / "encoder"
    projector = root / "projector"
    decoder = root / "decoder"
    projector.mkdir(parents=True)
    config = WhisperConfig(
        d_model=8,
        encoder_layers=1,
        encoder_attention_heads=1,
        encoder_ffn_dim=16,
        max_source_positions=1500,
        num_mel_bins=80,
    )
    config.save_pretrained(encoder)
    enc = WhisperEncoder(config)
    save_file(enc.state_dict(), encoder / "model.safetensors")
    WhisperFeatureExtractor().save_pretrained(encoder)
    (projector / "config.json").write_text(
        json.dumps(
            dict(encoder_dim=8, encoder_projector_ds_rate=2, linear_hidden_dim=8, llm_dim=16)
        )
    )
    net = torch.nn.ModuleDict(dict(linear1=torch.nn.Linear(16, 8), linear2=torch.nn.Linear(8, 16)))
    torch.save(net.state_dict(), projector / "pytorch_model.bin")

    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<audio>": 3,
        "<unk>": 4,
        "one": 5,
        "two": 6,
        "three": 7,
    }
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
        additional_special_tokens=["<audio>"],
    )
    tok.save_pretrained(decoder)
    dec = Gemma3ForCausalLM(
        Gemma3TextConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            head_dim=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=len(vocab),
            layer_types=["full_attention"],
            bos_token_id=2,
            eos_token_id=1,
            pad_token_id=0,
        )
    )
    dec.generation_config.min_new_tokens = 1
    dec.generation_config.suppress_tokens = [0, 2, 3, 4]
    dec.generation_config.forced_eos_token_id = 1
    dec.save_pretrained(decoder)
    prompt = b"def get_prompt(self):\n    prompt = '<bos> <audio> one'\n    return prompt\n"
    (root / "modelling_speech-llm.py").write_bytes(prompt)
    files = {
        f.relative_to(root).as_posix(): dict(
            size=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest()
        )
        for f in root.rglob("*")
        if f.is_file()
    }
    return dict(id="fixture", files=files, revision="tiny"), hashlib.sha256(prompt).hexdigest()


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "optional speech models")
class RealNetworkTest(unittest.TestCase):
    def test_public_load_and_transcribe(self):
        import torch

        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            root = Path(tmp)
            spec, prompt_sha = tiny_snapshot(root)
            with (
                patch.dict(LOCK, parrotlet=spec),
                patch("parrotletx.asr.native.SOURCE_DIGEST", prompt_sha),
                patch("huggingface_hub.snapshot_download", side_effect=AssertionError("network")),
            ):
                with px.load_model(
                    root,
                    device="cpu",
                    compute_type="float32",
                    vad_method="energy",
                    config=px.Settings(max_tokens=2),
                ) as model:
                    audio = np.zeros(31 * 16000, dtype="float32")
                    audio[::5] = 0.01
                    first = model.transcribe(audio)
                    batch = model.transcribe(audio, batch_size=2)
                    self.assertEqual(len(first["segments"]), 2)
                    self.assertEqual(first["segments"], batch["segments"])
                    self.assertTrue(first["text"].strip())
                    self.assertEqual(first["revision"], "tiny")
                self.assertTrue(model.closed)
                (root / "encoder/model.safetensors").write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "wrong-sized"):
                    px.load_model(root, device="cpu")
