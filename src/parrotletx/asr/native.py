"""Offline Parrotlet encoder/projector/decoder. No downloaded Python is executed."""

import ast
import hashlib
import json

from ..config import MAX_BATCH_SIZE
from ..errors import WindowFailure
from ..schema import RATE
from .scripts import ScriptLock, blocked_tokens

SOURCE_DIGEST = "9d4b5d3fb55905b86a18294839313a20eb88cc3d8f62da1c9adf10486867acad"


def read_prompt(folder):
    # Read the pinned model's prompt as data. Never import the model repository.
    data = (folder / "modelling_speech-llm.py").read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_DIGEST:
        raise ValueError("Unreviewed prompt source")
    tree = ast.parse(data)
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "get_prompt"
    )
    prompt = ast.literal_eval(fn.body[0].value)
    if not isinstance(prompt, str) or prompt.count("<audio>") != 1:
        raise ValueError("Unrecognized audio prompt")
    return prompt


def load_native(folder, cfg):
    import torch
    from safetensors.torch import load_file
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        WhisperConfig,
        WhisperFeatureExtractor,
    )
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    prompt = read_prompt(folder)
    enc, proj, dec = (folder / name for name in ("encoder", "projector", "decoder"))
    encoder = WhisperEncoder(WhisperConfig.from_pretrained(enc, local_files_only=True))
    encoder.load_state_dict(load_file(str(enc / "model.safetensors")), strict=True)
    encoder.eval().to(cfg.device, dtype=torch.float32)
    params = json.loads((proj / "config.json").read_text())
    k = params["encoder_projector_ds_rate"]
    hidden = params["linear_hidden_dim"]
    projector = torch.nn.Sequential(
        torch.nn.Linear(params["encoder_dim"] * k, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, params["llm_dim"]),
    )
    state = torch.load(proj / "pytorch_model.bin", weights_only=True, map_location="cpu")
    projector.load_state_dict(
        {
            key.replace("linear1.", "0.").replace("linear2.", "2."): value
            for key, value in state.items()
        },
        strict=True,
    )
    del state
    projector.eval().to(cfg.device, dtype=torch.float32)
    decoder = (
        AutoModelForCausalLM.from_pretrained(
            dec, local_files_only=True, dtype=getattr(torch, cfg.precision), use_safetensors=True
        )
        .eval()
        .to(cfg.device)
    )
    tokenizer = AutoTokenizer.from_pretrained(dec, local_files_only=True)
    extractor = WhisperFeatureExtractor.from_pretrained(enc, local_files_only=True)
    return NativeASR(encoder, projector, decoder, tokenizer, extractor, prompt, k, cfg)


class NativeASR:
    """Use one fixed-width feature tensor and one generate call per batch."""

    def __init__(self, encoder, projector, decoder, tokenizer, extractor, prompt, k, cfg):
        self.encoder, self.projector, self.decoder = encoder, projector, decoder
        self.tokenizer, self.extractor, self.k = tokenizer, extractor, k
        # This is the scheduler ceiling. The requested batch is chosen per call.
        self.max_batch_size = MAX_BATCH_SIZE
        self.max_tokens = cfg.max_tokens
        self.device = cfg.device
        self.ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        audio_id = tokenizer.convert_tokens_to_ids("<audio>")
        if self.ids.count(audio_id) != 1:
            raise ValueError("Expected one audio slot")
        self.position = self.ids.index(audio_id)
        self._letters = {}
        self.restrict(cfg.languages if cfg.script_lock else None)

    def restrict(self, languages):
        """Limit the next batches to the letters of these languages. None allows all letters."""
        key = None if languages is None else tuple(sorted(languages))
        if key is not None and key not in self._letters:
            self._letters[key] = blocked_tokens(self.tokenizer.get_vocab(), key)
        self.blocked = self._letters.get(key)
        # Windows of the latest batch in which the script lock changed the text.
        self.limited = frozenset()

    def transcribe_batch(self, clips):
        import numpy as np
        import torch

        if not 1 <= len(clips) <= self.max_batch_size or any(
            np.ndim(w) != 1 or not 0 < len(w) <= 30 * RATE or not np.isfinite(w).all()
            for w in clips.values()
        ):
            raise ValueError("Invalid audio batch")
        self.limited = frozenset()

        class NumericalGuard:
            def __call__(self, input_ids, scores):
                if not torch.isfinite(scores.max(dim=-1).values).all().item():
                    raise FloatingPointError(
                        "Non-finite decoder scores. Verify the model files and keep BF16 or FP32"
                    )
                return scores

        # The guard must see the original scores, so it comes before the lock.
        processors = [NumericalGuard()]
        if self.blocked is not None:
            processors.append(ScriptLock(self.blocked, self.tokenizer.eos_token_id))
        with torch.inference_mode():
            features = self.extractor(
                list(clips.values()),
                sampling_rate=RATE,
                padding="max_length",
                max_length=30 * RATE,
                truncation=False,
                return_tensors="pt",
            ).input_features
            x = self.encoder(features.to(self.device, dtype=torch.float32)).last_hidden_state
            batch, frames, width = x.shape
            n = frames // self.k
            acoustic = self.projector(x[:, : n * self.k].reshape(batch, n, width * self.k))
            ids = torch.tensor([self.ids] * batch, device=self.device)
            prompt = self.decoder.get_input_embeddings()(ids)
            idx = self.position
            combined = torch.cat(
                (prompt[:, :idx], acoustic.to(prompt.dtype), prompt[:, idx + 1 :]), dim=1
            )
            if not torch.isfinite(combined).all().item():
                raise FloatingPointError("Non-finite prompt embeddings")
            outputs = self.decoder.generate(
                inputs_embeds=combined,
                attention_mask=torch.ones(combined.shape[:2], device=self.device, dtype=torch.long),
                max_new_tokens=self.max_tokens,
                do_sample=False,
                repetition_penalty=1.2,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                logits_processor=processors,
            )
            sequences = outputs.tolist()
        if len(sequences) != len(clips):
            raise RuntimeError("Unexpected generation count")
        if self.blocked is not None:
            self.limited = frozenset(
                key for key, hit in zip(clips, processors[-1].limited.tolist()) if hit
            )
        result, truncated = {}, {}
        for key, seq in zip(clips, sequences):
            if len(seq) >= self.max_tokens and self.tokenizer.eos_token_id not in seq:
                truncated[key] = "token_limit"
                continue
            result[key] = self.tokenizer.decode(seq, skip_special_tokens=True).strip()
        if truncated:
            raise WindowFailure(truncated, result)
        return result
