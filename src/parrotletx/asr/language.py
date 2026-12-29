"""Optional, local acoustic language estimates for ASR windows."""

import re

import numpy as np

from ..models import location, verify
from ..schema import RATE


class VoxLingua:
    """Build the reviewed architecture directly, without executing model YAML."""

    def __init__(self, cfg):
        if not location(cfg, "voxlingua").is_dir():
            raise FileNotFoundError(
                "Language weights missing. Run 'parrotletx fetch voxlingua' in the model environment"
            )
        path = verify(cfg, "voxlingua")
        try:
            import torch
            from speechbrain.lobes.features import Fbank
            from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
            from speechbrain.lobes.models.Xvector import Classifier
            from speechbrain.processing.features import InputNormalization
        except ImportError as exc:
            raise ImportError("Language detection needs the parrotletx[language] extra") from exc

        labels = (path / "label_encoder.txt").read_text(encoding="utf-8").split("====", 1)[0]
        self.codes = {
            int(index): code
            for code, index in re.findall(r"^'([a-z]{2,3}): .+' => (\d+)$", labels, re.M)
        }
        if set(self.codes) != set(range(107)):
            raise ValueError("Unexpected VoxLingua labels")
        self.features = Fbank(n_mels=60, left_frames=0, right_frames=0, deltas=False).eval()
        self.normalize = InputNormalization(norm_type="sentence", std_norm=False).eval()
        self.encoder = ECAPA_TDNN(
            input_size=60,
            channels=[1024, 1024, 1024, 1024, 3072],
            kernel_sizes=[5, 3, 3, 3, 1],
            dilations=[1, 2, 3, 4, 1],
            attention_channels=128,
            lin_neurons=256,
        )
        self.classifier = Classifier(
            input_shape=(None, None, 256),
            activation=torch.nn.LeakyReLU,
            lin_blocks=1,
            lin_neurons=512,
            out_neurons=107,
        )
        for layer, name in ((self.encoder, "embedding_model"), (self.classifier, "classifier")):
            params = torch.load(path / f"{name}.ckpt", weights_only=True, map_location="cpu")
            layer.load_state_dict(params, strict=True)
            layer.eval()

    def predict(self, clip: np.ndarray) -> tuple[str | None, float | None]:
        """Classify one window on CPU. Report weak scores without asserting a language."""
        if len(clip) < RATE or not np.any(clip):
            return None, None
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(clip).unsqueeze(0)
            lengths = torch.ones(1)
            features = self.normalize(self.features(x), lengths)
            scores = self.classifier(self.encoder(features, lengths)).flatten()
            if scores.numel() != len(self.codes) or not torch.isfinite(scores).all():
                raise FloatingPointError("Invalid language detector output")
            probability, index = torch.softmax(scores, dim=0).max(dim=0)
            score = probability.item()
            return self.codes[index.item()] if score >= 0.5 else None, score
