"""Factory registry. Optional libraries are imported in the selected worker only."""

from .models import location


def vad(cfg):
    from silero_vad import get_speech_timestamps, load_silero_vad

    from .vads import SileroVAD

    return SileroVAD(load_silero_vad(), get_speech_timestamps)


def asr(cfg):
    from .asr.native import load_native

    return load_native(location(cfg, "parrotlet"), cfg)


def aligner(cfg, lang):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    from .alignment import Wav2Vec2Aligner

    path = location(cfg, lang)
    processor = Wav2Vec2Processor.from_pretrained(path, local_files_only=True)
    model, info = Wav2Vec2ForCTC.from_pretrained(
        path, local_files_only=True, use_safetensors=lang != "kn", output_loading_info=True
    )
    missing = [k for k in info["missing_keys"] if not k.endswith("masked_spec_embed")]
    if (
        missing
        or info["mismatched_keys"]
        or model.config.pad_token_id != processor.tokenizer.pad_token_id
    ):
        raise ValueError("Incompatible CTC checkpoint or tokenizer")
    return Wav2Vec2Aligner(
        processor,
        model.to(cfg.device),
        min_score=cfg.min_token_score,
        language=lang,
        extended=cfg.word_times == "extended",
    )


def diarizer(cfg):
    import torch
    from pyannote.audio import Pipeline

    from .diarization import PyannoteDiarizer

    pipeline = Pipeline.from_pretrained(str(location(cfg, "pyannote")), token=False)
    if pipeline is None:
        raise RuntimeError("Unable to initialize local diarization pipeline")
    pipeline.to(torch.device(cfg.device))
    return PyannoteDiarizer(pipeline, cfg.num_speakers)


def nemotron(cfg):
    from .diarization.nemotron import load_nemotron

    return load_nemotron(location(cfg, "nemotron"), cfg.device)


DEFAULTS = {
    "silero": vad,
    "parrotlet": asr,
    "wav2vec2": aligner,
    "pyannote": diarizer,
    "nemotron": nemotron,
}
