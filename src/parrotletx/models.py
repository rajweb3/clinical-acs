"""Pinned, local-only inference. Network access is confined to explicit fetch."""

import hashlib
import json
import os
import shutil
from importlib.resources import files
from pathlib import Path

from .errors import ModelFileError

LOCK = json.loads(files("parrotletx").joinpath("models.lock.json").read_text(encoding="utf-8"))


def offline():
    for name in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "DO_NOT_TRACK",
    ):
        os.environ[name] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def location(cfg, key):
    if key not in LOCK:
        raise ValueError("Unknown model name. Run 'parrotletx verify --help' for the list")
    if key == "parrotlet" and cfg.asr_dir:
        return Path(cfg.asr_dir).expanduser().resolve()
    return Path(cfg.models).expanduser().resolve() / key


def required(cfg):
    """Locked models that a profile uses, in stage order."""
    keys = ["parrotlet"] if cfg.asr == "parrotlet" else []
    if cfg.alignment == "wav2vec2":
        keys.extend(cfg.languages)
    return keys + [cfg.diarization] * (cfg.diarization in LOCK)


def present(cfg, key):
    """Check names and sizes only, which takes no time. Stages verify the content before use."""
    folder = location(cfg, key)
    for name, entry in LOCK[key]["files"].items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise ModelFileError(f"Missing or wrong-sized model asset {key}/{name}")
    return folder


def verify(cfg, key):
    folder = present(cfg, key)
    spec = LOCK[key]
    for name, entry in spec["files"].items():
        path = folder / name
        if "sha256" in entry:
            digest = hashlib.sha256()
            expected = entry["sha256"]
        else:
            digest = hashlib.sha1(f"blob {entry['size']}\0".encode(), usedforsecurity=False)
            expected = entry["git_blob"]
        with path.open("rb") as stream:
            for buf in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(buf)
        if digest.hexdigest() != expected:
            raise ModelFileError(f"Model integrity check failed for {key}/{name}")
    # Do not allow an unpinned alternative weight to override the verified one.
    for f in folder.rglob("*"):
        if ".cache" in f.relative_to(folder).parts or not f.is_file():
            continue
        if (
            f.suffix in {".bin", ".safetensors", ".json", ".yaml", ".pt", ".ckpt", ".jinja", ".txt"}
            and f.relative_to(folder).as_posix() not in spec["files"]
        ):
            raise ModelFileError(f"Unexpected inference file in model directory for {key}")
    return folder


def fetch(cfg, keys):
    from huggingface_hub import snapshot_download

    for key in keys:
        if key == "parrotlet" and cfg.asr_dir:
            verify(cfg, key)
            continue
        path = location(cfg, key)
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        spec = LOCK[key]
        required = sum(
            info["size"]
            for name, info in spec["files"].items()
            if not (path / name).is_file() or (path / name).stat().st_size != info["size"]
        )
        if shutil.disk_usage(path).free < required + 1024**3:
            raise OSError("Insufficient free disk for model plus 1 GiB reserve")
        snapshot_download(
            repo_id=spec["id"],
            revision=spec["revision"],
            local_dir=str(path),
            allow_patterns=list(spec["files"]),
            max_workers=2,
        )
        verify(cfg, key)
