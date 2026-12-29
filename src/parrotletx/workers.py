"""Run heavy stages in fresh processes and release accelerator memory on exit."""

import gc
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .alignment.multilingual import align_multilingual
from .batching import transcribe_windows
from .models import location, offline, verify
from .providers import DEFAULTS
from .schema import Chunk, Span
from .storage import read, write
from .transcribe import align
from .vads.windows import energy_windows, speech_windows


def _execute(stage, cfg, audio, inputs, registry):
    factories = {**DEFAULTS, **registry}
    started = perf_counter()
    stats = {"loads": []}
    use_cuda = cfg.device == "cuda" and stage != "vad"
    if use_cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.cuda.reset_peak_memory_stats()
        stats["gpu"] = torch.cuda.get_device_name()

    def load(name, *args):
        gc.collect()
        start = perf_counter()
        provider = factories[name](cfg, *args)
        if use_cuda:
            torch.cuda.synchronize()
        stats["loads"].append(
            {
                "provider": name,
                "language": args[0] if args else None,
                "seconds": round(perf_counter() - start, 4),
            }
        )
        return provider

    if stage == "vad":
        if cfg.vad == "energy":
            windows = energy_windows(audio) if np.any(audio) else []
            cuts = [s.end for s in windows[:-1]]
            regions = None
        else:
            regions = load(cfg.vad).detect(audio)
            windows, cuts = speech_windows(audio, regions, cfg)
        result = {
            "regions": None if regions is None else [vars(s) for s in regions],
            "windows": [vars(s) for s in windows],
            "forced_cuts": cuts,
        }
    elif stage == "asr":
        windows = [Span(**x) for x in inputs]
        retries = []
        chunks = transcribe_windows(audio, windows, load(cfg.asr), cfg.batch_size, retries=retries)
        stats["oom_retries"] = retries
        result = [{"id": c.id, "span": vars(c.span), "text": c.text} for c in chunks]
    elif stage == "alignment":
        chunks = [Chunk(c["id"], Span(**c["span"]), c["text"]) for c in inputs]
        paths = {k: location(cfg, k) for k in cfg.languages}
        if cfg.alignment in registry:
            words = align(audio, chunks, load(cfg.alignment))
        else:
            words = align_multilingual(audio, chunks, paths, lambda lang: load(cfg.alignment, lang))
        result = [{**vars(w), "span": vars(w.span) if w.span else None} for w in words]
    elif stage == "diarization":
        timeline = load(cfg.diarization).diarize(audio)

        def rows(turns):
            if turns is None:
                return None
            return [dict(span=vars(t.span), speaker=t.speaker) for t in turns]

        result = dict(regular=rows(timeline.regular), exclusive=rows(timeline.exclusive))
    else:
        raise ValueError("Unknown pipeline stage")
    if use_cuda:
        torch.cuda.synchronize()
        stats["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 4)
        stats["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 4)
    stats["stage_seconds"] = round(perf_counter() - started, 4)
    stats["load_seconds"] = round(sum(m["seconds"] for m in stats["loads"]), 4)
    stats["processing_seconds"] = round(stats["stage_seconds"] - stats["load_seconds"], 4)
    return result, stats


def _child(stage, cfg, cache, inputs, assets, registry):
    offline()
    # Never forward service credentials to inference libraries.
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    path = Path(cache)
    try:
        for key in assets:
            verify(cfg, key)
        audio = np.load(path / "audio.npy", mmap_mode="c", allow_pickle=False)
        data, metrics = _execute(stage, cfg, audio, inputs, registry)
        write(path / "result.json", {"data": data, "metrics": metrics})
    except Exception as exc:
        # Third-party exceptions can contain transcripts, tokens or paths.
        import traceback

        frames = traceback.extract_tb(exc.__traceback__)
        local = [
            f"{Path(f.filename).name}:{f.lineno}" for f in frames if "parrotletx" in f.filename
        ]
        write(path / "result.json", {"error": type(exc).__name__, "location": local[-3:]})


def isolated(stage, cfg, cache, inputs, assets, registry):
    started = perf_counter()
    result = Path(cache) / "result.json"
    result.unlink(missing_ok=True)
    process = mp.get_context("spawn").Process(
        target=_child, args=(stage, cfg, cache, inputs, assets, registry)
    )
    process.start()
    try:
        process.join(cfg.worker_timeout)
        if process.is_alive():
            raise TimeoutError(f"{stage} timed out")
        if process.exitcode != 0 or not result.is_file():
            raise RuntimeError(f"{stage} worker exited with code {process.exitcode}")
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
        process.close()
    body = read(result)
    result.unlink()
    if "error" in body:
        raise RuntimeError(
            f"{stage} failed ({body['error']}, {body['location']}). Check models, device and profile"
        )
    body["metrics"]["wall_seconds"] = round(perf_counter() - started, 4)
    return body["data"], body["metrics"]
