"""Run heavy stages in fresh processes and release accelerator memory on exit."""

import gc
import multiprocessing as mp
import os
import shutil
import signal
import threading
import traceback
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

from .alignment.multilingual import align_multilingual
from .batching import transcribe_windows
from .errors import StageError, StageTimeout, explain, in_package, kind_of
from .models import location, offline, verify
from .providers import DEFAULTS
from .resources import release_gpu, require
from .schema import Chunk, Span
from .storage import WindowStore, read, write
from .transcribe import align
from .vads.windows import plan_windows


class Interrupted(SystemExit):
    """Unwind on a termination signal so that workers and private audio are removed."""


@contextmanager
def stoppable():
    """Turn SIGTERM and SIGHUP into an orderly stop. An application's own handlers win."""
    previous = []

    def stop(signum, frame):
        # Cleanup runs once. A second request must not interrupt it.
        for item in previous:
            signal.signal(item, signal.SIG_IGN)
        raise Interrupted(128 + signum)

    if threading.current_thread() is threading.main_thread():
        for item in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(item) is signal.SIG_DFL:
                previous.append(item)
                signal.signal(item, stop)
    try:
        yield
    finally:
        for item in previous:
            signal.signal(item, signal.SIG_DFL)


def _follow_parent(cache):
    """Stop and remove the private audio if the parent dies without cleaning up."""
    parent = mp.parent_process()

    def watch():
        parent.join()
        shutil.rmtree(cache, ignore_errors=True)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _execute(stage, cfg, audio, inputs, registry, checkpoint, loaded=None, progress=None):
    factories = {**DEFAULTS, **registry}
    started = perf_counter()
    stats = {"loads": []}
    use_cuda = cfg.device == "cuda" and stage != "vad"
    if use_cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the GPU runtime or select device='cpu'")
        torch.cuda.reset_peak_memory_stats()
        stats["gpu"] = torch.cuda.get_device_name()

    def load(name, *args):
        if loaded and name in loaded:
            return loaded[name]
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
        detector = None if cfg.vad == "energy" else load(cfg.vad)
        plan = plan_windows(audio, cfg, detector)
        result = {
            "regions": None if plan.regions is None else [vars(s) for s in plan.regions],
            "windows": [vars(s) for s in plan.windows],
            "forced_cuts": plan.cuts,
            "quiet": [vars(s) for s in plan.quiet],
            "tentative": plan.tentative,
        }
    elif stage == "asr":
        windows = [Span(**x) for x in inputs["windows"]]
        retries = []
        silent = []
        failures = [] if cfg.failure_policy == "partial" else None
        store = WindowStore(*checkpoint)
        chunks = transcribe_windows(
            audio,
            windows,
            load(cfg.asr),
            cfg.batch_size,
            retries=retries,
            progress_callback=progress,
            failures=failures,
            store=store,
            tentative=inputs["tentative"],
            silent=silent,
        )
        stats["oom_retries"] = retries
        stats["windows"] = {
            "planned": len(windows),
            "reused": store.reused,
            "failed": len(failures or []),
        }
        result = {
            "chunks": [{**vars(c), "span": vars(c.span)} for c in chunks],
            "failed": [{**vars(f), "span": vars(f.span)} for f in failures or []],
            "batch_sizes": sorted(store.batch_sizes),
            "silent": silent,
        }
    elif stage == "alignment":
        chunks = [Chunk(c["id"], Span(**c["span"]), c["text"]) for c in inputs]
        paths = {k: location(cfg, k) for k in cfg.languages}
        if cfg.alignment in registry:
            words = align(audio, chunks, load(cfg.alignment))
        else:
            words = align_multilingual(
                audio,
                chunks,
                paths,
                lambda lang: load(cfg.alignment, lang),
                extended=cfg.word_times == "extended",
            )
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


def _child(stage, cfg, cache, inputs, assets, registry, checkpoint):
    # A keyboard interrupt reaches the whole process group. The parent stops this worker.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _follow_parent(cache)
    offline()
    # Never forward service credentials to inference libraries.
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    path = Path(cache)
    try:
        # Check capacity before hashing about 10 GB of weights.
        available = require(cfg) if stage == "asr" else None
        for key in assets:
            verify(cfg, key)
        audio = np.load(path / "audio.npy", mmap_mode="c", allow_pickle=False)
        data, metrics = _execute(stage, cfg, audio, inputs, registry, checkpoint)
        if available:
            metrics["available_before_load"] = available
        write(path / "result.json", {"data": data, "metrics": metrics})
    except Exception as exc:
        write(path / "result.json", _described(exc))


def _described(exc):
    """Third-party exceptions can contain transcripts, tokens or paths. Keep only the class name,
    places in this package and messages written by it.
    """
    frames = traceback.extract_tb(exc.__traceback__)
    local = [f"{Path(f.filename).name}:{f.lineno}" for f in frames if in_package(f.filename)]
    return dict(
        error=type(exc).__name__, location=local[-3:], message=explain(exc), kind=kind_of(exc)
    )


def _failure(stage, body):
    message = body["message"] or "Check models, device and profile"
    resume = " Any finished windows are saved for --resume" if stage == "asr" else ""
    raise StageError(
        f"{stage} failed ({body['error']}, {body['location']}). {message}.{resume}",
        stage=stage,
        kind=body["kind"],
    )


def resident(stage, cfg, audio, inputs, loaded, checkpoint, progress):
    """Run speech detection or recognition here, with providers that stay loaded.

    The data and the metrics have the same form as those of an isolated stage.
    """
    started = perf_counter()
    try:
        data, metrics = _execute(stage, cfg, audio, inputs, {}, checkpoint, loaded, progress)
    except Exception as exc:
        body = _described(exc)
    else:
        body = None
    # The next stages run in processes of their own and need this memory.
    release_gpu()
    if body:
        _failure(stage, body)
    metrics["wall_seconds"] = round(perf_counter() - started, 4)
    return data, metrics


def isolated(stage, cfg, cache, inputs, assets, registry, checkpoint=None):
    started = perf_counter()
    result = Path(cache) / "result.json"
    result.unlink(missing_ok=True)
    process = mp.get_context("spawn").Process(
        target=_child, args=(stage, cfg, cache, inputs, assets, registry, checkpoint)
    )
    resume = " Any finished windows are saved for --resume" if stage == "asr" else ""
    try:
        process.start()
        process.join(cfg.worker_timeout)
        if process.is_alive():
            raise StageTimeout(
                f"{stage} timed out. Raise worker_timeout.{resume}", stage=stage, kind="timeout"
            )
        if process.exitcode < 0:
            raise StageError(
                f"{stage} worker was killed by signal {-process.exitcode}. "
                f"Check host memory and the container limit.{resume}",
                stage=stage,
                kind="crashed",
            )
        if process.exitcode != 0 or not result.is_file():
            raise StageError(
                f"{stage} worker exited with code {process.exitcode}.{resume}",
                stage=stage,
                kind="crashed",
            )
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
        _failure(stage, body)
    body["metrics"]["wall_seconds"] = round(perf_counter() - started, 4)
    return body["data"], body["metrics"]
