"""Keep the recognizer loaded and work through a private queue, one recording at a time.

A supervisor owns the queue and starts one engine process, which holds the model. Word times
and speakers still run in processes of their own. When the engine crashes, hangs or loses the
GPU, the supervisor starts a new one, and the job continues with its saved windows.
"""

import json
import multiprocessing as mp
import os
import shutil
import signal
import threading
import time
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from .asr import load_model
from .errors import explain, kind_of
from .jobs import file_sha256, now, seconds_between
from .models import offline, present, required
from .pipeline import run_pipeline
from .resources import GIB, gpu_free, host_free, process_memory, release_gpu
from .storage import discard_leftovers, locked, read, write
from .workers import Interrupted, stoppable

POLL = 0.5
# The engine asks for a successor, because this process should not touch the GPU again.
FRESH = 75
# Nothing can be saved on a full disk. The worker stops before that happens.
FREE_DISK = GIB
# Failed starts in a row, without one finished job in between, before the supervisor gives up.
RESTARTS = 3
# Extra time beyond worker_timeout, so that a stage reports its own timeout first.
GRACE = 60
# The same job can succeed in a new process. Every other error would only happen again.
RETRY = {"out_of_memory", "gpu_error", "disk_full", "crashed", "timeout"}


class Cancelled(Interrupted):
    """The operator cancelled the running job."""


def announce(event, **fields):
    """One line per event for the operator. Never paths, transcripts or library messages."""
    print(json.dumps({"time": now(), "event": event, **fields}), flush=True)


def _gib(value):
    return None if value is None else round(value / GIB, 2)


class Meter(threading.Thread):
    """Free memory before, during and after a job. The lowest value counts other processes too."""

    def __init__(self, device):
        super().__init__(daemon=True)
        self.probes = {"host": host_free}
        if device == "cuda":
            self.probes["gpu"] = gpu_free
        self.values = [self.read()]
        self.done = threading.Event()

    def read(self):
        values = {}
        for name, probe in self.probes.items():
            try:
                values[name] = probe()
            except RuntimeError:
                # A lost GPU does not answer. The job has its own error for that.
                values[name] = None
        return values

    def run(self):
        while not self.done.wait(0.25):
            self.values.append(self.read())

    def finish(self):
        self.done.set()
        self.join()
        self.values.append(self.read())
        report = {}
        for name in self.probes:
            values = [row[name] for row in self.values]
            lowest = min((x for x in values if x is not None), default=None)
            report[f"{name}_free_gib"] = dict(
                before=_gib(values[0]), lowest=_gib(lowest), after=_gib(values[-1])
            )
        return report


def _measured(job, output, meter, started, load_seconds, finished):
    # Without a finished run, this file could only belong to an earlier attempt.
    report = read(output / "benchmark.json") if finished else {"stages": {}}
    release_gpu()
    return dict(
        audio_seconds=report.get("audio_duration_seconds"),
        # Part of the time in the queue, if the job had to wait for the model.
        model_load_seconds=load_seconds,
        queue_seconds=round(seconds_between(job["submitted_at"], job["started_at"]), 3),
        stage_seconds={
            name: None if row["cached"] else row["wall_seconds"]
            for name, row in report["stages"].items()
        },
        processing_seconds=round(time.perf_counter() - started, 3),
        gpu_peak_gib={
            name: row["peak_reserved_gib"]
            for name, row in report["stages"].items()
            if row.get("peak_reserved_gib")
        },
        engine_gib=_gib(process_memory()),
        **meter.finish(),
    )


def _process(queue, runs, model, job, options, beat, load_seconds):
    """Run one job. Return True if the next job needs a new process."""
    output = runs / job["id"]
    cfg = model.settings

    def progress(stage, fraction):
        beat.value = time.monotonic()
        if queue.cancel_requested(job["id"]):
            raise Cancelled

    started = time.perf_counter()
    meter = Meter(cfg.device)
    meter.start()
    kind = message = None
    try:
        if job["languages"]:
            cfg = replace(cfg, languages=tuple(job["languages"]))
        for key in required(cfg):
            present(cfg, key)
        if file_sha256(job["audio"]) != job["audio_sha256"]:
            raise ValueError("The recording changed after it was submitted")
        session = run_pipeline(
            job["audio"],
            output,
            cfg,
            resume=(output / "run.json").is_file(),
            recognizer=model,
            progress_callback=progress,
            **options,
        )
        state = "incomplete" if session["status"] == "incomplete" else "review_required"
        # Keep no reference to a transcript while the next recording is processed.
        del session
    except Cancelled:
        state = "cancelled"
    except Exception as exc:
        state, kind = "failed", kind_of(exc)
        if kind == "internal" and isinstance(exc, (OSError, ValueError)):
            kind = "invalid_input"
        message = explain(exc) or "Unexpected error. Check the recording, models and profile"
    finished = state in ("review_required", "incomplete")
    job["metrics"] = _measured(job, output, meter, started, load_seconds, finished)
    if kind is None:
        queue.finish(job, state)
    else:
        state = queue.fail(job, kind, message, retry=kind in RETRY)
    announce("job", job_id=job["id"], state=state, error=kind, metrics=job["metrics"])
    return state, kind in RETRY or kind == "internal"


def _disk_is_low(*folders):
    return min(shutil.disk_usage(x).free for x in folders) < FREE_DISK


def _stop_with_parent():
    def watch():
        mp.parent_process().join()
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, daemon=True).start()


def _engine(queue, runs, cfg, loader, options, drain, beat, sender):
    # A keyboard interrupt reaches the whole process group. The supervisor stops this process.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with stoppable():
        _stop_with_parent()
        offline()
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            os.environ.pop(key, None)
        started = time.perf_counter()
        try:
            model = loader(config=cfg)
        except Exception as exc:
            sender.send(("failed", explain(exc) or "Check models, device and profile"))
            raise SystemExit(1) from None
        load_seconds = round(time.perf_counter() - started, 3)
        sender.send(("ready", load_seconds))
        ready = now()
        # The connection closes before the model. The supervisor then waits only a short time.
        with model, sender:
            while True:
                beat.value = time.monotonic()
                if _disk_is_low(queue.folder, runs):
                    # The supervisor sees the same and stops.
                    raise SystemExit(FRESH)
                job = queue.claim()
                if job is None:
                    if drain:
                        return
                    time.sleep(POLL)
                    continue
                waited = load_seconds if job["submitted_at"] < ready else 0.0
                state, fresh = _process(queue, runs, model, job, options, beat, waited)
                load_seconds = 0.0
                sender.send(("job", state))
                if fresh:
                    raise SystemExit(FRESH)


def _settle(queue, runs, kind="crashed"):
    """Remove private audio that a lost engine left behind, then settle its jobs."""
    for job in queue.jobs(["processing"]):
        folder = runs / job["id"]
        if folder.is_dir():
            with suppress(RuntimeError), locked(folder):
                discard_leftovers(folder)
    return queue.recover(kind)


def _watch(process, receiver, beat, limit, notice):
    """Follow one engine until it ends. Return True if it had to be stopped because it hung."""
    while time.monotonic() - beat.value <= limit:
        try:
            if receiver.poll(0.2):
                notice(*receiver.recv())
        except EOFError:
            # The engine is about to end. The driver can hang even then.
            process.join(GRACE)
            break
    hung = process.is_alive()
    if hung:
        process.kill()
        process.join()
    return hung


def _follow(cfg, arguments, notice):
    """Start one engine and stay with it. Return its exit status and whether it hung."""
    context = mp.get_context("spawn")
    # Without a lock, because an engine that is killed could keep it forever.
    beat = context.Value("d", time.monotonic(), lock=False)
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_engine, args=(*arguments, beat, sender))
    process.start()
    sender.close()
    try:
        # A stage may use all of worker_timeout. Only a longer silence is a hang.
        hung = _watch(process, receiver, beat, cfg.worker_timeout + GRACE, notice)
    except BaseException:
        process.terminate()
        process.join(30)
        if process.is_alive():
            process.kill()
            process.join()
        raise
    finally:
        receiver.close()
    return process.exitcode, hung


def serve(
    queue,
    runs,
    cfg,
    *,
    drain=False,
    loader=load_model,
    registry=None,
    registry_revision=None,
):
    """Process a JobQueue until a signal arrives, or with drain until it is empty.

    Every recording gets a private directory with the name of its job under runs. Returns how
    many jobs ended in which state. loader is called with config and returns an open model.
    """
    runs = Path(runs).expanduser().absolute()
    runs.mkdir(mode=0o700, parents=True, exist_ok=True)
    options = dict(registry=registry, registry_revision=registry_revision)
    counts = {}
    status = dict(started_at=now(), load_seconds=None, restarts=0)
    unproductive = 0

    def report(state, message=None, **changes):
        status.update(changes, state=state, message=message)
        write(queue.folder / "worker.json", status)

    def count(states):
        for state in states:
            if state != "queued":
                counts[state] = counts.get(state, 0) + 1

    def notice(event, value):
        nonlocal unproductive
        if event == "ready":
            report("ready", load_seconds=value)
            announce("ready", load_seconds=value)
        elif event == "failed":
            report("failed", value)
        else:
            count([value])
            unproductive = unproductive if value == "queued" else 0

    with stoppable(), queue.worker():
        try:
            count(_settle(queue, runs))
            while True:
                if _disk_is_low(queue.folder, runs):
                    raise RuntimeError(
                        "Less than 1 GiB of disk space is free. Free some and start the worker again"
                    )
                report("loading")
                try:
                    arguments = (queue, runs, cfg, loader, options, drain)
                    code, hung = _follow(cfg, arguments, notice)
                except BaseException:
                    # An intended stop. The running job returns to its place in the queue.
                    _settle(queue, runs, None)
                    raise
                if code == 0:
                    return counts
                count(_settle(queue, runs, "timeout" if hung else "crashed"))
                unproductive += 1
                # A model that never loaded will not load now. Later the GPU may need a moment.
                hopeless = status["state"] == "failed" and not status["restarts"]
                if hopeless or unproductive > RESTARTS:
                    raise RuntimeError(
                        status["message"]
                        or "The worker failed several times in a row. "
                        "Check the GPU, memory and models"
                    )
                status["restarts"] += 1
                announce("restart", number=status["restarts"], hung=hung, exit_status=code)
                # The driver needs a moment to release the memory of a process that was killed.
                time.sleep(min(5, unproductive))
        except RuntimeError as exc:
            # The next look at the queue should tell why nobody works on it.
            report("stopped", explain(exc))
            raise
