"""CLI for private, offline speech processing."""

import argparse
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

from . import load_audio, load_chunks
from .config import Settings
from .diarization.nemotron import speaker_library
from .errors import explain
from .jobs import JobQueue, seconds_between
from .models import LOCK, fetch, required, verify
from .pipeline import run_pipeline, software
from .resources import survey
from .schema import MARKER, RATE
from .service import serve
from .storage import read, read_verified_run
from .transcribe import parse_failed

COMMANDS = (
    *("doctor", "inspect", "run", "verify", "fetch", "evaluate", "compare", "check-run"),
    *("worker", "submit", "jobs", "cancel"),
)
# Exit status of a finished run that still has failed intervals.
INCOMPLETE = 3


def parser():
    app = argparse.ArgumentParser(prog="parrotletx")
    subs = app.add_subparsers(dest="command", required=True)

    def profile(p):
        p.add_argument("--config", type=Path)
        p.add_argument("--models", help="Directory of pinned checkpoints")
        p.add_argument("--asr-dir", help="Verified existing Parrotlet snapshot")
        p.add_argument(
            "--languages",
            nargs="+",
            choices=["hi", "kn", "en"],
            help="Languages spoken in the recording, for word timing and the script lock",
        )

    p = subs.add_parser("inspect", help="Check audio and optional transcript bounds")
    p.add_argument("audio")
    p.add_argument("chunks", nargs="?")
    p = subs.add_parser("doctor", help="Check runtime, GPU and host memory for a profile")
    profile(p)
    p.add_argument("--device", choices=["cuda", "cpu"])
    for action in ["verify", "fetch"]:
        p = subs.add_parser(
            action,
            help="Verify local model files. Without names, all that the profile uses"
            if action == "verify"
            else "Download selected locked assets",
        )
        profile(p)
        # argparse checks an empty list against the choices, so verify checks names itself.
        names = {"nargs": "*"} if action == "verify" else {"nargs": "+", "choices": list(LOCK)}
        p.add_argument("assets", metavar="asset", help=", ".join(LOCK), **names)
    p = subs.add_parser(
        "worker", help="Keep the recognizer loaded and process a queue of recordings"
    )
    profile(p)
    p.add_argument("--queue", type=Path, required=True, help="Private directory of the queue")
    p.add_argument("--runs", type=Path, required=True, help="One private directory per job")
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument("--drain", action="store_true", help="Stop when the queue is empty")
    p = subs.add_parser("submit", help="Add recordings to the queue of a worker")
    p.add_argument("audio", nargs="+")
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument(
        "--languages", nargs="+", choices=["hi", "kn", "en"], help="Default: those of the worker"
    )
    p.add_argument("--again", action="store_true", help="Separate run of a finished recording")
    p = subs.add_parser("jobs", help="List the jobs of a queue with their states and times")
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--json", action="store_true", help="All fields, for programs")
    p = subs.add_parser("cancel", help="Cancel a waiting or running job")
    p.add_argument("job")
    p.add_argument("--queue", type=Path, required=True)
    p = subs.add_parser("run", help="Run or replay one recording")
    profile(p)
    p.add_argument("audio")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--chunks", help="Replay the supplied chunk transcript instead of generating new text"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument(
        "--script-lock",
        action=argparse.BooleanOptionalAction,
        help="Write only Latin letters and the letters of the selected languages",
    )
    p.add_argument(
        "--word-times",
        choices=["strict", "extended"],
        help="extended also keeps weak word times, marked as weak",
    )
    p.add_argument(
        "--quiet-speech",
        action=argparse.BooleanOptionalAction,
        help="Check stretches without detected speech again, alone and at normal volume",
    )
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-speakers", type=int)
    p.add_argument("--vad", choices=["energy", "silero"])
    p.add_argument(
        "--failure-policy",
        choices=["strict", "partial"],
        help="partial records windows without usable text and leaves the run incomplete",
    )
    p.add_argument("--no-align", action="store_const", const="none", dest="alignment")
    p.add_argument("--diarization", choices=["pyannote", "nemotron"], help="Speaker model")
    p.add_argument("--no-diarize", action="store_const", const="none", dest="diarization")
    p = subs.add_parser("evaluate", help="Score a session against human reference JSON")
    p.add_argument("session")
    p.add_argument("reference")
    p = subs.add_parser("check-run", help="Verify completed session and text export")
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Verify a run with failed intervals for review. It still cannot be finalized",
    )
    p = subs.add_parser("compare", help="Compare paired sessions on the same recording")
    p.add_argument("first")
    p.add_argument("second")
    return app


def table(jobs, worker):
    """The queue for people. Times are rounded, and the newest job comes last."""

    def cell(value):
        return "-" if value is None else f"{value:.0f} s"

    lines = [
        f"worker: {worker}",
        f"{'STATE':<16} {'WAITED':>7} {'WORKED':>7}  {'LANGUAGES':<9} JOB",
    ]
    for job in jobs:
        measured = job.get("metrics") or {}
        waited = measured.get("queue_seconds")
        if waited is None and job["state"] == "processing":
            waited = seconds_between(
                job["submitted_at"], job.get("started_at", job["submitted_at"])
            )
        languages = " ".join(job["languages"] or ["profile"])
        line = f"{job['state']:<16} {cell(waited):>7} {cell(measured.get('processing_seconds')):>7}"
        lines.append(f"{line}  {languages:<9} {job['id']}")
        if job["state"] == "failed" and job["errors"]:
            lines.append(f"    {job['errors'][-1]['message']}")
    return "\n".join(lines)


def queue_command(args):
    queue = JobQueue(args.queue)
    if args.command == "submit":
        jobs = [queue.submit(a, args.languages, again=args.again) for a in args.audio]
        return {"submitted": [job["id"] for job in jobs]}
    if args.command == "cancel":
        return {"job": args.job, "state": queue.cancel(args.job)}
    status = queue.folder / "worker.json"
    status = read(status) if status.is_file() else {}
    if not queue.has_worker():
        status = {"state": "not running", "message": status.get("message")}
    jobs = queue.jobs()
    if args.json:
        return {"worker": status, "jobs": jobs}
    reason = f". {status['message']}" if status.get("message") else ""
    return table(jobs, status.get("state", "loading") + reason)


def execute(args):
    if args.command in ("submit", "cancel", "jobs"):
        return queue_command(args)
    if args.command == "inspect":
        audio = load_audio(args.audio)
        chunks = load_chunks(args.chunks, len(audio), allow_partial=True) if args.chunks else []
        return {
            "audio_seconds": len(audio) / RATE,
            "chunks": len(chunks),
            "covered_seconds": sum(c.span.end - c.span.start for c in chunks) / RATE,
            "markers": sum(len(MARKER.findall(c.text)) for c in chunks),
            "over_30s": sum(c.span.end - c.span.start > 30 * RATE for c in chunks),
            "failed_intervals": len(parse_failed(read(args.chunks))) if args.chunks else 0,
            "check": "bounds_only",
        }
    if args.command == "check-run":
        session = read_verified_run(args.folder, allow_incomplete=args.allow_incomplete)
        failed = len(session.get("failed_intervals") or [])
        return {
            "verified": True,
            "complete": not failed,
            "failed_intervals": failed,
            "words": len(session["words"]),
            "clinician_review_required": session["clinician_review_required"],
        }
    if args.command == "compare":
        from .evaluation import compare

        return compare(read(args.first), read(args.second))
    if args.command == "evaluate":
        from .evaluation import evaluate

        return evaluate(read(args.session), read(args.reference))
    cfg = Settings.load(
        args.config, **{k: v for k, v in vars(args).items() if k in Settings.__dataclass_fields__}
    )
    if args.command == "worker":
        return {"finished": serve(JobQueue(args.queue), args.runs, cfg, drain=args.drain)}
    if args.command == "doctor":
        report = {
            "versions": software(),
            "ffmpeg": bool(shutil.which("ffmpeg")),
            "model_bytes": {
                k: sum(x["size"] for x in m["files"].values()) for k, m in LOCK.items()
            },
            "free_bytes": shutil.disk_usage(Path.cwd()).free,
            "gpu": None,
        }
        if report["versions"]["torch"]:
            import torch

            if torch.cuda.is_available():
                report.update(
                    gpu=torch.cuda.get_device_name(), free_vram_bytes=torch.cuda.mem_get_info()[0]
                )
            measured, problems = survey(cfg)
        else:
            measured, problems = survey(replace(cfg, device="cpu"))
            if cfg.device == "cuda":
                problems.append("PyTorch is not installed. Use --device cpu for replay only")
        if not report["ffmpeg"]:
            problems.append("FFmpeg is not installed")
        if cfg.diarization == "nemotron":
            try:
                report["speaker_transformers"] = speaker_library()
            except ImportError as exc:
                problems.append(str(exc))
        return {**report, **measured, "ready": not problems, "problems": problems}
    if args.command == "fetch":
        fetch(cfg, args.assets)
        return {"verified": args.assets}
    if args.command == "verify":
        assets = args.assets or required(cfg)
        for k in assets:
            verify(cfg, k)
        return {"verified": assets}
    session = run_pipeline(args.audio, args.out, cfg, chunks_path=args.chunks, resume=args.resume)
    return {"status": session["status"], "session_id": session["session_id"], **session["summary"]}


def main():
    argv = sys.argv[1:]
    if len(argv) == 2 and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv.insert(0, "inspect")
    args = parser().parse_args(argv)
    try:
        report = execute(args)
        if isinstance(report, str):
            print(report)
        else:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    except Exception as exc:
        # Avoid printing library exceptions with paths, private text or tokens.
        message = explain(exc) or "Check input, models, profile and run directory"
        print(
            f"{args.command} failed ({type(exc).__name__}). {message.rstrip('.')}.", file=sys.stderr
        )
        raise SystemExit(1) from None
    if args.command == "doctor" and not report["ready"]:
        raise SystemExit(1)
    if args.command == "run" and report["status"] == "incomplete":
        raise SystemExit(INCOMPLETE)
    if args.command == "worker" and report["finished"].get("failed"):
        raise SystemExit(1)
    if args.command == "worker" and report["finished"].get("incomplete"):
        raise SystemExit(INCOMPLETE)


if __name__ == "__main__":
    main()
