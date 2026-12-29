"""Atomic per-run artifacts. A directory belongs to exactly one input audio."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def write(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".px-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if isinstance(data, str):
                f.write(data)
            else:
                json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(tmp).unlink(missing_ok=True)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def locked(folder):
    import fcntl

    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if folder.is_symlink() or folder.stat().st_mode & 0o077:
        raise PermissionError("Use a private run directory with mode 0700")
    with (folder / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Output directory is in use") from None
        try:
            yield
        except BaseException as error:
            state = folder / "state.json"
            if state.exists() and not state.is_symlink():
                saved = read(state)
                if saved.get("status") == "running":
                    write(state, {**saved, "status": "failed", "error_type": type(error).__name__})
            raise


class Checkpoints:
    def __init__(self, folder, resume):
        self.folder = folder
        self.resume = resume
        self.report = {}

    def stage(self, name, spec, execute):
        path = self.folder / (name + ".json")
        key = digest(spec)
        if self.resume and path.exists():
            saved = read(path)
            if saved["key"] == key:
                if digest(saved["data"]) != saved["digest"]:
                    raise ValueError(f"Damaged {name} checkpoint")
                self.report[name] = {"cached": True, "original": saved["metrics"]}
                return saved["data"]
        data, stats = execute()
        write(path, dict(key=key, data=data, digest=digest(data), metrics=stats))
        self.report[name] = {"cached": False, **stats}
        return data


def read_verified_run(folder):
    """Read a completed session under a shared lock and verify its exported text."""
    import fcntl

    folder = Path(folder)
    with (folder / ".lock").open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Output directory is in use") from None
        state = read(folder / "state.json")
        if state.get("status") != "complete":
            raise ValueError("Run is incomplete")
        session = read(folder / "session.json")
        if state.get("session_digest") != digest(session):
            raise ValueError("Session digest mismatch")
        run = read(folder / "run.json")
        benchmark = read(folder / "benchmark.json")
        if any(
            record.get("session_id") != session["session_id"] for record in (state, run, benchmark)
        ):
            raise ValueError("Inconsistent session identifiers")
        if (
            run["audio_sha256"] != session["audio"]["sha256"]
            or benchmark["summary"] != session["summary"]
        ):
            raise ValueError("Run metadata mismatch")
        if (folder / "transcript.txt").read_bytes() != (session["transcript"] + "\n").encode(
            "utf-8"
        ):
            raise ValueError("Transcript export mismatch")
        return session
