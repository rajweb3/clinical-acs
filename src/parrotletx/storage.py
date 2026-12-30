"""Atomic per-run artifacts. A directory belongs to exactly one input audio."""

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .schema import Chunk
from .session import partial_text

WINDOWS = "asr-windows"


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


def discard_leftovers(folder):
    """Remove private worker audio and unfinished writes from a run that was killed.

    Call only while holding the exclusive run lock.
    """
    for path in folder.glob(".worker-*"):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
    for path in (*folder.glob(".px-*"), *folder.glob(f"{WINDOWS}/.px-*")):
        path.unlink()


class WindowStore:
    """One atomic file per recognized window, so an interrupted stage keeps its progress."""

    def __init__(self, folder, key):
        self.folder = Path(folder)
        self.key = key
        self.reused = 0
        self.batch_sizes = set()

    def _path(self, window_id):
        return self.folder / f"{window_id}.json"

    def load(self, window_id, span):
        path = self._path(window_id)
        if not path.exists():
            return None
        try:
            saved = read(path)
            if saved["key"] != self.key:
                return None
            data = saved["data"]
            valid = digest(data) == saved["digest"] and data["id"] == window_id
            valid = valid and data["span"] == vars(span)
        except (ValueError, KeyError, TypeError):
            valid = False
        if not valid:
            raise ValueError("Damaged ASR window checkpoint. Use a new run directory")
        self.reused += 1
        self.batch_sizes.add(data["batch_size"])
        return Chunk(window_id, span, data["text"])

    def save(self, chunk, batch_size):
        self.folder.mkdir(mode=0o700, exist_ok=True)
        data = dict(id=chunk.id, span=vars(chunk.span), text=chunk.text, batch_size=batch_size)
        write(self._path(chunk.id), dict(key=self.key, data=data, digest=digest(data)))
        self.batch_sizes.add(batch_size)


class Checkpoints:
    def __init__(self, folder, resume):
        self.folder = folder
        self.resume = resume
        self.report = {}

    def stage(self, name, key, execute, *, reusable=lambda data: True):
        path = self.folder / (name + ".json")
        if self.resume and path.exists():
            saved = read(path)
            if saved["key"] == key:
                if digest(saved["data"]) != saved["digest"]:
                    raise ValueError(f"Damaged {name} checkpoint")
                if reusable(saved["data"]):
                    self.report[name] = {"cached": True, "original": saved["metrics"]}
                    return saved["data"]
        data, stats = execute()
        write(path, dict(key=key, data=data, digest=digest(data), metrics=stats))
        self.report[name] = {"cached": False, **stats}
        return data


def read_verified_run(folder, *, allow_incomplete=False):
    """Read a completed session under a shared lock and verify its exported text.

    A session with failed intervals is rejected unless allow_incomplete is set. Use that
    option for review only, never as approval to finalize a clinical document.
    """
    import fcntl

    folder = Path(folder)
    with (folder / ".lock").open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Output directory is in use") from None
        state = read(folder / "state.json")
        status = state.get("status")
        if status == "incomplete" and not allow_incomplete:
            raise ValueError("Run is incomplete. Failed intervals need review before any use")
        if status not in ("complete", "incomplete"):
            raise ValueError("Run is incomplete. Resume it or start a new run")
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
        failed = session.get("failed_intervals") or []
        if bool(failed) != (status == "incomplete"):
            raise ValueError("Run state and failed intervals disagree")
        name, text = (
            ("transcript.partial.txt", partial_text(session))
            if failed
            else ("transcript.txt", session["transcript"])
        )
        if (folder / name).read_bytes() != (text + "\n").encode("utf-8"):
            raise ValueError("Transcript export mismatch")
        return session
