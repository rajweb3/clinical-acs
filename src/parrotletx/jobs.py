"""A private job queue in a directory. Every job is one file, and its folder is its state.

A job changes its state by a rename, which either happens completely or not at all. Two
processes can therefore never own the same job, and a crash never loses one.
"""

import hashlib
import os
import re
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from .config import Settings
from .storage import digest, read, write

STATES = ("queued", "processing", "review_required", "incomplete", "failed", "cancelled")
# These can be submitted again. The run continues with the windows that it already has.
REPEATABLE = ("incomplete", "failed", "cancelled")
ATTEMPTS = 2


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def seconds_between(start, end):
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


class JobQueue:
    def __init__(self, folder):
        self.folder = Path(folder).expanduser().absolute()
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.folder.is_symlink() or self.folder.stat().st_mode & 0o077:
            raise PermissionError("Use a private queue directory with mode 0700")
        for state in STATES:
            (self.folder / state).mkdir(mode=0o700, exist_ok=True)

    def _path(self, state, key):
        if not re.fullmatch("[A-Za-z0-9_-]{1,99}", key):
            raise ValueError("Invalid job ID")
        return self.folder / state / f"{key}.json"

    def _flag(self, key):
        """This file asks the worker to cancel its running job."""
        return self.folder / "processing" / f"{key}.cancel"

    @contextmanager
    def _lock(self, name, *, wait):
        import fcntl

        private = partial(os.open, mode=0o600)
        with open(self.folder / name, "a", opener=private) as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError:
                raise RuntimeError("Another worker is using this queue") from None
            yield

    def worker(self):
        """Own the queue as its only worker."""
        return self._lock(".worker.lock", wait=False)

    def has_worker(self):
        try:
            with self.worker():
                return False
        except RuntimeError:
            return True

    def jobs(self, states=STATES):
        """Jobs in the order of their submission, each with its state."""
        found = {}
        for state in states:
            for path in (self.folder / state).glob("*.json"):
                try:
                    # A job that moves on while this loop runs is found again in its new folder.
                    found[path.stem] = dict(read(path), state=state)
                except FileNotFoundError:
                    continue
        return sorted(found.values(), key=lambda job: (job["submitted_at"], job["id"]))

    def submit(self, audio, languages=None, *, again=False):
        """Add one recording. The same recording with the same languages is accepted once.

        again starts a separate run of a recording that is already finished.
        """
        path = Path(audio).expanduser().resolve(strict=True)
        if languages is not None:
            languages = list(Settings(languages=tuple(languages)).languages)
        content = file_sha256(path)
        name = re.sub(r"[^A-Za-z0-9_-]+", "-", path.stem).strip("-")[:60] or "recording"
        # The same sound is the same recording, also under another file name.
        identity = digest([content, sorted(languages or [])])[:16]
        job = dict(
            schema="parrotletx/job/1",
            id=None,
            audio=str(path),
            audio_sha256=content,
            languages=languages,
            submitted_at=now(),
            attempts=0,
            errors=[],
        )
        with self._lock(".submit.lock", wait=True):
            taken = {
                p.stem: state for state in STATES for p in (self.folder / state).glob("*.json")
            }
            base = next((k for k in taken if k.endswith(f"-{identity}")), f"{name}-{identity}")
            key, number = base, 1
            while again and key in taken:
                number += 1
                key = f"{base}-{number}"
            job["id"] = key
            state = taken.get(key)
            if state in REPEATABLE:
                old = self._path(state, key)
                job["errors"] = read(old)["errors"]
                write(old, job)
                os.rename(old, self._path("queued", key))
            elif state:
                raise ValueError(
                    f"This recording is already in the queue with state {state}. "
                    "Use --again for a separate run"
                )
            else:
                write(self._path("queued", key), job)
        return dict(job, state="queued")

    def claim(self):
        """Take the oldest waiting job, or None."""
        for job in self.jobs(["queued"]):
            path = self._path("processing", job["id"])
            # A request that came too late for an earlier run must not stop this one.
            self._flag(job["id"]).unlink(missing_ok=True)
            try:
                os.rename(self._path("queued", job["id"]), path)
            except FileNotFoundError:
                # Somebody cancelled it a moment ago.
                continue
            job = read(path)
            job.update(started_at=now(), attempts=job["attempts"] + 1)
            write(path, job)
            return job
        return None

    def _move(self, key, state):
        """Let go of a job. Return its new state."""
        os.rename(self._path("processing", key), self._path(state, key))
        if self.cancel_requested(key):
            self._flag(key).unlink()
            if state == "queued":
                # The request holds, although the job stopped for another reason.
                return self.cancel(key)
        return state

    def finish(self, job, state, **fields):
        # The outcome is saved before the move, so a crash in between can complete it later.
        write(
            self._path("processing", job["id"]),
            {**job, **fields, "outcome": state, "finished_at": now()},
        )
        return self._move(job["id"], state)

    def give_back(self, job):
        """Return a job to its place in the queue."""
        write(self._path("processing", job["id"]), job)
        return self._move(job["id"], "queued")

    def fail(self, job, kind, message, *, retry):
        """Record an error. Return the new state, which is queued before another attempt."""
        job["errors"].append(dict(attempt=job["attempts"], kind=kind, message=message, at=now()))
        if retry and job["attempts"] < ATTEMPTS:
            return self.give_back(job)
        return self.finish(job, "failed")

    def recover(self, kind="crashed", message="The worker stopped in the middle of this job"):
        """Settle jobs of a worker that is gone, as the owner of the queue. Return their states.

        Without a kind the stop was intended, and the attempt does not count.
        """
        states = []
        for path in sorted((self.folder / "processing").glob("*.json")):
            job = read(path)
            if "outcome" in job:
                states.append(self._move(job["id"], job["outcome"]))
            elif kind is None or not job["attempts"]:
                job["attempts"] = max(0, job["attempts"] - 1)
                states.append(self.give_back(job))
            else:
                states.append(self.fail(job, kind, message, retry=True))
        return states

    def cancel(self, key):
        """Cancel a waiting job, or ask the worker to stop a running one."""
        waiting, running, target = (
            self._path(state, key) for state in ("queued", "processing", "cancelled")
        )
        with self._lock(".submit.lock", wait=True):
            while True:
                with suppress(FileNotFoundError):
                    os.rename(waiting, target)
                    write(target, dict(read(target), finished_at=now()))
                    return "cancelled"
                if not running.is_file():
                    raise ValueError("Only a waiting or running job can be cancelled")
                self._flag(key).touch(mode=0o600)
                if running.is_file():
                    return "requested"
                # The worker let go of the job in this moment. Look where it is now.

    def cancel_requested(self, key):
        return self._flag(key).exists()
