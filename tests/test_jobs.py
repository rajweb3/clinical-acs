"""The queue never loses a job, never runs one twice at once and never accepts a duplicate."""

import json
import multiprocessing as mp
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from parrotletx import jobs
from parrotletx.jobs import ATTEMPTS, STATES, JobQueue


def submit_many(folder, audio, start, results):
    def slowly(path, data):
        # Leave enough time for another process to check for duplicates before this job exists.
        time.sleep(0.2)
        save(path, data)

    save, jobs.write = jobs.write, slowly
    queue = JobQueue(folder)
    start.wait()
    try:
        results.put(queue.submit(audio)["id"])
    except ValueError:
        results.put(None)


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.queue = JobQueue(self.root / "queue")

    def audio(self, name, content=None):
        path = self.root / name
        path.write_bytes((content or name).encode())
        return path

    def states(self):
        return {job["id"]: job["state"] for job in self.queue.jobs()}

    def test_normal_way_through_the_queue(self):
        first = self.queue.submit(self.audio("visit 1.wav"), ["hi", "en"])
        second = self.queue.submit(self.audio("visit2.wav"))
        self.assertRegex(first["id"], "^visit-1-[0-9a-f]{16}$")
        self.assertEqual((first["languages"], second["languages"]), (["hi", "en"], None))
        job = self.queue.claim()
        self.assertEqual((job["id"], job["attempts"]), (first["id"], 1))
        self.assertEqual(self.states(), {first["id"]: "processing", second["id"]: "queued"})
        self.queue.finish(job, "review_required", metrics={"x": 1})
        saved = self.queue.jobs()[0]
        self.assertEqual((saved["state"], saved["metrics"]), ("review_required", {"x": 1}))
        self.assertGreaterEqual(saved["finished_at"], saved["started_at"])
        self.assertEqual(self.queue.claim()["id"], second["id"])
        self.assertIsNone(self.queue.claim())
        for path in self.queue.folder.rglob("*"):
            self.assertFalse(path.stat().st_mode & 0o077, path)

    def test_duplicates(self):
        audio = self.audio("a.wav")
        key = self.queue.submit(audio, ["hi", "en"])["id"]
        copy = self.audio("copy.wav", "a.wav")
        for again in (audio, copy):
            for languages in (["hi", "en"], ["en", "hi"]):
                with self.assertRaisesRegex(ValueError, "already in the queue with state queued"):
                    self.queue.submit(again, languages)
        # Another language is other work, and --again asks for a separate run.
        other = self.queue.submit(audio, ["en"])["id"]
        self.queue.finish(self.queue.claim(), "review_required")
        with self.assertRaisesRegex(ValueError, "review_required"):
            self.queue.submit(audio, ["hi", "en"])
        self.assertEqual(self.queue.submit(copy, ["hi", "en"], again=True)["id"], f"{key}-2")
        self.assertEqual(self.queue.submit(audio, ["hi", "en"], again=True)["id"], f"{key}-3")
        self.assertEqual(len({key, other, *self.states()}), 4)
        with self.assertRaises(ValueError):
            self.queue.submit(audio, ["xx"])
        with self.assertRaises(FileNotFoundError):
            self.queue.submit(self.root / "none.wav")

    def test_unsuccessful_jobs_can_be_submitted_again(self):
        audio = self.audio("a.wav")
        key = self.queue.submit(audio)["id"]
        for state in ("failed", "incomplete", "cancelled"):
            job = self.queue.claim()
            if state == "failed":
                self.assertEqual(self.queue.fail(job, "no_text", "text", retry=False), "failed")
            else:
                self.assertEqual(self.queue.finish(job, state), state)
            self.assertEqual(self.states(), {key: state})
            job = self.queue.submit(audio)
            self.assertEqual((job["id"], job["attempts"]), (key, 0))
            self.assertEqual(self.states(), {key: "queued"})
            # The history stays, the old result does not.
            self.assertEqual([e["kind"] for e in job["errors"]], ["no_text"])
            self.assertNotIn("outcome", self.queue.jobs()[0])

    def test_simultaneous_submissions_and_claims(self):
        context = mp.get_context("spawn")
        start, results = context.Event(), context.Queue()
        arguments = (self.queue.folder, self.audio("a.wav"), start, results)
        crowd = [context.Process(target=submit_many, args=arguments) for _ in range(6)]
        for process in crowd:
            process.start()
        start.set()
        accepted = [results.get(timeout=30) for _ in crowd]
        for process in crowd:
            process.join()
        self.assertEqual(sum(x is not None for x in accepted), 1)
        self.assertEqual(len(self.queue.jobs()), 1)
        for i in range(30):
            self.queue.submit(self.audio(f"b{i}.wav"))
        with ThreadPoolExecutor(8) as pool:
            claimed = [j["id"] for j in pool.map(lambda _: self.queue.claim(), range(40)) if j]
        self.assertEqual((len(claimed), len(set(claimed))), (31, 31))

    def test_recovery(self):
        keys = [self.queue.submit(self.audio(f"{i}.wav"))["id"] for i in range(4)]
        done, crashed, stopped, claimed = (self.queue.claim() for _ in range(4))
        # The result was saved, but the machine stopped before the job was moved.
        path = self.queue.folder / f"processing/{done['id']}.json"
        path.write_text(json.dumps(dict(done, outcome="review_required", finished_at="x")))
        crashed["attempts"] = ATTEMPTS - 1
        path = self.queue.folder / f"processing/{claimed['id']}.json"
        path.write_text(json.dumps(dict(claimed, attempts=0)))
        states = self.queue.recover("crashed")
        self.assertEqual(sorted(states), ["queued", "queued", "queued", "review_required"])
        self.assertEqual(self.states(), dict(zip(keys, ["review_required"] + ["queued"] * 3)))
        rows = {job["id"]: job for job in self.queue.jobs()}
        self.assertEqual(rows[crashed["id"]]["errors"][0]["kind"], "crashed")
        self.assertEqual((rows[claimed["id"]]["attempts"], rows[claimed["id"]]["errors"]), (0, []))
        # The jobs keep their place. The second crash of the same job is final.
        self.assertEqual(self.queue.claim()["attempts"], ATTEMPTS)
        self.assertEqual(self.queue.recover("crashed"), ["failed"])
        self.assertEqual(self.states()[crashed["id"]], "failed")
        # An intended stop does not count as an attempt.
        self.assertEqual(self.queue.claim()["id"], stopped["id"])
        before = self.queue.jobs(["processing"])[0]["attempts"]
        self.assertEqual(self.queue.recover(None), ["queued"])
        self.assertEqual(self.queue.jobs(["queued"])[0]["attempts"], before - 1)

    def test_cancel(self):
        keys = [self.queue.submit(self.audio(f"{i}.wav"))["id"] for i in range(2)]
        running = self.queue.claim()
        self.assertEqual(self.queue.cancel(keys[1]), "cancelled")
        self.assertFalse(self.queue.cancel_requested(keys[0]))
        self.assertEqual(self.queue.cancel(keys[0]), "requested")
        self.assertTrue(self.queue.cancel_requested(keys[0]))
        self.queue.finish(running, "cancelled")
        self.assertFalse(self.queue.cancel_requested(keys[0]))
        self.assertEqual(set(self.states().values()), {"cancelled"})
        self.assertIsNone(self.queue.claim())
        with self.assertRaisesRegex(ValueError, "waiting or running"):
            self.queue.cancel(keys[0])
        for bad in ("../outside", "a/b", "", "x" * 200):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Invalid job ID"):
                self.queue.cancel(bad)

    def test_cancel_request_survives_every_other_end(self):
        """The operator asked for it, so the job must not start again after a crash or a stop."""
        ends = {
            "crash": lambda job: self.queue.recover("crashed")[0],
            "stop": lambda job: self.queue.recover(None)[0],
            "error": lambda job: self.queue.fail(job, "gpu_error", "text", retry=True),
        }
        for name, end in ends.items():
            with self.subTest(name):
                key = self.queue.submit(self.audio(f"{name}.wav"))["id"]
                job = self.queue.claim()
                self.assertEqual(self.queue.cancel(key), "requested")
                self.assertEqual(end(job), "cancelled")
                self.assertEqual(self.states()[key], "cancelled")
                self.assertIsNone(self.queue.claim())
                self.assertEqual(list((self.queue.folder / "processing").iterdir()), [])

    def test_cancel_at_the_moment_of_a_change(self):
        audio = self.audio("a.wav")
        key = self.queue.submit(audio)["id"]
        job, flag = self.queue.claim(), self.queue._flag

        def late(name):
            # The worker returns the job after the check and before the request is written.
            self.queue._flag = flag
            JobQueue(self.queue.folder).give_back(job)
            return flag(name)

        self.queue._flag = late
        self.assertEqual(self.queue.cancel(key), "cancelled")
        self.assertEqual(self.states(), {key: "cancelled"})
        # What is left of that request does not concern the next run.
        self.assertTrue(self.queue.cancel_requested(key))
        self.queue.submit(audio)
        self.assertEqual(self.queue.claim()["id"], key)
        self.assertFalse(self.queue.cancel_requested(key))

    def test_one_worker_and_a_private_directory(self):
        self.assertFalse(self.queue.has_worker())
        with self.queue.worker():
            self.assertTrue(self.queue.has_worker())
            with self.assertRaisesRegex(RuntimeError, "Another worker"):
                with JobQueue(self.queue.folder).worker():
                    pass
        self.assertFalse(self.queue.has_worker())
        public = self.root / "public"
        public.mkdir()
        os.chmod(public, 0o755)
        with self.assertRaises(PermissionError):
            JobQueue(public)
        self.assertEqual({p.name for p in self.queue.folder.iterdir() if p.is_dir()}, set(STATES))


if __name__ == "__main__":
    unittest.main()
