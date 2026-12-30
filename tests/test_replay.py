"""A replay reports the findings of its own stages, not those of an earlier run."""

import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

import parrotletx as px
from parrotletx.schema import RATE, Span, Timeline, Turn, Word
from parrotletx.session import carried_flags


class Stages:
    def __init__(self, cfg):
        pass

    def align(self, clip, chunk):
        low = chunk.span.start
        return [
            Word(
                chunk.id,
                w,
                None if "<is>" in w else Span(low + i * 900, low + i * 900 + 800),
                "marker" if "<is>" in w else "aligned",
            )
            for i, w in enumerate(chunk.text.split())
        ]

    def diarize(self, audio):
        return Timeline([Turn(Span(0, len(audio)), "A")])


class ReplayFlagTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        with wave.open(str(self.root / "a.wav"), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", ""))
            stream.writeframes(np.full(RATE, 300, "<i2").tobytes())

    def replay(self, name, source, stages):
        kind = "custom_x" if stages else "none"
        cfg = px.Settings(device="cpu", alignment=kind, diarization=kind)
        registry = dict(registry={"custom_x": Stages}, registry_revision="1") if stages else {}
        return px.run_pipeline(
            self.root / "a.wav", self.root / name, cfg, chunks_path=source, **registry
        )

    def issues(self, session):
        return sorted(f["issue"] for f in session["review_flags"])

    def test_later_stages_replace_earlier_findings(self):
        source = self.root / "c.json"
        source.write_text(json.dumps([dict(chunk_start=0, chunk_end=1, text="one <is> two")]))
        first = self.replay("first", source, stages=False)
        self.assertEqual(self.issues(first).count("disabled"), 2)
        full = self.replay("full", self.root / "first/session.json", stages=True)
        self.assertEqual(full["summary"]["assigned"], 2)
        self.assertEqual(
            self.issues(full),
            ["marker", "possible ASR marker", "replay_audio_identity_unverified"],
        )
        self.assertEqual(
            full["provenance"]["replaced_review_flags"],
            {
                "alignment_disabled": 1,
                "diarization_disabled": 1,
                "disabled": 2,
                "marker": 1,
                "possible ASR marker": 1,
            },
        )
        # The other direction. Times and speakers are gone, so their absence is reported again.
        back = self.replay("back", self.root / "full/session.json", stages=False)
        self.assertEqual(self.issues(back), self.issues(first))
        self.assertEqual(px.read_verified_run(self.root / "back"), back)

    def test_findings_about_the_text_stay(self):
        keep = [
            {"issue": "forced_cut", "sample": 100},
            {"issue": "script_limited", "chunk_id": "c001"},
            dict(issue="quiet_speech", chunk_id="c001", start_sample=0, end_sample=900),
            dict(issue="asr_window_failed", chunk_id="c002", reason="token_limit"),
            # A remark by a person has more fields than an automatic finding.
            dict(issue="wrong dose", word_id="c001-w001", chunk_id="c001", by="reviewer"),
        ]
        drop = [
            dict(word_id="c001-w001", chunk_id="c001", issue="weak_timing"),
            dict(word_id="c001-w002", chunk_id="c001", issue="overlap"),
            {"issue": "alignment_disabled"},
        ]
        kept, replaced = carried_flags([*drop, *keep])
        self.assertEqual(kept, keep)
        self.assertEqual(replaced, {"weak_timing": 1, "overlap": 1, "alignment_disabled": 1})
        for damaged in ("x", [1], {"issue": "x"}):
            with self.subTest(damaged=damaged), self.assertRaisesRegex(ValueError, "review flags"):
                carried_flags(damaged)


if __name__ == "__main__":
    unittest.main()
