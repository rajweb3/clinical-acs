"""Run the review page's own script against a small document stub. No browser needed."""

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
ENGINE = shutil.which("node") or shutil.which(JSC)
ROOT = Path(__file__).resolve().parents[1]
STUB = """
class Node{constructor(t){this.tag=t;this.kids=[];this.textContent="";this.className="";this.attrs={};
  this.classList={add(){},remove(){}}}
  append(...x){this.kids.push(...x)} replaceChildren(){this.kids=[]} setAttribute(k,v){this.attrs[k]=v}
  text(){return this.textContent+this.kids.map(k=>typeof k==="string"?k:k.text()).join("")}}
const nodes={};
globalThis.document={createElement:t=>new Node(t),getElementById:id=>nodes[id]||(nodes[id]=new Node(id))};
"""
REPORT = """
render(SESSION);
const sections=nodes.content.kids.map(k=>({cls:k.className,role:k.attrs.role||null,text:k.text()}));
const classes=[],walk=n=>{if(typeof n==="string")return;if(n.className)classes.push(n.className);n.kids.forEach(walk)};
walk(nodes.content);
(typeof print==="function"?print:console.log)(JSON.stringify([sections,classes]));
"""


@unittest.skipUnless(ENGINE, "a JavaScript engine")
class ReviewPageTests(unittest.TestCase):
    def render(self, session):
        page = (ROOT / "review/index.html").read_text(encoding="utf-8")
        script = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "page.js")
            report = REPORT.replace("SESSION", json.dumps(session))
            path.write_text(STUB + script + report, encoding="utf-8")
            done = subprocess.run([ENGINE, str(path)], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr or done.stdout)
        sections, self.classes = json.loads(done.stdout)
        return sections

    def test_gap_is_shown_in_place(self):
        session = json.loads((ROOT / "tests/fixtures/release-0.3.0/run/session.json").read_text())
        plain = self.render(session)
        self.assertEqual([s["cls"] for s in plain], ["", "", ""])
        gap = dict(chunk_id="c009", reason="token_limit", start_sample=5000, end_sample=9000)
        gap.update(start_seconds=0.3125, end_seconds=0.5625)
        shown = self.render({**session, "status": "incomplete", "failed_intervals": [gap]})
        # The warning comes first, then the flags, then chunks and gaps in time order.
        self.assertEqual([s["cls"] for s in shown], ["gap", "", "", "gap", ""])
        self.assertEqual(shown[0]["role"], "alert")
        self.assertIn("Do not finalize", shown[0]["text"])
        self.assertIn("c001", shown[2]["text"])
        self.assertIn("Not transcribed · c009 · token_limit", shown[3]["text"])
        self.assertIn("c002", shown[4]["text"])

    def test_conversation(self):
        session = json.loads((ROOT / "tests/fixtures/release-0.3.0/run/session.json").read_text())
        first, second = (c["chunk_id"] for c in session["chunks"][:2])
        words = [
            {**session["words"][0], "word_id": f"w{i}", "chunk_id": chunk, "text": text}
            for i, (chunk, text) in enumerate(
                [(first, "pain"), (first, "650"), (first, "since"), (first, "no"), (second, "yes")]
            )
        ]
        words[0].update(weak_timing=True, start_seconds=0.1, end_seconds=0.3)
        timed, untimed = dict(start_seconds=0.1), dict(start_seconds=None)
        lines = [
            dict(speaker_id="A", word_ids=["w0", "w1", "w2"], uncertain_word_ids=["w1"], **timed),
            dict(speaker_id=None, word_ids=["w3"], uncertain_word_ids=["w3"], **untimed),
            dict(speaker_id="B", word_ids=["w4"], uncertain_word_ids=[], start_seconds=61),
        ]
        middle = session["chunks"][1]["start_sample"] - 1
        gap = dict(chunk_id="c009", reason="token_limit", start_sample=middle)
        gap.update(start_seconds=0.5, end_seconds=0.6)
        flags = [dict(issue="weak_timing"), dict(issue="weak_timing"), dict(issue="overlap")]
        data = {**session, "words": words, "conversation": lines, "review_flags": flags}
        shown = self.render({**data, "failed_intervals": [gap]})
        self.assertIn("weak_timing × 2  ·  overlap × 1", shown[1]["text"])
        talk = shown[2]
        self.assertEqual(talk["cls"], "talk")
        parts = ["▶  0:00Apain 650 since", "▶  --:--Unknown speakerno", "Not transcribed · c009"]
        places = [talk["text"].find(x) for x in [*parts, "▶  1:01Byes"]]
        self.assertNotIn(-1, places, talk["text"])
        self.assertEqual(places, sorted(places))
        self.assertEqual(shown[3]["cls"], "")
        self.assertEqual(self.classes.count("unsure"), 2)
        # The word view marks the less certain time.
        self.assertIn("word timed weak", json.dumps(self.classes))
