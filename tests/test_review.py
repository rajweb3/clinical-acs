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
(typeof print==="function"?print:console.log)(JSON.stringify(sections));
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
        return json.loads(done.stdout)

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
