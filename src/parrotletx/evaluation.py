"""Paired evaluation. Return only numerical summaries, never reference text."""

import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import numpy as np

from .schema import is_marker, spoken


def _normalized(text):
    """Words to compare. Punctuation separates them, and invisible characters do not count.

    Indian scripts have joiners that change nothing or little on the page. Writers and
    recognizers use them differently.
    """
    normalized = unicodedata.normalize("NFC", text.casefold())
    kinds = ((c, unicodedata.category(c)) for c in normalized)
    return "".join(" " if k.startswith("P") else c for c, k in kinds if k != "Cf").split()


def _rate(ref, hyp):
    if not ref:
        return None
    # Levenshtein with linear auxiliary memory.
    if ref == hyp:
        return 0.0
    row = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        old, row = row, [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(old[j] + 1, row[j - 1] + 1, old[j - 1] + (a != b)))
    return row[-1] / len(ref)


def _der(reference, hypothesis, duration):
    from scipy.optimize import linear_sum_assignment

    events = defaultdict(list)
    for which, turns in enumerate((reference, hypothesis)):
        for t in turns:
            start, end, label = t["start_seconds"], t["end_seconds"], t["speaker_id"]
            if not label or not 0 <= start < end <= duration + 1e-6:
                raise ValueError("Invalid interval in speaker timeline")
            events[start].append((which, label, 1))
            events[end].append((which, label, -1))
    labels = [sorted({t["speaker_id"] for t in turns}) for turns in (reference, hypothesis)]
    intersections = np.zeros(tuple(map(len, labels)))
    active = [Counter(), Counter()]
    ref_total = miss = false_alarm = shared = last = 0.0
    for now in sorted(events):
        elapsed = now - last
        r, h = active
        ref_total += len(r) * elapsed
        miss += max(len(r) - len(h), 0) * elapsed
        false_alarm += max(len(h) - len(r), 0) * elapsed
        shared += min(len(r), len(h)) * elapsed
        for i in r:
            for j in h:
                intersections[labels[0].index(i), labels[1].index(j)] += elapsed
        for side, label, step in events[now]:
            active[side][label] += step
            if active[side][label] == 0:
                del active[side][label]
        last = now
    rows, cols = linear_sum_assignment(intersections, maximize=True)
    mapping = {labels[1][j]: labels[0][i] for i, j in zip(rows, cols) if intersections[i, j] > 0}
    confusion = max(0.0, shared - float(intersections[rows, cols].sum()))
    return dict(
        der=(miss + false_alarm + confusion) / ref_total if ref_total else None,
        miss_seconds=miss,
        false_alarm_seconds=false_alarm,
        confusion_seconds=confusion,
        reference_speaker_seconds=ref_total,
        collar_seconds=0,
        includes_overlap=True,
    ), mapping


def evaluate(session, reference):
    if reference.get("audio_sha256") and reference["audio_sha256"] != session["audio"]["sha256"]:
        raise ValueError("Reference audio mismatch")
    # A language tag of the recognizer is neither a word nor an error.
    a, b = reference["transcript"], spoken(session["transcript"])
    ref, hyp = _normalized(a), _normalized(b)
    words = [w for w in session["words"] if not is_marker(w["text"])]
    result = {
        "failed_windows": len(session.get("failed_intervals") or []),
        "strict_wer": _rate(a.split(), b.split()),
        "normalized_wer": _rate(ref, hyp),
        "normalized_cer": _rate("".join(ref), "".join(hyp)),
        "reference_words": len(a.split()),
        "hypothesis_words": len(b.split()),
        "normalized_silence_insertions": len(hyp) if not ref else None,
        "timed_fraction": sum(w["start_sample"] is not None for w in words) / len(words)
        if words
        else None,
        # Coverage says nothing about accuracy, so report how much of it rests on weak evidence.
        "weak_timing_fraction": sum(bool(w.get("weak_timing")) for w in words)
        / max(1, sum(w["start_sample"] is not None for w in words))
        if words
        else None,
        "unknown_fraction": sum(w["speaker_id"] is None for w in words) / len(words)
        if words
        else None,
    }
    if "critical_phrases" in reference:

        def count(text, phrase):
            parts = text.split()
            seq = phrase.split()
            return sum(parts[i : i + len(seq)] == seq for i in range(len(parts))) if seq else 0

        result["critical_phrase_count_mismatches"] = sum(
            count(a, p) != count(b, p) for p in reference["critical_phrases"]
        )
    mapping = None
    if "speaker_turns" in reference:
        result["speaker"], mapping = _der(
            reference["speaker_turns"], session["speaker_turns"], session["duration_seconds"]
        )
    if "words" in reference:
        gold = reference["words"]
        if [w["text"] for w in gold] != a.split():
            raise ValueError("Provide a full ordered reference word list")
        # Validate every label even if its word is missing from the prediction.
        for item in gold:
            lo, hi = item.get("start_seconds"), item.get("end_seconds")
            if lo is None and hi is None:
                continue
            if (
                type(lo) not in (float, int)
                or type(hi) not in (float, int)
                or not 0 <= lo < hi <= session["duration_seconds"] + 1e-6
            ):
                raise ValueError("Invalid reference word time")
        matcher = SequenceMatcher(
            None, [w["text"] for w in gold], [w["text"] for w in words], autojunk=False
        )
        starts, ends, correct = [], [], []
        for i, j, n in matcher.get_matching_blocks():
            for r, h in zip(gold[i : i + n], words[j : j + n]):
                if r.get("speaker_id") and mapping is not None:
                    correct.append(mapping.get(h["speaker_id"]) == r["speaker_id"])
                if r.get("start_seconds") is not None and h["start_seconds"] is not None:
                    starts.append(abs(h["start_seconds"] - r["start_seconds"]))
                    ends.append(abs(h["end_seconds"] - r["end_seconds"]))
        result.update(
            timed_matches=len(starts),
            speaker_matches=len(correct),
            matched_speaker_accuracy=sum(correct) / len(correct) if correct else None,
        )
        for tag, values in (("start", starts), ("end", ends)):
            result[tag + "_absolute_ms_p50_p95"] = (
                np.percentile(np.array(values) * 1000, [50, 95]).tolist() if values else None
            )
    return result


def compare(a, b):
    """Compare paired runs without logging text. This is not a reference WER."""
    if a["audio"]["sha256"] != b["audio"]["sha256"]:
        raise ValueError("Comparison requires the same recording")

    def segments(s):
        return [(c["start_sample"], c["end_sample"]) for c in s["chunks"]]

    same = segments(a) == segments(b)

    def critical(s):
        return [t for t in s["transcript"].split() if any(c.isnumeric() for c in t)]

    return {
        # Text inside a failed window is missing, so these runs cannot be benchmarked.
        "failed_windows": [len(s.get("failed_intervals") or []) for s in (a, b)],
        "same_windows": same,
        "identical_text": a["transcript"] == b["transcript"],
        "changed_chunks": sum(
            first["text"] != second["text"] for first, second in zip(a["chunks"], b["chunks"])
        )
        if same
        else None,
        "numeric_tokens_changed": critical(a) != critical(b),
        "word_edit_fraction_vs_first": _rate(a["transcript"].split(), b["transcript"].split()),
        "timed_delta": b["summary"]["timed"] - a["summary"]["timed"],
        "assigned_delta": b["summary"]["assigned"] - a["summary"]["assigned"],
    }
