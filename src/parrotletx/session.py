"""Lossless transcript, source linkage and explicit uncertainty for review."""

import re
from collections import Counter
from itertools import groupby

from .schema import MARKER, RATE, Span, is_marker, spoken
from .transcribe import group_turns


def bounds(span):
    return dict(
        start_sample=span.start if span else None,
        end_sample=span.end if span else None,
        start_seconds=span.start / RATE if span else None,
        end_seconds=span.end / RATE if span else None,
    )


# Findings that every run works out again from its own settings, words and speakers.
RUN_ISSUES = {"alignment_disabled", "diarization_disabled", "possible ASR marker"}


def carried_flags(flags):
    """Split the flags of a replayed source into those that still apply and a count of the rest.

    The text is the same, so findings about speech and recognition stay. Findings about word
    times and speakers describe the earlier run and are replaced by those of this one.
    """
    if not isinstance(flags, list) or any(not isinstance(flag, dict) for flag in flags):
        raise ValueError("Expected a list of review flags")
    kept, replaced = [], Counter()
    for flag in flags:
        if set(flag) == {"word_id", "chunk_id", "issue"} or flag.get("issue") in RUN_ISSUES:
            replaced[flag["issue"]] += 1
        else:
            kept.append(flag)
    return kept, dict(replaced)


# After a longer silence the same speaker starts a new line.
LINE_GAP = 5 * RATE


def conversation_lines(assigned, chunks, turns=(), failed=()):
    """Group words into lines of (speaker, words, uncertain words). Never choose a speaker.

    A word without a speaker stays inside a line only if the same speaker is known shortly
    before and after it and no other voice has more of it. A short reply such as "no" must
    not disappear in the other person's line. Everywhere else it gets a line of its own.

    Inside a line it is uncertain, unless that person spoke without a break around it and
    nobody else did. This keeps untimed numbers in a dose free of a misleading mark.
    A lone punctuation mark has no speaker to find and stays with the words before it.
    A language tag of the recognizer is in no line, because nobody said it.
    """
    part = {c.id: sum(f.span.start < c.span.start for f in failed) for c in chunks}
    lines = []
    waiting = []
    current = None

    def close():
        if waiting:
            lines.append((None, list(waiting), list(waiting)))
            waiting.clear()

    def alone(speaker, start, end):
        near = [t for t in turns if t.span.start <= end and t.span.end >= start]
        return all(t.speaker == speaker for t in near) and any(
            t.span.start <= start and t.span.end >= end for t in near
        )

    for item in assigned:
        if is_marker(item.word.text):
            continue
        if part[item.word.chunk_id] != current:
            # Never join words across an interval that has no text.
            close()
            current, last = part[item.word.chunk_id], None
        if item.speaker_id is None:
            silent = item.word.status == "punctuation" and last is not None and not waiting
            (lines[-1][1] if silent else waiting).append(item)
            continue
        same = last is not None and last.speaker_id == item.speaker_id
        same = same and item.word.span.start - last.word.span.end <= LINE_GAP
        if same and all(w.leading in (None, item.speaker_id) for w in waiting):
            if not alone(item.speaker_id, last.word.span.end, item.word.span.start):
                lines[-1][2].extend(waiting)
            lines[-1][1].extend([*waiting, item])
            waiting.clear()
        else:
            close()
            lines.append((item.speaker_id, [item], []))
        last = item
    close()
    return lines


def _stamp(seconds):
    return "--:--" if seconds is None else f"{int(seconds) // 60:02}:{int(seconds) % 60:02}"


def conversation_text(session):
    """Readable export. [? ...] marks words inside a line that another voice may have said."""
    words = {w["word_id"]: w for w in session["words"]}
    starts = {c["chunk_id"]: c["start_sample"] for c in session["chunks"]}
    failed = session["failed_intervals"]
    rows = [
        (row["start_sample"], f"[NOT TRANSCRIBED {_stamp(row['start_seconds'])}, {row['reason']}]")
        for row in failed
    ]
    for line in session["conversation"]:
        uncertain = set(line["uncertain_word_ids"]) if line["speaker_id"] else set()
        parts = []
        for key, run in groupby(line["word_ids"], uncertain.__contains__):
            text = " ".join(spoken(words[i]["text"]) for i in run)
            parts.append(f"[? {text}]" if key else text)
        name = line["speaker_id"] or "UNKNOWN"
        if line.get("quiet_voice"):
            name += " (quiet voice)"
        text = f"[{_stamp(line['start_seconds'])}] {name}: {' '.join(parts)}"
        rows.append((starts[words[line["word_ids"][0]]["chunk_id"]], text))
    title = "Speaker labels are automatic. In [? ...] the speaker is not certain."
    if failed:
        title = f"INCOMPLETE. Untranscribed intervals: {len(failed)}. Do not finalize. {title}"
    return "\n".join([title, *(text for _, text in sorted(rows, key=lambda row: row[0]))])


def exports(session):
    """Text files of a run. None means that the file must not exist.

    A partial text never uses the name that consumers read as a full transcript.
    """
    failed = session.get("failed_intervals")
    talk = conversation_text(session) if session.get("conversation") else None
    return {
        "transcript.txt": None if failed else session["transcript"],
        "transcript.partial.txt": partial_text(session) if failed else None,
        "conversation.txt": None if failed else talk,
        "conversation.partial.txt": talk if failed else None,
    }


def partial_text(session):
    """Text export for an incomplete session. Every gap is written where it occurred."""
    failed = session["failed_intervals"]
    lines = [f"INCOMPLETE TRANSCRIPT. Untranscribed intervals: {len(failed)}. Do not finalize."]
    for row in sorted([*session["chunks"], *failed], key=lambda x: x["start_sample"]):
        if "reason" in row:
            start, end = row["start_seconds"], row["end_seconds"]
            lines.append(f"[NOT TRANSCRIBED {start:.3f}-{end:.3f} s, {row['reason']}]")
        else:
            lines.append(row["text"])
    return "\n".join(lines)


def make_session(
    *,
    session_id,
    source,
    length,
    fingerprint,
    chunks,
    regions,
    timeline,
    assigned,
    flags,
    provenance,
    gap,
    failed=(),
):
    duration = length / RATE
    rows = []
    chunks_out = []
    word_ids = {}
    review = list(flags)
    languages = provenance.get("settings", {}).get("languages", [])
    for chunk in chunks:
        chunks_out.append(
            dict(chunk_id=chunk.id, text=chunk.text, status="complete", **bounds(chunk.span))
        )
        last = chunk.span.start
        # A window often starts with the tag of its language. Any other tag needs a look.
        tag = MARKER.match(chunk.text) if spoken(chunk.text).strip() else None
        usual = tag is not None and tag.group(1).lower() in languages
        for index, match in enumerate(re.finditer(r"\S+", chunk.text), 1):
            item = assigned[len(rows)]
            w = item.word
            if w.text != match.group() or w.chunk_id != chunk.id:
                raise ValueError("Source word identity mismatch")
            if w.span:
                if w.span.start < last or w.span.end > chunk.span.end:
                    raise ValueError("Nonmonotonic word times")
                last = w.span.end
            word_id = f"{chunk.id}-w{index:03}"
            word_ids[id(item)] = word_id
            rows.append(
                dict(
                    word_id=word_id,
                    chunk_id=w.chunk_id,
                    text=w.text,
                    char_range=list(match.span()),
                    alignment_status=w.status,
                    alignment_score=w.score,
                    alignment_model=w.model,
                    score_type="min_token_mean_probability" if w.score is not None else None,
                    weak_timing=w.weak,
                    speaker_id=item.speaker_id,
                    speaker_reason=item.reason,
                    role="unknown",
                    overlap=item.overlap,
                    coverage=item.coverage,
                    margin=item.margin,
                    **bounds(w.span),
                )
            )
            if w.span is None:
                # A lone comma or full stop has no sound, so there is nothing to check.
                silent = w.status == "punctuation" or index == 1 and usual and is_marker(w.text)
                issues = [] if silent else [w.status]
            else:
                issues = ["weak_timing"] * w.weak + [item.reason] * (item.speaker_id is None)
            review.extend(dict(word_id=word_id, chunk_id=w.chunk_id, issue=x) for x in issues)
        for m in MARKER.finditer(chunk.text, tag.end() if usual else 0):
            review.append(
                dict(
                    chunk_id=chunk.id,
                    issue="possible ASR marker",
                    marker=m.group(),
                    char_range=list(m.span()),
                )
            )
    if len(rows) != len(assigned):
        raise ValueError("Unexpected alignment length")
    turns = []
    for group in group_turns(assigned, gap=gap, breaks=[f.span for f in failed]):
        first, last = group[0], group[-1]
        span = None
        if first.word.span and last.word.span:
            span = Span(first.word.span.start, last.word.span.end)
        turns.append(
            dict(
                speaker_id=first.speaker_id,
                role="unknown",
                word_ids=[word_ids[id(item)] for item in group],
                text=" ".join(item.word.text for item in group),
                **bounds(span),
            )
        )

    # Flags survive a replay, so a quiet voice stays visible in every later session.
    quiet = [
        f
        for f in flags
        if f.get("issue") in ("quiet_speech", "quiet_sound_without_text")
        and all(type(f.get(k)) is int for k in ("start_sample", "end_sample"))
    ]

    def is_quiet(span):
        return any(q["start_sample"] < span.end and q["end_sample"] > span.start for q in quiet)

    talk = []
    for speaker, group, unsure in conversation_lines(assigned, chunks, timeline.regular, failed):
        timed = [item.word.span for item in group if item.word.span]
        talk.append(
            dict(
                speaker_id=speaker,
                role="unknown",
                word_ids=[word_ids[id(item)] for item in group],
                uncertain_word_ids=[
                    word_ids[id(item)] for item in unsure if item.word.status != "punctuation"
                ],
                text=" ".join(spoken(item.word.text) for item in group),
                # Without word times, the window tells whether the voice was quiet.
                quiet_voice=any(map(is_quiet, timed))
                or not timed
                and group[0].word.chunk_id in {q.get("chunk_id") for q in quiet},
                **bounds(Span(timed[0].start, timed[-1].end) if timed else None),
            )
        )

    def serialize(items):
        if items is None:
            return None
        if any(t.span.end > length for t in items):
            raise ValueError("Diarization outside original recording")
        return [dict(speaker_id=t.speaker, **bounds(t.span)) for t in items]

    counts = Counter(w["alignment_status"] for w in rows)
    timed = counts["aligned"]
    timing = "word" if timed and timed == len(rows) else "partial" if timed else "chunk"
    return dict(
        schema="conversation-harness/0.2",
        session_id=session_id,
        status="incomplete" if failed else "review_required" if chunks else "no_speech",
        source=source,
        duration_seconds=duration,
        timing=timing,
        clinician_review_required=True,
        # False is not an approval. It only means that no interval failed recognition.
        finalization_blocked=bool(failed),
        audio=dict(sha256=fingerprint, sample_rate=RATE, samples=length, channels=1),
        provenance=provenance,
        speech_regions=[dict(recovered=is_quiet(s), **bounds(s)) for s in regions]
        if regions is not None
        else None,
        chunks=chunks_out,
        failed_intervals=[dict(chunk_id=f.id, reason=f.reason, **bounds(f.span)) for f in failed],
        transcript=" ".join(c.text for c in chunks),
        words=rows,
        speaker_turns=serialize(timeline.regular),
        exclusive_turns=serialize(timeline.exclusive),
        utterances=turns,
        # Without any known speaker there is no conversation to show.
        conversation=talk if any(item.speaker_id for item in assigned) else [],
        review_flags=review,
        documents=[],
        summary=dict(
            words=len(rows),
            timed=timed,
            weak_timing=sum(w["weak_timing"] for w in rows),
            assigned=sum(w["speaker_id"] is not None for w in rows),
            alignment_counts=dict(counts),
            speakers=len({s.speaker for s in timeline.regular}),
            quiet_voice_seconds=sum(
                q["end_sample"] - q["start_sample"] for q in quiet if q["issue"] == "quiet_speech"
            )
            / RATE,
            failed_windows=len(failed),
            failed_seconds=sum(f.span.end - f.span.start for f in failed) / RATE,
        ),
    )
