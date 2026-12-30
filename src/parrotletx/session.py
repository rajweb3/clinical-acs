"""Lossless transcript, source linkage and explicit uncertainty for review."""

import re
from collections import Counter

from .schema import RATE
from .transcribe import group_turns


def bounds(span):
    return dict(
        start_sample=span.start if span else None,
        end_sample=span.end if span else None,
        start_seconds=span.start / RATE if span else None,
        end_seconds=span.end / RATE if span else None,
    )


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
    for chunk in chunks:
        chunks_out.append(
            dict(chunk_id=chunk.id, text=chunk.text, status="complete", **bounds(chunk.span))
        )
        last = chunk.span.start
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
                review.append(dict(word_id=word_id, chunk_id=w.chunk_id, issue=w.status))
            elif item.speaker_id is None:
                review.append(dict(word_id=word_id, chunk_id=w.chunk_id, issue=item.reason))
        for m in re.finditer("<is>", chunk.text):
            review.append(
                dict(
                    chunk_id=chunk.id,
                    issue="possible ASR marker",
                    marker="<is>",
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
            from .schema import Span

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
        speech_regions=[bounds(s) for s in regions] if regions is not None else None,
        chunks=chunks_out,
        failed_intervals=[dict(chunk_id=f.id, reason=f.reason, **bounds(f.span)) for f in failed],
        transcript=" ".join(c.text for c in chunks),
        words=rows,
        speaker_turns=serialize(timeline.regular),
        exclusive_turns=serialize(timeline.exclusive),
        utterances=turns,
        review_flags=review,
        documents=[],
        summary=dict(
            words=len(rows),
            timed=timed,
            assigned=sum(w["speaker_id"] is not None for w in rows),
            alignment_counts=dict(counts),
            speakers=len({s.speaker for s in timeline.regular}),
            failed_windows=len(failed),
            failed_seconds=sum(f.span.end - f.span.start for f in failed) / RATE,
        ),
    )
