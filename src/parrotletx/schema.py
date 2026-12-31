"""Half-open sample intervals on the original 16 kHz timeline."""

import re
from dataclasses import dataclass
from typing import Protocol, Sequence

RATE = 16000
# The recognizer can write a language tag, such as <hi>, <en-in> or <is>. Nobody said it.
MARKER = re.compile(r"<([a-z]{2,3})(?:-[a-z]{2,4})?>", re.IGNORECASE)


def spoken(text):
    """The text without language tags. The source text always keeps them."""
    return MARKER.sub("", text)


def is_marker(word):
    """True for a tag alone or next to punctuation, but not for a tag that touches a word."""
    rest = spoken(word)
    return rest != word and not any(c.isalnum() for c in rest)


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int

    def __post_init__(self):
        if (
            type(self.start) is not int
            or type(self.end) is not int
            or not 0 <= self.start < self.end
        ):
            raise ValueError("Expected a positive interval in integer samples")


def window_id(number):
    """ID of a recognition window. The first window has number one."""
    return f"c{number:03}"


@dataclass(frozen=True)
class Chunk:
    id: str
    span: Span
    text: str
    # The recognizer wanted letters outside the selected languages. Listen to this window.
    script_limited: bool = False


@dataclass(frozen=True)
class FailedWindow:
    """Active speech without usable text. It must stay visible in every later artifact."""

    id: str
    span: Span
    reason: str

    def flag(self):
        return dict(
            chunk_id=self.id,
            issue="asr_window_failed",
            reason=self.reason,
            start_sample=self.span.start,
            end_sample=self.span.end,
        )


@dataclass(frozen=True)
class Word:
    chunk_id: str
    text: str
    span: Span | None
    status: str = "aligned"
    score: float | None = None
    model: str | None = None
    # Timed, although at least one letter had acoustic evidence below the configured floor.
    weak: bool = False

    def __post_init__(self):
        if self.score is not None and not 0 <= self.score <= 1:
            raise ValueError("Invalid alignment confidence")
        if (self.span is not None) != (self.status == "aligned"):
            raise ValueError("Timing and alignment status disagree")
        if self.weak and self.span is None:
            raise ValueError("Only a timed word can have weak timing")


@dataclass(frozen=True)
class Turn:
    span: Span
    speaker: str

    def __post_init__(self):
        if not self.speaker:
            raise ValueError("Empty speaker label")


@dataclass(frozen=True)
class Timeline:
    regular: Sequence[Turn]
    exclusive: Sequence[Turn] | None = None


@dataclass(frozen=True)
class Attribution:
    word: Word
    speaker_id: str | None
    reason: str
    overlap: bool | None
    coverage: float
    role: str = "unknown"
    margin: float = 0.0
    # Speaker with the most evidence, also when it was too little to assign. None for a tie.
    leading: str | None = None


class VAD(Protocol):
    def detect(self, audio) -> Sequence[Span]: ...


class ASR(Protocol):
    max_batch_size: int

    def transcribe_batch(self, clips: dict[str, object]) -> dict[str, str]: ...


class Aligner(Protocol):
    def align(self, clip, chunk: Chunk) -> Sequence[Word]: ...


class Diarizer(Protocol):
    def diarize(self, audio) -> Timeline: ...
