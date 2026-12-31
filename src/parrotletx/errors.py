"""Messages that are safe to show. Text written by another library is never repeated."""

import errno
import re
import traceback
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent

# Why a recognition window has no usable text. The codes are part of the session format.
REASONS = {
    "empty_transcript": "Missing transcript for an active speech window. Listen to this interval",
    "token_limit": "Token limit reached. Reduce window length or raise max_tokens",
    "non_finite_scores": "Non-finite decoder scores. Verify the model files and keep BF16 or FP32",
}

# Third-party failures get a fixed hint, matched by class name so nothing extra is imported.
HINTS = {
    "OutOfMemoryError": "GPU memory exhausted. Free the GPU or lower batch_size",
    "AcceleratorError": "The GPU reported an error. Check it with nvidia-smi and start again",
    "DiskFull": "The disk is full. Free some space and start again",
    "MemoryError": "Host memory exhausted. Free memory or raise the container limit",
    "CalledProcessError": "FFmpeg could not decode the recording. Check the file and its format",
    "TimeoutExpired": "FFmpeg took too long to decode the recording",
    "JSONDecodeError": "Invalid JSON. Check the transcript, session or checkpoint file",
    "YAMLError": "Invalid YAML. Check the configuration file",
    "ImportError": "A required library is missing or broken. Install the matching package extra",
    "FileNotFoundError": "A file or program is missing. Check the input, models and FFmpeg",
    "PermissionError": "Permission denied. Check the input, models and run directory",
}


# What a failure means for the job, matched by class name like the hints above.
KINDS = {
    "OutOfMemoryError": "out_of_memory",
    "MemoryError": "out_of_memory",
    "AcceleratorError": "gpu_error",
    "DiskFull": "disk_full",
    "WindowFailure": "no_text",
    "ModelFileError": "model_files",
    "ImportError": "configuration",
    "CalledProcessError": "invalid_input",
    "TimeoutExpired": "invalid_input",
}


class ModelFileError(ValueError):
    """A model file is missing, damaged or not part of the model lock."""


class StageError(RuntimeError):
    """A stage failed. The message is safe to show, and kind is one word for programs."""

    def __init__(self, message, *, stage, kind):
        self.stage, self.kind = stage, kind
        super().__init__(message)


class StageTimeout(StageError, TimeoutError):
    """A stage ran longer than worker_timeout."""


def _names(exc):
    """Class names for the tables above. Some problems have no class and show only in a detail."""
    names = [t.__name__ for t in type(exc).__mro__]
    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
        names.insert(0, "DiskFull")
    if isinstance(exc, RuntimeError):
        # The driver is out of memory before PyTorch can allocate, or the device is lost.
        if "CUDA error: out of memory" in str(exc):
            names.insert(0, "OutOfMemoryError")
        elif re.search("CUDA error|cuDNN error|CUBLAS", str(exc)):
            names.insert(0, "AcceleratorError")
    return names


def kind_of(exc):
    """Classify an exception. Anything unknown is internal, never a guess."""
    if isinstance(exc, StageError):
        return exc.kind
    return next((KINDS[name] for name in _names(exc) if name in KINDS), "internal")


class WindowFailure(RuntimeError, ValueError):
    """Named windows without usable text, next to any windows that did complete.

    Both bases are kept because callers of earlier releases catch either one.
    """

    def __init__(self, failures, completed=None):
        self.failures = dict(failures)
        self.completed = dict(completed or {})
        super().__init__(". ".join(f"{key}: {REASONS[code]}" for key, code in failures.items()))


def in_package(filename):
    return Path(filename).resolve().is_relative_to(PACKAGE)


def explain(exc):
    """Return a message written by this package or a fixed hint, otherwise None.

    A library can raise the same types as this package, from inside its frames.
    Only an exception from one of our own raise statements keeps its message.
    """
    frames = traceback.extract_tb(exc.__traceback__)
    if (
        frames
        and in_package(frames[-1].filename)
        and re.match(r"raise \w+\(", frames[-1].line or "")
    ):
        return str(exc)
    return next((HINTS[name] for name in _names(exc) if name in HINTS), None)
