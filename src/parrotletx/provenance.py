"""Describe the recognition that produced a transcript, not the settings of a later run."""

from .models import LOCK
from .version import __version__

# These settings have no effect when a run starts from an existing transcript.
ASR_SETTINGS = (
    "vad",
    "asr",
    "batch_size",
    "max_tokens",
    "precision",
    "target_seconds",
    "limit_seconds",
    "padding_ms",
    "merge_gap_ms",
    "asr_min_free_gpu_gib",
    "asr_min_free_ram_gib",
    "script_lock",
    "quiet_speech",
)


def window_settings(settings):
    if settings["vad"] == "energy":
        return None
    names = ("target_seconds", "limit_seconds", "padding_ms", "merge_gap_ms", "quiet_speech")
    return {k: settings[k] for k in names}


def locked_languages(settings):
    """Languages whose letters the recognizer was limited to. None without the script lock."""
    return list(settings["languages"]) if settings["script_lock"] else None


def recognized(settings, *, revision, result, retries):
    """Provenance for text recognized by this run. result is None for a silent recording."""
    builtin = settings["asr"] == "parrotlet"
    return {
        "origin": "pipeline",
        "executed": result is not None,
        "package": __version__,
        "provider": settings["asr"],
        "model": LOCK["parrotlet"]["id"] if builtin else None,
        "revision": LOCK["parrotlet"]["revision"] if builtin else revision,
        "device": settings["device"],
        "compute_type": settings["precision"],
        "vad_method": settings["vad"],
        "batch_size": settings["batch_size"],
        "effective_batch_sizes": result["batch_sizes"] if result else [],
        "max_tokens": settings["max_tokens"],
        "window_settings": window_settings(settings),
        "oom_retries": retries,
        "failure_policy": settings["failure_policy"],
        "script_lock": locked_languages(settings),
    }


def replayed(source):
    """Carry the recorded provenance forward. Say so when the source never had any."""
    if not isinstance(source, dict):
        return {"origin": "unrecorded", "revision": None}
    saved = source.get("provenance")
    saved = saved if isinstance(saved, dict) else {}
    if source.get("schema") == "parrotletx/asr/1":
        return {**saved, "origin": "transcription", "revision": source.get("revision")}
    if isinstance(saved.get("asr"), dict):
        return dict(saved["asr"])
    settings = saved.get("settings")
    # Before 0.3.1 a replay recorded its own defaults. Only a direct run can be trusted.
    if source.get("source") == "parrotlet" and isinstance(settings, dict):
        model = (saved.get("models") or {}).get("parrotlet") or {}
        return {
            "origin": "pipeline",
            "package": saved.get("package"),
            "provider": "parrotlet",
            "model": model.get("id"),
            "revision": model.get("revision"),
            "device": settings.get("device"),
            "compute_type": settings.get("precision"),
            "vad_method": settings.get("vad"),
            "batch_size": settings.get("batch_size"),
            "max_tokens": settings.get("max_tokens"),
        }
    return {"origin": "unrecorded", "revision": source.get("revision")}
