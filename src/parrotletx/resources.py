"""Independent host memory and GPU checks before a recognizer is loaded."""

import gc
import sys
from contextlib import suppress
from pathlib import Path

GIB = 2**30


def host_free(proc="/proc", cgroup="/sys/fs/cgroup"):
    """Bytes available to a new process within any container limit. None when unknown."""
    try:
        rows = dict(x.split(":", 1) for x in Path(proc, "meminfo").read_text().splitlines())
        free = int(rows["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return None
    for limit, used, stat, cache in (
        ("memory.max", "memory.current", "memory.stat", "inactive_file"),
        (
            "memory/memory.limit_in_bytes",
            "memory/memory.usage_in_bytes",
            "memory/memory.stat",
            "total_inactive_file",
        ),
    ):
        try:
            ceiling = int(Path(cgroup, limit).read_text())
            current = int(Path(cgroup, used).read_text())
            rows = dict(x.split() for x in Path(cgroup, stat).read_text().splitlines())
            # File cache is reclaimed on demand, so it does not count as used.
            free = min(free, max(0, ceiling - current + int(rows.get(cache, 0))))
        except (OSError, ValueError):
            continue
    return free


def process_memory(proc="/proc"):
    """Bytes of physical memory used by this process. None when unknown."""
    try:
        rows = dict(x.split(":", 1) for x in Path(proc, "self/status").read_text().splitlines())
        return int(rows["VmRSS"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return None


def gpu_free():
    """Free bytes on the selected device, counting other processes. None without CUDA."""
    import torch

    return torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else None


def release_gpu():
    """Return unused GPU memory to other processes."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        # After a GPU error every further call fails too. That must not hide the first error.
        with suppress(RuntimeError):
            torch.cuda.empty_cache()


def survey(cfg):
    """Return measurements and problems. One failed check never hides the other."""
    report = {"free_gpu_gib": None, "free_ram_gib": None}
    problems = []
    checks = [("host memory", "free_ram_gib", host_free, cfg.asr_min_free_ram_gib)]
    if cfg.device == "cuda":
        checks.insert(0, ("GPU memory", "free_gpu_gib", gpu_free, cfg.asr_min_free_gpu_gib))
    for label, name, measure, required in checks:
        free = measure()
        if free is None:
            # Platforms without /proc cannot answer. A missing GPU is always a problem.
            if name == "free_gpu_gib":
                problems.append("CUDA unavailable. Check the GPU runtime or select device='cpu'")
            continue
        report[name] = round(free / GIB, 2)
        if required and free < required * GIB:
            problems.append(f"Only {free / GIB:.1f} GiB {label} free, {required:g} GiB required")
    return report, problems


def require(cfg):
    report, problems = survey(cfg)
    if problems:
        raise RuntimeError(". ".join(problems))
    return report
