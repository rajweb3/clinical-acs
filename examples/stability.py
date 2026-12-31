"""Process many recordings with one loaded model and check that nothing drifts.

The recordings are processed in turn, many times. The same recording must always give the same
text, word times and speakers, no job may fail or need a second attempt, and free memory must not
shrink. The report has only counts, times and memory. Exit status: 0 when all of this holds,
1 otherwise.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

import parrotletx as px
from parrotletx.storage import digest, read, write

# Free memory may differ this much between two groups of five jobs, in GiB.
DRIFT = 0.3


def recording(text):
    path, _, languages = text.partition("=")
    if not languages:
        raise argparse.ArgumentTypeError("Write FILE=LANGUAGES, for example visit.wav=hi,en")
    return Path(path), languages.split(",")


def signature(session):
    keys = ("text", "start_sample", "end_sample", "speaker_id")
    return digest([[word[k] for k in keys] for word in session["words"]])


def numbers(values):
    values = [v for v in values if v is not None]
    return [round(f(values), 1) for f in (min, median, max)] if values else None


def shrinks(values):
    """Compare the first jobs after the warm-up with the last ones."""
    values = [v for v in values if v is not None]
    return len(values) >= 12 and mean(values[2:7]) - mean(values[-5:]) > DRIFT


def show(report):
    def line(title, values):
        print(f"{title:<34}", " / ".join("-" if v is None else str(v) for v in values))

    print(f"\nversion {report['version']} | jobs {report['jobs']} | {report['states']}")
    print(f"model loads (s) {report['model_load_seconds']} | errors {report['errors'] or 'none'}")
    for name, row in report["recordings"].items():
        same = {True: "yes", False: "NO", None: "not compared"}[row.get("same_as_reference")]
        print(
            f"{name}: {row['completed']} times, {row['different_results']} result, as before: {same}"
        )
        line("   seconds, min / median / max", row["seconds_min_median_max"] or [None])
    for stage, values in report["stage_seconds_min_median_max"].items():
        line(f"{stage} seconds", values or [None])
    for stage, value in report["gpu_peak_gib"].items():
        line(f"{stage} GPU peak in GiB", [value])
    for name in ("gpu_free_gib", "host_free_gib"):
        if name in report:
            line(f"{name}, first / last / lowest", report[name].values())
    print("STABLE" if not report["problems"] else "NOT STABLE: " + ". ".join(report["problems"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recordings", nargs="+", type=recording, metavar="FILE=LANGUAGES")
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--models")
    parser.add_argument("--asr-dir")
    parser.add_argument("--reference", help="Earlier run per recording, with {name} in the path")
    args = parser.parse_args()
    cfg = px.Settings.load(args.config, models=args.models, asr_dir=args.asr_dir)
    queue = px.JobQueue(args.queue)
    order = []
    for number in range(args.jobs):
        path, languages = args.recordings[number % len(args.recordings)]
        order.append((queue.submit(path, languages, again=True)["id"], path.stem))
    counts = px.serve(queue, args.runs, cfg, drain=True)

    jobs = {job["id"]: job for job in queue.jobs()}
    rows = [(name, jobs[key]) for key, name in order]
    measured = [job.get("metrics") or {} for _, job in rows]
    problems = []
    report = {"version": px.__version__, "jobs": len(rows), "states": counts, "recordings": {}}
    if counts != {"review_required": len(rows)}:
        problems.append("not every job was completed")
    for path, _ in args.recordings:
        name = path.stem
        own = [job for other, job in rows if other == name and job["state"] == "review_required"]
        results = Counter(signature(read(args.runs / j["id"] / "session.json")) for j in own)
        row = dict(
            completed=len(own),
            different_results=len(results),
            seconds_min_median_max=numbers(j["metrics"]["processing_seconds"] for j in own),
        )
        if len(results) > 1:
            problems.append(f"{name} gave different results")
        earlier = Path(args.reference.format(name=name)) if args.reference else None
        if earlier and earlier.is_file() and results:
            row["same_as_reference"] = set(results) == {signature(read(earlier))}
            if not row["same_as_reference"]:
                problems.append(f"{name} differs from the reference")
        report["recordings"][name] = row
    stages = sorted({s for m in measured for s in m.get("stage_seconds", {})})
    report["stage_seconds_min_median_max"] = {
        stage: numbers(m.get("stage_seconds", {}).get(stage) for m in measured) for stage in stages
    }
    peaks = [m.get("gpu_peak_gib", {}) for m in measured]
    report["gpu_peak_gib"] = {s: max(p[s] for p in peaks if s in p) for p in peaks for s in p}
    for name in ("gpu_free_gib", "host_free_gib"):
        after = [m.get(name, {}).get("after") for m in measured]
        lowest = [m.get(name, {}).get("lowest") for m in measured]
        if any(v is not None for v in after):
            report[name] = dict(
                after_first=after[0],
                after_last=after[-1],
                lowest_during_a_job=min(v for v in lowest if v is not None),
            )
        if shrinks(after):
            problems.append(f"{name} shrinks from job to job")
    report["engine_gib_min_median_max"] = numbers(m.get("engine_gib") for m in measured)
    report["model_load_seconds"] = [
        m["model_load_seconds"] for m in measured if m.get("model_load_seconds")
    ]
    report["repeated_attempts"] = sum(job["attempts"] - 1 for _, job in rows)
    report["errors"] = dict(Counter(e["kind"] for _, job in rows for e in job["errors"]))
    if report["repeated_attempts"]:
        problems.append("a job needed a second attempt")
    report["problems"] = problems
    write(args.runs / "report.json", report)
    show(report)
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
