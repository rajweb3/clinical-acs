"""Run multiple recordings with one verified model and print aggregate diagnostics.

Exit status: 0 when every recording is complete, 1 on an error, 2 for invalid arguments and 3
when a recording has speech without text under failure_policy partial.
"""

import argparse
import json
from time import perf_counter

import parrotletx as px


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--checkpoint", default="~/parrotlet/model")
    parser.add_argument("--config", help="YAML profile. Its precision, VAD and batch size apply")
    parser.add_argument("--languages", nargs="+", choices=["hi", "kn", "en"])
    parser.add_argument("--batch-size", type=int, help="Overrides the profile. Defaults to 1")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--language-detection", action="store_true")
    parser.add_argument("--models", default="models")
    args = parser.parse_args()

    start = perf_counter()
    with px.load_model(
        args.checkpoint,
        device=args.device,
        config=px.Settings.load(args.config, languages=args.languages),
        compute_type=None if args.config else "bfloat16",
        vad_method=None if args.config else "silero",
        batch_size=args.batch_size,
        language_detection=args.language_detection,
        models=args.models,
    ) as model:
        print(json.dumps({"load_seconds": round(perf_counter() - start, 3)}), flush=True)
        incomplete = False
        for index, path in enumerate(args.audio, 1):
            start = perf_counter()
            result = model.transcribe(path)
            incomplete = incomplete or result["status"] == "partial"
            print(
                json.dumps(
                    {
                        "recording": index,
                        "status": result["status"],
                        "audio_seconds": result["duration_seconds"],
                        "processing_seconds": round(perf_counter() - start, 3),
                        "segments": len(result["segments"]),
                        "failed_intervals": len(result["failed_intervals"]),
                        "script_limited": sum(
                            flag["issue"] == "script_limited" for flag in result["review_flags"]
                        ),
                        "characters": len(result["text"]),
                        "oom_retries": len(result["provenance"]["oom_retries"]),
                    }
                ),
                flush=True,
            )
    if incomplete:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
