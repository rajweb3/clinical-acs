"""Run multiple recordings with one verified model and print aggregate diagnostics."""

import argparse
import json
from time import perf_counter

import parrotletx as px


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--checkpoint", default="~/parrotlet/model")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--language-detection", action="store_true")
    parser.add_argument("--models", default="models")
    args = parser.parse_args()

    start = perf_counter()
    with px.load_model(
        args.checkpoint,
        device=args.device,
        compute_type="bfloat16",
        vad_method="silero",
        batch_size=args.batch_size,
        language_detection=args.language_detection,
        models=args.models,
    ) as model:
        print(json.dumps({"load_seconds": round(perf_counter() - start, 3)}), flush=True)
        for index, path in enumerate(args.audio, 1):
            start = perf_counter()
            result = model.transcribe(path)
            print(
                json.dumps(
                    {
                        "recording": index,
                        "status": result["status"],
                        "audio_seconds": result["duration_seconds"],
                        "processing_seconds": round(perf_counter() - start, 3),
                        "segments": len(result["segments"]),
                        "characters": len(result["text"]),
                        "oom_retries": len(result["provenance"]["oom_retries"]),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
