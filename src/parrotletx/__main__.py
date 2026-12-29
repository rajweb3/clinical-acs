import argparse
import json
from . import load_audio, load_chunks
from .schema import RATE


def main():
    parser = argparse.ArgumentParser(description="Check recording and chunk compatibility locally")
    parser.add_argument("audio")
    parser.add_argument("chunks")
    args = parser.parse_args()
    audio = load_audio(args.audio)
    chunks = load_chunks(args.chunks, len(audio))
    print(json.dumps({
        "audio_seconds": len(audio)/RATE,
        "chunks": len(chunks),
        "covered_seconds": sum(c.span.end-c.span.start for c in chunks)/RATE,
        "markers": sum(c.text.count("<is>") for c in chunks),
        "over_30s": [c.id for c in chunks if c.span.end-c.span.start > 30*RATE],
        "check": "bounds_only",
    }, indent=2))


if __name__ == "__main__":
    main()
