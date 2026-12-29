# Public source review and reuse

The review covered all 17 runtime Python modules and the three Python test files in [repository 576103395 at the reviewed revision](https://api.github.com/repositories/576103395/git/trees/46a4714dd56f39ff83c037dd63680abfcd287178?recursive=1). The revision is `46a4714dd56f39ff83c037dd63680abfcd287178`. The review compared the downloaded files with the Git tree and inspected package structure, functions, dependencies and critical algorithms. No model assets from that project are bundled.

| Area | Engineering decision |
|---|---|
| `__init__`, `__main__`, `transcribe` | Keep a small public API, a CLI and ordered stages. The new runner uses isolated workers and durable stage outputs. |
| `audio` and `asr` | Decode with FFmpeg. Implement Parrotlet prompt building, tensor generation and batch ordering locally. The reference decoder's feature assumptions and token context handling do not apply. |
| `vads/__init__`, `vads/vad`, `vads/silero`, `vads/pyannote` | Adapt speech-region merging. Separate detection from window planning, preserve sample indices and use the locally installed Silero asset. |
| `alignment` | Implement explicit blank-state CTC path search. A repeated target requires blank separation. Pin language vocabularies, retain unknown gaps and decline to publish a time based only on interpolation. |
| `diarize` | Adapt interval intersection and per-speaker aggregation. Use the full recording, a prefix-maximum end index and same-speaker union to handle nested ranges. Keep competing voices and ties unassigned. |
| `schema`, `device_utils`, `log_utils` | Define immutable data records, explicit devices and aggregate-only CLI output. |
| `utils`, `SubtitlesProcessor`, `conjunctions` | Keep display grouping separate. Skip subtitle formatting, inferred boundaries and punctuation-based speaker assumptions. |
| Tests for optional dependencies, model fallback and interpolation | Exercise optional imports, deliberate missing-model failure, nonzero blank identifiers, unresolved words and original-clock invariants. |

The two adapted areas are tracked in [NOTICE.txt](../NOTICE.txt). Retain the [BSD terms](../LICENSE-BSD-2-Clause.txt) in source and binary distributions. Future changes must check file-specific provenance, record a revision and add regression coverage. Do not import model-specific code merely because it is available.
