# Changelog

## 0.3.1 · 30 December 2026

Reliability release. Speech detection, decoding, alignment, diarization and speaker assignment rules are unchanged. BF16, batch size one, offline inference and all model pins are unchanged.

### Added

- **Window checkpoints.** The full runner saves each recognized window atomically under `asr-windows/`. `--resume` decodes only what is missing. Audio, model, precision, batch size, token cap, window plan, package or runtime changes invalidate saved windows.
- **Failure policy.** `failure_policy: strict` is the default and stops at the first window without usable text. `partial` records each failed interval and ends as `incomplete`.
- **Incomplete sessions.** They list `failed_intervals`, set `finalization_blocked`, export `transcript.partial.txt` with visible gaps and never write `transcript.txt`. `read_verified_run` and `check-run` reject them unless `allow_incomplete` or `--allow-incomplete` is given. The `run` command exits with status 3. The review page shows each gap in place.
- **Recognition provenance.** `provenance.asr` describes the recognition that produced the text, including after a replay. `provenance.settings_not_applied` lists settings that had no effect on it.
- **Capacity checks.** `asr_min_free_gpu_gib` and `asr_min_free_ram_gib` are checked separately before the recognizer loads. The T4 profile sets 12 and 10. They are off unless configured.
- **EC2 helper.** `PX_CONFIG` mounts an external profile. Runs refuse a busy GPU or low memory, and containers have a memory limit.

### Changed

- Termination signals stop the worker, remove temporary audio and mark the run `failed`. A worker also exits and removes the audio if its parent is killed. `--resume` clears leftovers from a crash.
- Errors from workers and the command line keep the package's own message and add a fixed hint for known library failures. Text from other libraries is never repeated.
- `doctor` exits with status 1 when the selected profile cannot run. Use `parrotletx doctor --device cpu` on a machine without a GPU.
- A run that reuses saved windows reports `uses_checkpoints` and no speed multiplier.

### Tests

- 50 new tests, 112 in total. They pass on Python 3.10, 3.11 and 3.12 and against the installed wheel. See the [validation record](docs/VALIDATION.md).
- `tests/test_worker_integration.py` runs the built-in recognizer, corrupted-model rejection, hard-crash recovery and partial sessions in real workers. It builds a miniature model on each run. No weights or altered checksums are stored.
- **Not tested:** the T4, CUDA, the Docker image, production weights and real speaker labeling. The EC2 helper was tested with simulated tools. The host memory requirement is an estimate.

### Compatibility

- Existing 0.1 and 0.2 sessions, chunk arrays, saved ASR results and finished run directories still work. New session fields are additive under `conversation-harness/0.2`.
- Resuming a 0.3.0 run directory recomputes its stages because the package version is part of every cache key.
- Python signatures only gained optional arguments. Direct callers of `transcribe` still need no storage.
- `WindowFailure` derives from both `RuntimeError` and `ValueError`, so existing handlers for the token cap and for empty text still match.

## 0.3.0 · 30 December 2026

- Persistent Python recognition API, optional language detection and verified hand-off to the full runner.

## 0.2.0 · 29 December 2026

- Isolated stages, model verification, review page, evaluation tools and deployment helper.
