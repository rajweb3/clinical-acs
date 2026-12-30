# Changelog

## 0.4.0 · 31 December 2026

Language, word timing and speaker options for clinic recordings. All are off by default, and `configs/t4.yaml` keeps the behavior of 0.3.1. `configs/clinic.yaml` turns them on for the T4 pilot. BF16, batch size one, offline inference and all earlier model pins are unchanged.

### Added

- **Script lock.** `script_lock: true` limits recognized text to Latin letters and the letters of `languages`. It works inside decoding and never edits finished text. A window that wanted other letters gets the review flag `script_limited`, which survives resume and replay.
- **Extended word timing.** `word_times: extended` keeps weak word times and marks them with `weak_timing`. It also times English words at the edges of a window and next to numbers. Numbers stay untimed.
- **Nemotron speaker model.** `diarization: nemotron` selects a pinned model that follows short replies better. Its newer library has a separate directory that only the speaker worker imports. The Docker image contains it.
- **Readable conversation.** `conversation` in the session, `conversation.txt` and a section in the review page show one line per turn. Words without a speaker never receive one, and are marked when another voice may have said them. A short reply that another voice may have spoken gets its own line.
- **Clinic profile and languages.** `configs/clinic.yaml` for the pilot, `PX_LANGUAGES` for the EC2 helper and `--languages` for `doctor`, `verify` and `fetch`.

### Changed

- `verify` without names checks every model that the profile and languages use. The EC2 helper uses this.
- The review page groups review flags by type and marks less certain word times.
- A run with the Nemotron model stops before recognition when its library is missing or too old.
- `read_verified_run` and `check-run` also verify `conversation.txt`.

### Tests

- 33 new tests, 145 in total. They pass on Python 3.10, 3.11 and 3.12 and against the installed wheel. 35 deliberate faults in the new code were all caught. See the [validation record](docs/VALIDATION.md).
- The real timing and speaker models ran on public recordings in English, Hindi, Kannada and two mixtures, on a CPU.
- **Not tested:** the 0.4.0 image, the T4 and CUDA for the new options, and the script lock with the production recognizer inside this package. Kannada recognition has not been tested at all.

### Compatibility

- Sessions, saved ASR results and finished run directories from earlier releases still load, verify and replay. New fields are additive under `conversation-harness/0.2`.
- Resuming an older run directory recomputes its stages, because the package version is part of every cache key.
- `Settings`, `Chunk`, `Word` and `Attribution` gained optional fields at the end. Existing calls keep working.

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
