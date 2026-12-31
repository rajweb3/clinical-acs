# Changelog

## 0.4.2 · 31 December 2026

The recognizer stays loaded between recordings. All commands, Python calls and files of 0.4.1 work as before. Models, BF16, batch size one and offline inference are unchanged.

### Added

- **Worker and queue.** `parrotletx worker` loads the recognizer once and processes the recordings that `parrotletx submit` adds. `jobs` lists them and `cancel` stops one. In Python, use `JobQueue` and `serve`. One recording is processed at a time, and each has its own private directory.
- **Languages for each recording.** `submit --languages` and `transcribe(languages=...)`. With the script lock they decide which letters the text can use. Nothing carries over to the next recording.
- **No duplicates.** The same recording with the same languages is accepted once, also under another file name. `--again` asks for a separate run. A failed, incomplete or cancelled job can be submitted again and keeps its finished windows.
- **Recovery.** After a crash, a hang or a GPU error, a new process continues the job. The worker gives a job up after two attempts. It stops when nothing works any more or the disk is almost full, and `jobs` shows the reason.
- **Kinds of errors.** Missing memory, GPU errors, a full disk, damaged models, wrong configuration, bad recordings, missing text, timeouts and crashes are told apart.
- **Measurements for each job.** Waiting time, loading time, the time of every stage, and free GPU and host memory before, during and after the job.
- `run_pipeline` accepts the loaded model as `recognizer`, and a `progress_callback`.
- `examples/stability.py` runs many recordings through one worker. It checks equal results, failures and memory.
- `deploy/ec2.sh` has the actions `worker`, `submit`, `jobs`, `cancel`, `stop` and `stability`.

### Fixed

- **Language tags.** The recognizer often starts a window with a tag such as `<hi>` or `<en-in>`. The conversation showed it as if somebody had said it. Now it is in no line and does not count as a word error. The source text keeps it. A tag in another place or of another language gets a review flag, and a window with nothing but a tag counts as missing text.
- **Hindi words with a letter that the timing model lacks.** The model does not know ॉ, ऑ and ः. Words such as मेटफॉर्मिन and डॉक्टर had no time and therefore no speaker. With `word_times: extended`, their other letters now carry the time, which is always marked as weak. This applies only to letters of the model's own script, so English words still go to the English model.

### Changed

- A failed stage raises `StageError` with `stage` and `kind`. It is still a `RuntimeError`, and a timeout is still a `TimeoutError`. A problem with a model file raises `ModelFileError`, which is still a `ValueError`.
- A full disk and a GPU error have their own messages, also without a worker.

### Tests

- 51 new tests, 216 in total. They pass on Python 3.10 and 3.11 and against the installed wheel. 92 deliberate faults in the new code were all caught. See the [validation record](docs/VALIDATION.md).
- In a T4 trial before this release, four recordings gave identical sessions with the recognizer kept loaded. Each took 44 to 66 seconds instead of 114 to 177.
- On the T4, the worker processed three recordings in English, Hindi and Kannada with one model load, before and after the two fixes. With them, all 94 words of the Hindi recording have a time and a speaker instead of 89.
- On the T4, 50 recordings in a row with one loaded model gave the same words, times and speakers as 0.4.1, without an error and without shrinking memory. A killed process and a stopped worker continued with their saved windows. A recording of 15 minutes took 271 seconds.
- **Not tested:** a recording from a clinic room, a real visit of 15 minutes and a real Kannada conversation.

### Compatibility

- New fields and arguments are additive. Sessions and finished runs from earlier releases still load, verify and replay.
- Resuming an older run directory recomputes its stages, because the package version is part of every cache key.

## 0.4.1 · 31 December 2026

Fixes from the first T4 run of 0.4.0 and an independent review. `configs/t4.yaml` still keeps the behavior of 0.3.1. Models, BF16, batch size one and offline inference are unchanged.

### Added

- **Quiet voices.** `quiet_speech: true` looks again for a voice that is much quieter than the main one, for example a patient far from the microphone. Before, such speech was lost without a trace. It is on in `configs/clinic.yaml`. Recovered voices are flagged and read `(quiet voice)` in the conversation and the review page.
- `weak_timing_fraction` in `parrotletx evaluate`, because the share of words with a time says nothing about accuracy.

### Fixed

- A replay no longer repeats findings of an earlier run about word times and speakers. Findings about the text stay. `provenance.replaced_review_flags` counts the rest.
- The ASR-only path, `examples/reuse_model.py` and `deploy/ec2.sh asr`, returns status 3 when a recording has speech without text. It returned 0 before.
- Normalized error rates no longer count invisible joining characters. In Kannada they made correct words look wrong.
- The workflow file for automatic tests is valid again.

### Changed

- A window that holds only a recovered quiet sound may stay without words. It is reported as `quiet_sound_without_text` and does not stop the run.
- `deploy/ec2.sh control` turns the check for quiet voices off, because it uses no speech detector.

### Tests

- 19 new tests, 165 in total. They pass on Python 3.10 and 3.11 and against the installed wheel. 30 deliberate faults in the new code were all caught. See the [validation record](docs/VALIDATION.md).
- On the T4, a public Kannada clip went from 80 to 121 of 122 words. The text of a Hindi-English and an English recording did not change.
- **Not tested:** a recording from a clinic room with a distant patient, and a real Kannada conversation.

### Compatibility

- New fields are additive. Sessions and finished runs from earlier releases still load, verify and replay.
- Resuming an older run directory recomputes its stages, because the package version is part of every cache key.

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
