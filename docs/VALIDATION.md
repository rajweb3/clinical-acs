# Validation record

## 0.3.1 · 30 December 2026

Reliability changes only. No recording, production weight, Docker runtime or GPU was used, so no accuracy, speed or memory figure changes. Per-test results are in the [test evidence](evidence/0.3.1-tests.txt).

| Environment (macOS arm64, CPU) | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Python 3.11.18, source, model libraries | 112 | 0 | 0 |
| Python 3.10.22, source, model libraries | 112 | 0 | 0 |
| Python 3.12.10, source, model libraries | 112 | 0 | 0 |
| Python 3.11.18, installed wheel, model libraries | 112 | 0 | 0 |
| Python 3.11.18, installed wheel, required dependencies only | 98 | 0 | 14 |
| Python 3.13.1, source, no model libraries | 99 | 0 | 13 |

Skipped tests need PyTorch, Transformers, Silero or, for one test, SciPy. Model libraries are PyTorch and torchaudio 2.9.1, Transformers 4.57.3, NumPy 2.2.6 and Silero 6.2.0. The installed wheel matched the source files. Lint, format, shell syntax and whitespace checks passed with Ruff 0.17.8 and Bash 3.2.

- **Built-in recognizer.** A miniature random model went through verification, loading, decoding and export in the real worker process. The worker, a batch of two and the in-process API returned the same text.
- **Corrupted models.** `verify`, `run` and `load_model` rejected single changed bits in the encoder, decoder, projector, tokenizer and prompt source, a truncated file, a missing file and unlisted extra weights. The shipped lock rejected the miniature model. The prompt digest rejected another source even when a test lock listed it.
- **Hard crash.** The parent and worker were killed together during recognition. The run was rejected, resume removed the leftover audio and decoded only the missing windows, and the chunks matched an uninterrupted run. A worker whose parent was killed removed its audio. An altered saved window was rejected.
- **Partial sessions.** Real decoding produced a token-limit gap and an empty-text gap. `check-run`, `read_verified_run` and strict replay rejected the session. Partial replay kept both gaps.
- **Earlier artifacts.** `tests/fixtures/release-0.3.0` was produced by the committed 0.3.0 code. The finished run verifies, resumes and replays. The saved ASR result replays.
- **Deliberate faults.** 19 single changes that each disable one new safeguard were applied in a temporary copy. Every fault failed at least one test. This check preceded the worker integration tests and a wording change in one message.

### Limits of this evidence

- The miniature model has random or briefly fitted weights. It proves control flow and integrity checks, never transcription quality, speed or memory use.
- All runs used macOS on CPU. The image, Linux workers, CUDA memory recovery and BF16 decoding on the T4 were not exercised. CI has not run because the repository has no remote.
- The EC2 helper ran with simulated `docker`, `nvidia-smi` and `free`, and a local replacement for `flock`.
- Killing every process is close to a power loss but does not test storage that loses acknowledged writes.
- The 10 GiB host memory requirement is an estimate until measured on the T4.
- Real alignment and speaker models were not run for this release. Their code is unchanged.

## 0.3.0 · 30 December 2026

The full local run passed 62 tests with no skips on Linux with Python 3.12, PyTorch and torchaudio 2.9.1 CPU builds, Transformers 4.57.3, NumPy 2.2.6 and Silero 6.2.0. A core-only run passed with six optional neural tests skipped. The Linux Python 3.11 binary dependency dry run resolved 127 packages. The Docker shell tests simulate the container command and check arguments and mounts. No Docker runtime or target GPU was available.

The public load and transcribe path was exercised with a locally generated miniature checkpoint, a real feature extractor, encoder, projector, tokenizer and decoder. The test produced identical segments for one- and two-window batches on CPU. The example also handled two successive passes over the same public speech sample with a single miniature model load, Silero and optional language detection enabled. These tests establish API behavior only.

The verified optional acoustic detector classified the model publisher’s Thai sample as `th`. Separate Silero and detector checks on the private recordings produced the following window labels. No fresh ASR or speaker labeling was performed on those recordings in this test.

| Recording | Windows | Hindi | No label | Other predictions |
|---|---:|---:|---:|---|
| First | 9 | 4 | 4 | 1 Urdu |
| Second | 16 | 4 | 9 | 1 Urdu, 1 Tamil, 1 Mongolian |

These labels are inconsistent with the expected Hindi-English conversations. No human language boundaries were supplied. Keep language detection off by default. Never use its output to choose a clinical language, correct source text or constrain the aligner. The baseline timing figures below came from the previous release.

## 0.2.0 · 29 December 2026

- Linux CPU, Python 3.12, PyTorch and torchaudio 2.8.0 CPU builds, Transformers 4.57.3, Silero 6.2.0. This differs from the target GPU image. The full local unit and integration run passed 49 tests with no skips.
- Tested FFmpeg decoding, synthetic CTC paths against exhaustive search, real tiny transformer networks, tensor batch parity, numerical error rejection, simulated memory pressure, real Silero silence detection, speaker fixtures, worker cleanup, file permissions, retries and checkpoint invalidation.
- Verified the locked Hindi and English checkpoints and used them for a local CPU replay. The English checkpoint loader reported a missing augmentation-only masking vector. The model runs in evaluation mode. No clinical accuracy claim follows from this test.
- Verified the pinned Kannada checkpoint on CPU, loaded the CTC model and processed a one-second synthetic silence control. The supplied Kannada word was marked low evidence and given no timestamp. This verifies loading and inference only. Kannada speech and bilingual timing still require representative labeled recordings.
- Checked the local viewer in Chromium with a correct and an incorrect recording. The correct file enabled word playback, the mismatch blocked it and the test recorded no HTTP requests. The page fit a 375-pixel viewport.
- The Linux Python 3.11 dependency dry run resolved 123 packages using binary distributions. A simulated Docker command validated the shell wrapper’s argument parsing, offline flags, private per-run mounts and resume behavior. The Docker image and AWS runtime were not available locally.

## Private recording replay

The uploaded compressed recordings were decoded locally at 16 kHz mono. The frozen chunk texts and times were reconstructed from the user-supplied JSON in the project conversation. The source pairs did not include a prior waveform fingerprint. Identity therefore remains a reviewer check. No recording or result is distributed in this repository.

| Measure | Recording 1 | Recording 2 |
|---|---:|---:|
| Decoded seconds | 92.916 | 104.724 |
| Frozen ASR chunks | 4 | 5 |
| Verbatim characters, including single-space joins | 846 | 584 |
| Whitespace-separated items | 186 | 127 |
| Timed items | 61 (32.8%) | 46 (36.2%) |
| Below score floor | 99 | 55 |
| Unsupported items | 26 | 24 |
| Marker tokens | 0 | 2 |
| Fresh replay wall time, seconds | 48.07 | 47.57 |
| Separate Silero speech regions | 39 | 33 |
| Separate Silero merged windows | 9 | 16 |

Both replay outputs matched the frozen transcript exactly. Counts include punctuation-only tokens and markers. The configured minimum per-token score was 0.10. The first recording used both Hindi and English models. The second used Hindi only because no eligible secondary run had two reliable boundaries. The conservative score rejects a word when just one of its token means is too low. These are coverage figures, not timing correctness. Review a labeled subset before changing calibration.

Silero was exercised separately from replay. The merged windows refer to the independent detector test, not the frozen ASR segmentation. Investigate the number of short windows, especially on the second call, before predicting overall throughput.

## Still unverified

The complete model did not run in this CPU workspace. Gated speaker weights, actual T4 throughput, new ASR output, true batch parity on the full decoder, Kannada timing, Docker startup and reference-based WER, DER and timing errors remain open. The speaker stage was disabled in real replay. The absence of assigned voices in those sessions does not describe the number of people in either recording.
