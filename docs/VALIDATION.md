# Validation record · 29 December 2026

## Reproduced locally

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
