# Validation record

## 0.4.0 · 31 December 2026

Four options, all off by default. Per-test results are in the [test evidence](evidence/0.4.0-tests.txt).

| Environment (macOS arm64, CPU) | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Python 3.11.18, source, model and speaker libraries | 145 | 0 | 0 |
| Python 3.10.22, source, model libraries | 144 | 0 | 1 |
| Python 3.12.10, source, model and speaker libraries | 145 | 0 | 0 |
| Python 3.11.18, installed wheel, model and speaker libraries | 145 | 0 | 0 |
| Python 3.11.18, installed wheel, required dependencies only | 123 | 0 | 22 |

The speaker library needs Python 3.11, so its test is skipped on 3.10. 35 single changes that each disable one new safeguard were applied in a temporary copy, and every one failed at least one test. Linux builds exist for every package in `deploy/speaker.lock`.

### Real timing and speaker models on public recordings

The pinned Hindi, English and Kannada timing models and the pinned Nemotron model ran in real workers through the command line. The text was given, so these runs say nothing about recognition.

**Clean read speech.** Six clips per set from [FLEURS](https://huggingface.co/datasets/google/fleurs), alternating between female and male readers with 0.4 second pauses. Sets last 43 to 47 seconds.

| Set | Words | Timed, strict | Timed, extended | Of these, weak | Inside the right clip | Right voice |
|---|---:|---:|---:|---:|---:|---:|
| English | 94 | 95% | 100% | 5 | 100% | 100% |
| Hindi | 104 | 57% | 100% | 45 | 100% | 100% |
| Kannada | 56 | 57% | 100% | 24 | 100% | 100% |
| Hindi and English | 89 | 65% | 100% | 21 | 100% | 100% |
| Kannada and English | 68 | 84% | 100% | 6 | 100% | 100% |

This is an easy test. Nobody talks at the same time, and a time only had to fall inside its clip.

**Three real two-person visits.** Public recordings from the [Eka Care evaluation dataset](https://huggingface.co/datasets/ekacare/eka-medical-asr-evaluation-dataset), 7.4 minutes and 1,487 words in Hindi and English, with the published human transcripts. Counts include 46 lone punctuation marks.

| | Strict | Extended |
|---|---:|---:|
| Words with a time | 25% | 94% |
| Words with a speaker | 24% | 85% |
| Voices found in each visit | 2 | 2 |

1,002 of the 1,394 extended times are weak. The speakers of these visits have no reference labels, so this is coverage, not accuracy. In one visit, 17 words lost their place because the English model left no audio for the Hindi words next to it. They stay untimed. Aligning both languages in one pass would address this.

**One public Hindi-English clip of 70 seconds, with the text recognized on the T4.** Timed words rose from 48 to 172 of 177 and words with a speaker from 45 to 157. A user had confirmed the speakers and words of the first 26 seconds by ear. Of those 77 words, none changed speaker, and 8 confirmed ones are now marked uncertain because both people were speaking. Two weakly timed words later in the clip differ from the earlier preview.

**Stability.** Six versions of this clip with small shifts, noise and volume changes were timed again. 18 of 119 Hindi words moved by more than 0.15 seconds in at least one version. 17 of these were marked weak.

**Length.** The Nemotron model labeled 30 minutes of repeated audio in 24 seconds on the CPU with a peak of 1.4 GB of memory.

**Script lock.** The filter was checked against the recognizer's real tokenizer. No token needed for ordinary English, Hindi or Kannada text is blocked. Real greedy decoding with random miniature models never produced a blocked token and left unaffected output unchanged.

### T4 pilot of 0.3.1

The operator built the 0.3.1 image on a g4dn.xlarge and ran it offline with the production weights. The recordings were public, synthetic, a call without clinical content, or the two earlier dictations.

| Measurement | Result |
|---|---|
| GPU memory peak | 11,261 MiB |
| Host memory peak, whole machine | 4,128 MiB |
| Recognition of 197.6 seconds, `merge_gap_ms` 1000, 3000 and 5000 | 94.2, 59.9 and 48.7 seconds with 25, 12 and 8 windows |
| Batch of two at 5000 | 74.7 seconds, and the text changed. Rejected |
| Word error rate on the Hindi-English clip | 11.2%, or 8.6% when spelling variants count as equal. All medicine names were correct. About four short patient replies were missing |
| English call, 8 windows | 2 windows came out in Hindi or Malayalam letters. A trial version of the script lock restored both to English with nearly the same words |
| Community-1 on the Hindi-English clip | 0 of 12 short patient replies had the patient's voice |
| Nemotron on the same clip, on a CPU | At least 9 of 12, with all 23 doctor phrases correct |

One clip per language is too little for an accuracy claim. The word error rate comes from a single reference and was scored with this package.

### Limits of this evidence

- The 0.4.0 image, CUDA for the Nemotron model and the built-in script lock with the production recognizer have not run on the T4.
- Kannada recognition has not been tested. Kannada timing was tested on clean read speech only.
- The Nemotron model gave one synthetic recording a third voice after about 45 seconds. It has not been checked by ear on an English conversation.
- No recording has reference word times or complete reference speaker turns, so there is no boundary error and no diarization error rate.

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
