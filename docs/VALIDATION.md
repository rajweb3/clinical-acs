# Validation record

## 0.4.2 · 31 December 2026

A worker keeps the recognizer loaded and processes a queue. Per-test results are in the [test evidence](evidence/0.4.2-tests.txt).

| Environment (macOS arm64, CPU) | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Python 3.11.18, source, model and speaker libraries | 216 | 0 | 0 |
| Python 3.10.22, source, model libraries | 215 | 0 | 1 |
| Python 3.11.18, installed wheel, model and speaker libraries | 216 | 0 | 0 |
| Python 3.11.18, installed wheel, required dependencies only | 191 | 0 | 25 |

The skipped tests need PyTorch, Transformers, SciPy or the speaker library. Python 3.12 was not run again for this release. 92 single changes that each disable one safeguard were applied in a temporary copy, and every one failed at least one test.

### T4 trial before the change

The 0.4.1 image ran four recordings one after the other, with the recognizer kept in GPU memory. This was a measurement script, not the worker.

| | Normal run of 0.4.1 | Recognizer kept loaded |
|---|---:|---:|
| Hindi-English clip | 114 s | 52 s, second time 44 s |
| English call | 130 s | 66 s |
| Kannada read speech | 177 s | 65 s |
| Loading the recognizer | in every run | once, 49 s |

Text, word times and speakers were identical in all four. The normal run of the Kannada clip was slow because it was the first after a start of the instance.

| GPU memory | GiB |
|---|---:|
| Free before loading | 14.5 |
| Free with the recognizer loaded, before and after every recording | 3.8 |
| Largest use by word timing | 1.9 |
| Largest use by the speaker model | 0.4 |
| Free after closing | 14.4 |

### First T4 run of the worker

The operator built the 0.4.2 image on the g4dn.xlarge. The worker processed three short test recordings, each with two voices, with `configs/clinic.yaml`. This was before the two corrections below.

| | English | Hindi | Kannada |
|---|---:|---:|---:|
| Length | 49 s | 40 s | 46 s |
| Total time | 36 s | 40 s | 48 s |
| Recognition, word timing, speakers | 15, 9, 10 s | 14, 17, 8 s | 17, 20, 8 s |
| Words with a time | 111 of 114 | 89 of 96 | 74 of 75 |
| Of these, weak | 6 | 33 | 19 |
| Words with a speaker | 111 of 114 | 89 of 96 | 74 of 75 |
| Voices | 2 | 2 | 2 |
| Lowest free GPU memory | 2.8 GiB | 2.0 GiB | 2.0 GiB |

The recognizer was loaded once, in 49 seconds. 3.8 GiB of GPU memory were free before and after every recording. There were no errors. The recordings have no reference text, so their error rates are not known.

### Two corrections after that run

- **Language tags.** Three of the six windows started with `<hi>` or `<en-in>`, and the conversation showed these tags as unknown speech.
- **Missing letters.** Five Hindi words with ॉ or ः had no time and no speaker, among them the name of a medicine.

The same three recordings then ran again on the T4, with a new image.

| Compared with the first run | English | Hindi | Kannada |
|---|---:|---:|---:|
| Text | identical | identical | identical |
| Spoken words with a time and a speaker | 111 of 113, as before | 94 of 94, before 89 | 74 of 75, as before |
| Tags in the conversation | 0, before 1 | 0, before 2 | 0, as before |
| Words that moved by more than 0.02 s | 0 | 0 | 1 |
| Speakers that changed | 0 | 0 | 0 |

A replay on a CPU with the real models had given the same result for Hindi. There, the name of the medicine starts at 11.34 seconds, and the sound after the pause before it starts at 11.30 seconds.

**A side effect, now corrected.** The word that moved in the Kannada recording is the English word "Ferrous". The Kannada model knows eight Latin letters, among them four of the seven in this word, so the first version of the rule gave the word to the Kannada model. Now only letters of the model's own script may be missing. The rule was compared with that of 0.4.1 for every word of seven recordings, using the vocabularies of the three models. Only the Hindi words with ॉ or ः are treated differently. The first version had also changed two English words in an earlier Kannada recording.

A third T4 run with this correction gave the expected result. No word of the English and Kannada recordings moved compared with the first run, no speaker changed, and all 94 words of the Hindi recording kept their time and speaker.

### Stability run on the T4

The final code processed three recordings in turn, 50 jobs in total, in 51 minutes.

| | Hindi-English clip | English call | Kannada read speech |
|---|---:|---:|---:|
| Jobs | 17 | 17 | 16 |
| Different results | 1 | 1 | 1 |
| Words, times and speakers equal to 0.4.1 | yes | yes | yes |
| Median time | 46.5 s | 68.5 s | 63.1 s |
| Shortest and longest | 45.6 and 54.7 s | 67.8 and 69.9 s | 62.4 and 79.1 s |

The recognizer was loaded once, in 52 seconds. There was no error and no second attempt.

| Free memory | After the first job | After the last job | Lowest |
|---|---:|---:|---:|
| GPU | 3.8 GiB | 3.8 GiB | 1.8 GiB |
| Host | 11.2 GiB | 11.3 GiB | 8.8 GiB |

Four special cases ran before it.

- **Killed process.** The engine was killed after 4 of 8 windows of the English call. A new engine started by itself and reused the 4 windows. The result is equal to 0.4.1.
- **Stop and start.** The worker was stopped during the Kannada recording. The job went back to the queue, and the next worker reused 2 of 5 windows. The result is equal to 0.4.1.
- **Cancel.** A running job ended as `cancelled`.
- **15 minutes.** The English call, five times in a row, took 271 seconds. Recognition took 229 of them, speech detection 15, word timing 15 and speakers 11. 1,812 of 1,829 words have a speaker, and there are two voices. At least 2.3 GiB of GPU memory and 9.4 GiB of host memory stayed free.

### Local checks of the worker

- **Same results.** The built-in recognizer with a miniature model processed four jobs, made of two recordings and different languages. Text, windows, review flags and provenance were equal to those of normal runs. These jobs had no word timing and no speakers. The T4 trial had both.
- **Many recordings.** 300 jobs with the miniature model used one loaded model and gave exactly one result for each of three recordings. The memory of the engine went from 281 to 276 MB. A run of 50 jobs was stable too.
- **Failures.** Real processes were killed, stopped, blocked and cancelled in the middle of a recording. Finished windows were kept, no job was lost and no private audio stayed behind. Missing memory, a lost GPU and a full disk were simulated.
- **Simultaneous use.** Six processes submitted the same recording at once, and one was accepted. Eight threads took 31 jobs, each exactly once.

### Limits of this evidence

- The stability run repeats three recordings. It says nothing about the quality of the text on new recordings.
- The recording of 15 minutes repeats one call of three minutes. A real long visit was not tested.
- No recording from a clinic room was available, and no reference text for the three short recordings.

## 0.4.1 · 31 December 2026

Four changes after the T4 run of 0.4.0 and an independent review. Per-test results are in the [test evidence](evidence/0.4.1-tests.txt).

| Environment (macOS arm64, CPU) | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Python 3.11.18, source, model and speaker libraries | 165 | 0 | 0 |
| Python 3.10.22, source, model libraries | 164 | 0 | 1 |
| Python 3.11.18, installed wheel, model and speaker libraries | 165 | 0 | 0 |
| Python 3.11.18, installed wheel, required dependencies only | 143 | 0 | 22 |

The skipped tests need PyTorch, Transformers, SciPy or the speaker library. Python 3.12 was not run again for this release. 30 single changes that each disable one new safeguard were applied in a temporary copy, and every one failed at least one test.

### Quiet voices

All measurements use the real Silero detector on a CPU. They show which speech reaches the recognizer, not what the recognizer makes of it.

**Readers with different volume.** Ten public Kannada sentences from FLEURS, by loud and quiet readers in turn. The table gives the share of the quiet readers' sentences that reaches the recognizer.

| Quieter than the main voice by | 0.4.0 | 0.4.1 |
|---|---:|---:|
| up to 20 dB | 97 to 98% | 97 to 98% |
| 25 dB | 66% | 98% |
| 30 dB | 27% | 98% |
| 35 dB | 0% | 98% |
| 40 dB | 0% | 94% |

**Short replies.** Real replies from five recordings, made quiet and placed alone in 20 seconds of near silence.

| Length of the reply | Number | Found at -40 dBFS | Found at -50 dBFS |
|---|---:|---:|---:|
| 0.8 to 1.6 s | 57 | 100% | 100% |
| 0.4 to 0.8 s | 26 | 96% | 96% |
| 0.25 to 0.4 s | 6 | 67% | 67% |

A first version measured the volume over 20 seconds and found only 40% and 13% of 53 such replies. The review found that weakness.

**Sounds without speech.** Nothing was found in one minute each of silence, hiss, loud noise, room noise, mains hum, breath-like bursts, knocks, footsteps and machine beeps. All of these sounds were generated.

**Recordings.** The windows did not change in the Hindi-English clip, both AI-generated visits, one public clinic visit and one dictation. In the public Kannada clip, 24.5 seconds of speech were recovered. In the two other public visits and one dictation, 0.4 to 1.1 seconds were recovered.

**Voices from outside.** Muffled speech with echo entered the recognizer at 25 and 35 dB below the main voice, and was flagged. At 45 dB below, it stayed out. The check cannot tell a quiet patient from a loud voice in the corridor.

**With the real timing and speaker models.** The given text of the public Kannada clip was replayed on the new windows, on a CPU. All 122 words got a time, and 66 of the 70 words of the quiet readers got a label of their own. In both public clinic visits with recovered speech, the speaker model hears a voice at the same moment, although it never saw the result of the check.

### T4 run

The operator built the 0.4.1 image on the g4dn.xlarge and ran three recordings offline with `configs/clinic.yaml`.

| | Kannada read speech | Hindi-English clip | English call |
|---|---:|---:|---:|
| Text compared with 0.4.0 | 80 words before, 121 of 122 now | identical | identical |
| Word error rate, before and now | 42.6%, 13.9% | 11.2%, 11.2% | no reference |
| Letter error rate, before and now | 31.8%, 2.5% | 8.1% now | no reference |
| Quiet speech recovered | 24.5 s | 0 s | 0 s |
| Words with a time | 121 of 121 | 172 of 177 | 363 of 363 |
| Of these, weak | 70 | 121 | 65 |
| Words with a speaker | 120 of 121 | 156 of 177 | 360 of 363 |
| Total time | 177 s | 114 s | 130 s |

Both Kannada rates use the scoring of 0.4.1. Of the 17 remaining word errors, 13 are spacing or one or two letters, and 4 are wrong words. No recovered sound stayed without words. The two first words of the first quiet sentence were placed too early, next to the end of the loud one. The Kannada run was the first after a start of the instance and took longer, probably because the model was read from a cold disk.

### Replay and exit status

A session made without word times and speakers, replayed with both, kept six outdated findings in 0.4.0. It now keeps none of them and reports how many it replaced. The ASR-only path returned 0 for a recording with missing text and now returns 3.

### Limits of this evidence

- No recording from a clinic room with a distant patient was available. The quiet voices in the T4 run are read speech, recorded separately from the loud ones.
- One Kannada clip has a reference text. No real Kannada conversation was tested.
- A reply shorter than 0.4 seconds that stands alone in silence can still be missed.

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

### T4 run of 0.4.0

The operator built the image on the same g4dn.xlarge and ran four recordings offline with `configs/clinic.yaml`.

| | Hindi-English clip | English call | Kannada visit, AI-generated | Kannada read speech |
|---|---:|---:|---:|---:|
| Length | 70 s | 180 s | 131 s | 106 s |
| Total time | 105 s | 127 s | 144 s | 113 s |
| Letters of another script, before and now | 0, 0 | 432, 0 | not run, 0 | not run, 0 |
| Windows with `script_limited` | 0 of 3 | 3 of 8 | 1 of 6 | 0 of 5 |
| Words with a time | 172 of 177 | 363 of 363 | 233 of 234 | 80 of 80 |
| Of these, weak | 121 | 65 | 155 | 35 |
| Words with a speaker | 156 of 177 | 360 of 363 | 231 of 234 | 79 of 80 |
| Voices | 2 | 2 | 3, but two people speak | 3 |

- **Hindi-English.** The text is identical to 0.3.1, so the word error rate stays at 11.2%. No word changed speaker compared with the preview that the user had checked. GPU memory peaked at 11.0 GiB.
- **English.** The user listened to the call and found the speakers correct. There is no reference text, so there is no word error rate.
- **Kannada read speech.** 42 of 122 words are missing. The detector did not hear the male readers, who are about 30 dB quieter than the female ones in this clip. In the six sentences that were heard completely, 6 of 65 words and 9 of 510 letters are wrong, after removing invisible joining characters. Two of the six words differ only in spacing.
- **Kannada visit.** The turns follow the conversation, but the doctor has one label until 0:37 and another from 0:43. The pitch is the same in both parts. The same happened in the AI-generated Hindi visit. Five other two-person recordings gave exactly two voices.
- **Fixed cost.** About 50 seconds of every run go to checking and loading the recognizer.

### Limits of this evidence

- One Hindi-English clip and one Kannada clip have a reference text. That is too little for an accuracy claim. No real Kannada conversation was tested.
- The share of words with a time is coverage. It says nothing about how exact the times are.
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
