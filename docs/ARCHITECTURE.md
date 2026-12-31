# ParrotletX | Speech pipeline for Conversation Harness

**Architecture v0.9 • 31 December 2026 • Implementation 0.4.2**

The output is a transcript that a reviewer can play back by speaker turn and, where the audio supports it, by word. Parrotlet supplies the text. Separate components locate the words in the recording and estimate who spoke them. A speaker label identifies a voice within one recording. Doctor and patient roles stay unknown until separately verified.

**Decision.** Organize the package by capability. Audio, voice activity detection (VAD), ASR, alignment, diarization and speaker assignment each have a small public interface. General-purpose algorithms live alongside the feature that uses them. A change to a model should leave unrelated stages and the session format intact.

**Scope.** The runner provides local provisioning, verified model loading, transcription or frozen replay, timing, speaker attribution, evaluation and private review. The [validation record](VALIDATION.md) distinguishes exercised paths from target-machine gates. Preserve prior deployments and their data.

## 1. How the pieces fit

```mermaid
flowchart TD
    A["Recording"] --> W["16 kHz mono WAV on original clock"]
    W --> V["Silero VAD on CPU"]
    V --> C["Merge speech into bounded windows"]
    C --> B["Batch scheduler"]
    B --> P["Parrotlet ASR"]
    P --> T["Verbatim text and source offsets"]
    T --> R["Language and vocabulary checks"]
    R --> F["Forced word alignment"]
    W -->|Original audio slices| F
    W --> D["pyannote on full recording"]
    D --> E["Exclusive speaker turns"]
    D --> O["Regular turns and overlaps"]
    E --> J["Assign speakers to timed words"]
    O --> J
    F --> J
    J --> U["Group words into speaker turns"]
    U --> S["Reviewable session"]
    T --> S
```

The branches share a clock. On the T4, schedule GPU work in sequence. Diarization can be rerun independently of ASR. An alignment change leaves the speaker timeline intact.

**Why join at the word level?** The first 25.45 seconds of the supplied `sambhu1` transcript contain a question, a response and another question. A single label on that chunk would obscure the exchange. Align each word against the WAV, then intersect its time interval with the speaker turns. Keep the original chunk for audit and playback.

## 2. ParrotletX package and public API

For repeated recognition, [load_model](ASR_API.md) returns a persistent object with `transcribe` and `detect_language`. The ASR API and isolated workers share the same window planning, decoder and keyed batching. Close the object before using `run_pipeline(..., transcription=result)` to continue with verified audio and frozen text. The high-level interface lives in the `asr` package so it can coexist with separate providers.

The Python package lives in `src/parrotletx/`. The command line calls the same runner as `run_pipeline`. Individual stage functions are also available. The full runner starts one child per stage and keeps a temporary copy of the canonical waveform inside the private run directory.

| Module | Responsibility | Extension point |
|---|---|---|
| `__init__.py` and `__main__.py` | Export the API, parse options and dispatch commands | Add CLI actions without putting inference in the CLI |
| `schema.py` | Define sample intervals, chunks, words, turns and provider protocols | Add optional fields while preserving consumers |
| `audio.py` | Decode local audio once with FFmpeg | Accept a new audio source with the same sample clock |
| `vads/silero.py` and `vads/windows.py` | Detect speech, look again for quiet voices and merge bounded windows on the original timeline | Swap detectors independently of window planning |
| `asr/api.py` and `asr/language.py` | Public model loader, lifecycle, timed segments and optional CPU language estimates | Keep detector evidence separate from ASR and alignment |
| `asr/native.py`, `asr/parrotlet.py`, `batching.py` | Native tensor generation, caller-owned single-model wrapper and ID-preserving scheduling | Add a provider with a declared batch limit |
| `asr/scripts.py` | Letters that each language may use and the decoder filter that enforces them | Add a language with its Unicode ranges |
| `alignment/router.py`, `alignment/multilingual.py` | Choose a primary vocabulary and retry eligible gaps within validated boundaries | Add a compatible mixed-script provider |
| `pipeline.py`, `workers.py`, `storage.py` | Stage isolation, private files, keyed checkpoints, per-run lock and measured retries | Extend the stage graph with independent outputs |
| `jobs.py`, `service.py` | Private queue on disk, and the worker that keeps the recognizer loaded | Add another way to submit jobs, such as a web service, on top of the queue |
| `errors.py`, `resources.py`, `provenance.py` | Safe messages and failure reasons, independent memory and GPU checks, and the origin of the transcript | Add a reason code, a capacity check or a source format |
| `providers.py`, `models.py`, `config.py` | Configuration checks, approved factories, revision and file verification | Register versioned local providers |
| `session.py`, `evaluation.py` | Versioned session export, readable conversation, reference scoring and paired comparison | Add evaluation slices or downstream exporters |
| `alignment/wav2vec2.py` and `alignment/ctc.py` | Generate acoustic scores, find a constrained token path and compute word intervals | Replace the model or supply an entirely different aligner |
| `diarization/pyannote.py`, `diarization/nemotron.py` | Convert whole-recording turns to sample intervals. The second one loads its library from a separate directory | Supply any provider returning a compatible timeline |
| `attribution.py` | Measure per-speaker overlap, union duplicated ranges and mark uncertainty | Change attribution thresholds without rerunning inference |
| `transcribe.py` | Run transcription, load saved chunks, validate timed words and group speaker turns | Add progress callbacks |

### The normal and replay paths

| Step | New recording | Replay existing Parrotlet results |
|---|---|---|
| Input | `load_audio(path)` | `load_audio(path)` and `load_chunks(json_path, len(audio))` |
| Speech and ASR | `transcribe(audio, vad, asr, batch_size=1)` | Reuse the supplied chunk bounds and text |
| Word timing | `align(audio, chunks, aligner)` | Same call with frozen text |
| Speakers | `diarizer.diarize(audio)` | Compute once or reuse a verified timeline |
| Assignment | `assign_word_speakers(words, timeline)` | Same operation |
| Display | `group_turns(assigned)` | Same operation |

A typical change is to add a second diarizer. Implement `diarize(audio)`, return `Timeline` records and pass the new provider into the speaker stage. Audio preprocessing, transcription, alignment and the attribution rules remain unchanged. A non-CTC aligner can implement `align(clip, chunk)` directly and bypass the character vocabulary router.

### Provider contracts

The low-level functions in the table above operate on caller-owned models. The preferred entry point for the T4 is `run_pipeline` with [the deployment profile](../configs/t4.yaml). The profile also controls model-specific input checks and worker timeouts.

| Contract | Inputs | Output |
|---|---|---|
| `VAD.detect` | Complete audio | Ordered speech intervals |
| `merge_chunks` | Speech intervals, audio length, window limits | Ordered windows with source bounds |
| `ASR.transcribe_batch` | One or more windows with IDs | Raw text keyed by window ID, or an exception |
| `Aligner.align` | Audio slice and source chunk with absolute bounds | Source-linked words and timing status |
| `Diarizer.diarize` | Complete audio, optional provider setting for known speaker count | Regular turns and optional exclusive turns |
| `assign_word_speakers` | Timed words and speaker timelines | Word records with speaker evidence, overlap and uncertainty |

### Deployment and isolation

The runner resolves the built-in providers from `providers.DEFAULTS`. Register trusted, versioned custom factories through the Python API. Credentials and model paths stay out of recorded settings. Child processes verify their own model files, run locally and exit before the next GPU stage. Aligners are loaded by language within a single worker, with an additional pass for bounded gaps when necessary.

The executable defaults live in [configs/t4.yaml](../configs/t4.yaml). Explicit CLI options override those values. Relative paths inside YAML resolve from its directory. The [model lock](../src/parrotletx/models.lock.json) and [runtime lock](../deploy/runtime.lock) are versioned independently. Review the applicable usage terms and provision models before starting the offline runner.

## 3. Speech detection and transcription

1. Decode once to a canonical mono waveform at 16,000 samples per second. Use integer half-open intervals `[start_sample, end_sample)` throughout. Derive seconds for playback. Preserve the source duration including leading and trailing silence.
2. Detect speech with Silero on CPU. Pad speech edges, union overlapping padding and merge nearby spans into contiguous slices of the original WAV. Retain internal pauses. Skip long silent gaps between windows. For a silent file return `no_speech` and no fabricated text.
3. Prefer a pause near 25 seconds. If speech continues, choose a low-energy boundary before the 28-second cap, flag the forced cut and check boundary words. Count padding in the cap. Keep unique ownership of source audio at adjoining cuts. Reject oversize windows before inference. [Eka Care documents a 30-second limit and silent truncation](https://huggingface.co/ekacare/parrotlet-a-2.5-pro).
4. Preserve the working BF16 decoder settings from the EC2 tests. FP16 produced non-finite logits and empty output on both supplied debug clips. Under the default `strict` policy, fail the ASR stage on empty active windows, generation limits or non-finite scores. Resume at the first window without a saved result.
5. Start at batch size one. The [published inference example](https://huggingface.co/ekacare/parrotlet-a-2.5-pro) accepts one waveform. A scheduler can group jobs, but real GPU batching requires a tested tensor path with correct padding, masks, per-item stop conditions and ordering. Only then test two windows together. If memory is insufficient, split the batch and record the retry. Report sequential calls as sequential.

### Quiet voices

A detector adapts to the loudest voice. In a test with two readers, a voice 30 dB below the other lost 73% of its speech before recognition, although the detector found the same voice when it stood alone. Lost speech leaves no trace in the transcript, which makes it the worst failure for a scribe.

`quiet_speech` checks only the audio that no window covers. That audio would never reach the recognizer.

1. Take every stretch of at least one second between the windows, and at both ends.
2. Cut it into pieces of 3 seconds that overlap by half. In a longer piece, the silence around a one-word reply would set the volume.
3. Skip a piece below -65 dBFS, or more than 40 dB below the main voice. A person in the room is usually louder than that. A voice from a corridor often is not.
4. Raise a copy of the piece to normal volume, by at most 40 dB, and run the detector on it.
5. Plan the windows again with the new regions. The recognizer always gets the original audio.

A recording without such a voice keeps exactly the same windows. Every recovered voice gets the review flag `quiet_speech`, its lines in the conversation read `(quiet voice)`, and its entry in `speech_regions` has `recovered: true`. The check cannot tell a quiet patient from a loud voice outside the room, so these marks matter.

A window that holds only a recovered sound is tentative. If the recognizer writes no words for it, the run continues and records `quiet_sound_without_text`. For any other window, missing text stays a failure.

### Window checkpoints and failure policy

The ASR worker writes one atomic file per finished window under `asr-windows/`. Each file holds the text, the sample interval and a digest. Its key is the ASR stage key, which covers the audio fingerprint, model lock, package and library versions, device, precision, batch size, token cap and the complete window plan. A file with another key is ignored. A file with the right key and a wrong digest stops the run. The files are removed once every window has text, because the stage file then holds the same data.

| Event | `strict` | `partial` |
|---|---|---|
| Empty text, token limit or non-finite scores | Save the other windows of the batch, then fail | Retry the window alone if it was batched, then record a failed interval |
| GPU memory exhausted with one window | Fail and keep saved windows | Same. Memory pressure is not a property of the audio |
| Wrong IDs, missing model or damaged checkpoint | Fail | Fail |
| No window has text | Fail | Fail |

The policy is not part of the key because it does not change any text. A partial run can therefore be resumed as strict. A stage result with failed windows is never reused, so every resume retries them. `load_model(...).transcribe` applies the same policy in memory and writes nothing.

### Script lock

The recognizer has no language setting. On the T4 it sometimes wrote clear English speech in Hindi or Malayalam letters, depending on where a window started. Naming the language in the prompt did not help. Half a second of silence before each window repaired half of the cases, raised word errors on a Hindi clip and dropped a medicine name, so it was rejected.

`script_lock` limits the letters instead. It uses the same `languages` list that selects the word timing models, so the two cannot disagree. The filter runs inside decoding and never edits finished text. When the first choice of the decoder was a blocked letter, the window gets the review flag `script_limited`. The flag is saved with the window and survives resume and replay. The setting and its languages are part of the recognition cache key and of `provenance.asr`.

The lock cannot repair wrong words. It also cannot tell that the wrong language was selected. A Hindi conversation with `languages: [en]` gives Hindi words in Latin letters and many flags.

## 4. Word timing for multilingual conversations

**Keep the displayed transcript unchanged.** Forced alignment asks when the supplied words were spoken. A successful alignment cannot establish that a drug name, quantity or negation was transcribed correctly.

For each window, tokenize while retaining original character ranges. Create a separate spoken-form view for alignment. Map each normalized token back to its source word. Select a compatible model from language hints, script runs and actual tokenizer coverage. A script alone cannot distinguish Hindi from Marathi, or English from Romanized Hindi.

| Speech or text | First candidate | Decision |
|---|---|---|
| English | [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) | Establish an English baseline, then check Indian accents and medical terms. |
| Hindi in Devanagari | [theainerd/Wav2Vec2-large-xlsr-hindi](https://huggingface.co/theainerd/Wav2Vec2-large-xlsr-hindi) | Check the [vocabulary](https://huggingface.co/theainerd/Wav2Vec2-large-xlsr-hindi/blob/main/vocab.json) before scoring. Latin letters and digits are absent. |
| Kannada | [amoghsgopadi/wav2vec2-large-xlsr-kn](https://huggingface.co/amoghsgopadi/wav2vec2-large-xlsr-kn) | Validate vocabulary, boundaries and Kannada-English switches on separate audio. |
| Hindi and English in one phrase | Bounded wav2vec2 passes, then an optional [mixed-script CTC candidate](https://huggingface.co/epoch-discovery/ep-hindi-asr) | The experimental model exposes mixed-head frame scores. Verify target tokenization and boundaries before enabling it. Keep Parrotlet as the sole source of text. |
| Marathi, Telugu or other unvalidated combinations | Explicit unconfigured route | Preserve text and chunk bounds. Add a provider only after language-specific evaluation. |

The candidates are acoustic models for experiments. Their ASR results do not establish forced-alignment accuracy.

### Workflow from the waveform to word intervals

1. For a supported slice, obtain frame-level CTC log probabilities from the acoustic model. Verify its vocabulary, blank ID, word boundaries, frame stride and time offset. Run a monotonic CTC path search constrained to the supplied tokens, respecting blanks and repeated labels. See the [PyTorch explanation of CTC alignment](https://docs.pytorch.org/audio/stable/tutorials/ctc_forced_alignment_api_tutorial.html) for the algorithm. Keep the solver replaceable.
2. Collapse aligned token frames into source words. Convert frame bounds to slice samples using the provider's actual time mapping, clip to real unpadded audio and add the slice's source offset exactly once. Record the provider and score type. Scores require calibration per model.
3. For a mixed window, first check whether a single approved model can score the whole spoken form. Otherwise use a constrained search that permits explicit unscored regions for unsupported runs. Require reliable, ordered neighboring anchors before retrying a bounded gap with a second model. Never align separately extracted text sequences over the entire same clip and interleave their results.
4. If the solver lacks gap support, the anchors are weak, or two alternatives conflict, leave affected words untimed. Retain raw order and chunk playback. Reject paths that leave the window, run backward or require unsupported tokens. Do not distribute time evenly across words.

### Strict and extended timing

| Case | `word_times: strict` (default) | `word_times: extended` |
|---|---|---|
| A letter scores below `min_token_score` | Untimed, `low_evidence` | Timed, `weak_timing: true` and a review flag |
| English words at the start or end of a window | Untimed | Retried between the window edge and the nearest timed word |
| English words next to a number or marker | Untimed | Retried. The number or marker stays untimed |
| A Hindi word with a letter that the model lacks, such as ॉ, ऑ or ः | Untimed | Timed by its other letters if at least half are known. Always `weak_timing: true`. An English word never counts as such a word for the Hindi or Kannada model |
| A lone punctuation mark | `unsupported_script` with a flag | `punctuation` without a flag |

A weak time is an acoustic result, never an interpolation. On one Hindi-English clip, small changes to the audio moved 18 of 119 Hindi words by more than 0.15 seconds. Of these, 17 were marked weak, and 1 of the 45 unmarked words moved. Treat a weak time as a place to listen, and check the speaker of such a word when it matters.

### Regression cases from the two recordings

| Case | Expected behavior |
|---|---|
| `sambhu1`, first source chunk | Allow multiple speakers inside the chunk. Check turn changes against the WAV. |
| `sambhu2`, second chunk | Keep both `<is>` markers in raw text. Flag each occurrence and exclude it from speech alignment pending review. |
| A window that starts with a language tag, such as `<hi>` or `<en-in>` | Keep the tag in the raw text and in `words` with the status `marker`. Show it in no conversation line. Flag it only if it stands in another place or names a language that was not selected. Treat a window with nothing but a tag as missing text. |
| `sambhu2`, transition into `Vitamin B3` | Keep the source token intact. Leave a token containing digits untimed until a validated spoken-form adapter is available. |
| `Montek LC` and `Montac LC` in different recordings | Retain each spelling. A similar sound does not justify merging medication names. |

## 5. Speaker diarization and assignment

Run [pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) once over the full canonical WAV, including pauses. Preserve its regular timeline for overlapping voices and its exclusive timeline for a primary speaker candidate. Start with automatic speaker count. Compare a fixed count only when the recording has a verified count. Labels reset per recording.

For a timed word, intersect its interval with each speaker's turns on the exclusive timeline. Sum the union of those intersections per speaker and divide by the word's duration. Record the best coverage and its margin over the runner-up. Check the regular timeline for simultaneous voices. If only regular turns are available, use those intersections and preserve competing candidates.

- Accept a unique winner only when coverage and margin meet thresholds calibrated on labeled audio. For ambiguous overlaps, ties, missing timing or insufficient evidence, retain `speaker_id: null` and a reason. Never force a nearest speaker across silence.
- Keep an overlap flag even when a primary speaker is available. A single ASR text stream can omit simultaneous speech. Speaker labels cannot recover omitted words.
- Create display turns at speaker changes, substantial pauses and unresolved regions. Join adjacent same-speaker material across ASR chunk boundaries when the timing supports it. Preserve source word IDs and never propagate a speaker through an ambiguous run.
- Record which voice had most of an unassigned word. The readable conversation uses it so that a short reply never disappears in the other person's line.
- Keep `role: unknown` independent of `SPEAKER_00` and `SPEAKER_01`. Role verification and clinical note generation belong downstream.

### Speaker models

| | `pyannote` (default) | `nemotron` |
|---|---|---|
| Model | Community-1 | Nemotron 3 Diarization |
| Known number of speakers | `num_speakers` | Not supported |
| Primary speaker timeline | Yes | No. Overlapping turns stay ambiguous |
| Library | Main environment | Separate directory, speaker worker only |
| Short patient replies found on one real clip | 0 of 12 | At least 9 of 12 |

Community-1 learns a voice only from parts of the recording in which one person speaks alone for about two seconds. Patients often answer with one word, so their voice was never learned. Lower limits and a fixed count of two found at most 5 of the 12 replies.

### Readable conversation

`conversation` in the session and `conversation.txt` join words into lines without choosing a speaker for any word. A word without a speaker stays inside a line only when the same speaker is known on both sides within five seconds and no other voice has more of that word. The text shows it as `[? word]` when another voice was present or the speaker paused around it. Numbers never have a time, so without this rule every dose would carry a mark that looks like doubt about the number. Every other word without a speaker gets an `UNKNOWN` line. Lines never cross a failed interval. A language tag of the recognizer is in no line, because nobody said it. `words` and `utterances` keep their earlier meaning and contain every tag.

## 6. Session format and replay

Keep `conversation-harness/0.1` sessions intact as baselines. Use `conversation-harness/0.2` for new results. Permit gaps between VAD windows and keep recording duration independent of the final speech boundary. Validate the audio length, window bounds, source text references and monotonicity separately. A gap needs no fake silence chunk. Declared source duration has a one-millisecond rounding tolerance. Sample counts and redundant timing representations must agree on the canonical clock.

| Field | Required meaning |
|---|---|
| `audio`, `provenance` | Recording fingerprint, duration, sample rate, run ID, model revisions and settings |
| `speech_regions`, `chunks` | Detected speech, source bounds, ASR text, window ID and status |
| `transcript` | Verbatim source text in chronological order with a documented join rule |
| `words` | Word ID, chunk ID, original text range, text, nullable sample bounds, alignment status, score metadata, speaker evidence and overlap |
| `speaker_turns`, `exclusive_turns` | Raw provider intervals and session-local speaker labels |
| `utterances` | Ordered word references, speaker label if known, role and playback bounds when supported |
| `conversation` | Lines for reading. `uncertain_word_ids` lists the words that another voice may have said. The `speaker_id` of a word is never changed by its line. Empty when no word has a speaker |
| `words[].weak_timing`, `summary.weak_timing` | The time rests on weak acoustic evidence. Always false or zero with strict timing |
| `provenance.speaker_runtime` | Library version of a speaker model with its own directory. Empty for the default |
| `failed_intervals`, `finalization_blocked` | Window ID, sample and second bounds and reason for each interval without text. Any entry sets `status` to `incomplete` and blocks finalization. `false` is not an approval |
| `provenance.asr`, `provenance.settings_not_applied` | How the text was recognized, carried through replays, and the settings that did not apply. `origin` is `unrecorded` when the source never stored it |
| `review_flags`, `clinician_review_required` | Traceable timing, speaker and transcript issues. Keep review required. |
| `provenance.replaced_review_flags` | In a replay, how many earlier findings were worked out again, by issue |
| `speech_regions[].recovered`, `conversation[].quiet_voice`, `summary.quiet_voice_seconds` | Speech that was found only after amplification |

Illustrative unresolved word record, showing how the UI can fall back to chunk playback. The field values illustrate the contract.

```json
{
  "chunk_id": "c003",
  "word_id": "c003-w002",
  "text": "B3",
  "char_range": [8, 10],
  "start_sample": null,
  "end_sample": null,
  "alignment_status": "unsupported_script",
  "speaker_id": null,
  "speaker_reason": "untimed",
  "overlap": null,
  "role": "unknown"
}
```

A replay keeps findings about the text, such as `forced_cut`, `script_limited`, `quiet_speech` and failed windows, because the text is the same. It drops earlier findings about word times and speakers and reports its own. The source session still holds the old ones. A remark by a person has more fields than an automatic finding and always stays.

The fields from 0.3.1 and later are additive. Sources without them are read as before. Utterances never join across a failed interval. Consumers must treat `incomplete` as unfinished even when they display its text.

Use zero-based, end-exclusive Unicode code point offsets within the original chunk. Keep raw text, alignment, diarization and joined results as separate versioned artifacts. Key each stage by the input fingerprints, configuration and model revision. Changing a diarizer invalidates speaker assignment and display turns. Changing VAD invalidates windows, ASR, timing and derived turns. The full-WAV diarization output remains reusable.

## 7. Deployment boundaries for the existing EC2 instance

| Observed in the supplied test logs | Design consequence |
|---|---|
| `g4dn.xlarge`, Tesla T4, 15 GiB GPU memory | Start with one GPU worker at a time. Benchmark before resizing. |
| Parrotlet peak PyTorch allocation of 10.761 GiB | This excludes some GPU overhead. Exit the ASR worker before starting alignment, then exit alignment before diarization. Load only one alignment model at a time. |
| Root volume 94% used with 5.9 GiB free | Estimate image layers, model files, temporary download space and outputs before installation. Provision a separate volume or expand storage if needed. Preserve existing deployments. |
| BF16 decoder produced text, FP16 failed | Keep the observed working decoder as the control. Log processing time, load time and total wall time separately. |

Use separate environments for conflicting package versions, with shared data only through the stage contracts. The Nemotron speaker worker is the first case. Its library directory is added to the import path inside that worker only. Provision an independent cache and pin model revisions. For Community-1, accept the model's access conditions and use a scoped read token during provisioning. Verify each provider and its weights against intended use. Review remote model code before execution. Run inference locally with networking disabled once dependencies are available. Keep audio and transcripts out of operational logs.

### Worker and queue

`parrotletx worker` keeps the recognizer in GPU memory between recordings. Word times and speakers still run in processes of their own, one after the other. On the T4 they fit next to the recognizer.

```mermaid
flowchart LR
    S["submit"] --> Q["Queue directory"]
    Q --> E["Engine: speech detection and recognizer"]
    E --> A["Word times, own process"]
    A --> D["Speakers, own process"]
    D --> R["Run directory of the job"]
    V["Supervisor"] -->|starts, watches, replaces| E
```

**One pipeline.** The engine calls `run_pipeline` with the loaded model. Stage files, cache keys, window checkpoints and the session are the same as in a normal run. A job can even be continued by `parrotletx run --resume`.

**The queue is a directory.** A job is one file, and its folder is its state. A rename changes the state and either happens or does not. Submissions take a short lock, so that two simultaneous ones cannot both pass the duplicate check. Only one worker can own a queue.

**Nothing carries over.** Every job has its own run directory. The allowed letters are set again for every recording. Before word timing starts, the engine returns its unused GPU memory.

**The supervisor never touches the GPU.** It starts the engine, watches it and settles the jobs of an engine that is gone.

| Kind of error | Examples | What happens |
|---|---|---|
| `invalid_input` | Damaged, missing or changed recording | The job fails. The next one starts |
| `no_text` | Empty text or token limit under `strict` | The job fails. The next one starts |
| `model_files` | A timing model is missing or damaged | The job fails before recognition if the file is missing |
| `configuration` | A library is missing | The job fails |
| `out_of_memory`, `gpu_error` | CUDA errors | New engine, second attempt with the saved windows |
| `disk_full` | No space left while a result is written | New engine, second attempt if there is space again |
| `crashed`, `timeout` | Killed process, no progress for longer than `worker_timeout` | New engine, second attempt with the saved windows |
| `internal` | Anything unknown | The job fails and gets a new engine after it |

A job that fails twice in this way is given up. The supervisor stops in three cases, and the waiting jobs stay in the queue. `parrotletx jobs` then shows the reason.

- Four engines in a row ended without a finished job. A broken GPU must not use up the queue.
- The model cannot be loaded at the first start.
- Less than 1 GiB of disk space is free. The engine looks before every job.

An orderly stop returns the running job to its place, and the attempt does not count. If the supervisor is killed, the engine ends by itself. The next worker continues the job. A request to cancel a running job takes effect at the next window or stage. It also holds if the job crashes or the worker stops first.

**Measurements.** Every job records the waiting time in the queue, the loading time of the model if the job had to wait for it, the time of every stage, GPU and host memory before and after, and the lowest free memory during the job. That last value includes the processes for word times and speakers.

There is no web service, no automatic unloading and no parallel use of the GPU in this version.

## 8. Evaluation plan

Start with the existing WAVs and matching Parrotlet JSON files. Verify the source duration and recording identity before replay. The supplied baseline is 92.916 seconds across four chunks for `sambhu1` and 104.724 seconds across five chunks for `sambhu2`. ASR processing alone took 25.748 and 23.506 seconds respectively. These figures exclude the proposed alignment and speaker stages.

| Test | Change | What it isolates |
|---|---|---|
| A. Replay | Freeze existing Parrotlet text. Add alignment, full-WAV diarization and assignment. | Timing coverage and speaker errors without transcription changes |
| B. VAD | Run Parrotlet again with Silero and batch size one. Compare against the original cut strategy using identical decoding settings. | Missed short replies, boundary losses, silence hallucinations and WER change |
| C. Batching | Keep B's exact windows and decoding settings. Compare a verified batch of two with one. | Text parity, throughput, peak memory, retries and order preservation |
| D. Provider swap | Hold text and speaker turns fixed. Change one alignment route. Then hold word times fixed and change only diarization. | Which provider causes timing or attribution errors |

Prepare a human-checked transcript, speaker intervals and a sample of manually timed words, including overlaps, short replies, medicine names, numbers and negation. Add silence-only, noisy, long uninterrupted speech and Kannada-English recordings. Use separate development and held-out calls. Two recordings can expose integration errors but cannot establish general accuracy.

**Release checks**

- **Text** — Report strict and consistently normalized word error rate (WER), character error rate by language, insertions during silence, missed speech and exact errors on critical terms. Verify that changing alignment or diarization preserves raw text.
- **Timing** — Report the fraction of lexical words with defensible times and median and 95th-percentile absolute start/end errors on matched reference words. Count unresolved words explicitly, including mixed-script terms.
- **Speakers** — Match anonymous speaker labels to reference speakers per recording. Report diarization error rate with the overlap and boundary tolerance rules documented, word-speaker accuracy, unknown rate and performance around turns.
- **Runtime** — Capture per-stage cold and warm time, end-to-end real-time factor, GPU peak, host RAM and disk. Compare the full pipeline separately from ASR alone.
- **Decision** — Keep batch size one until the faster path passes the same-window comparison. Require zero observed WER increase on the agreed held-out set for the stated goal, check paired uncertainty and review new critical errors separately. Treat results as evidence for that set only. VAD may suppress false speech and can also clip quiet replies.

**Next integration milestone** — Complete the speaker branch of test A on an authorized host. The review view should play the original audio at each resolved word, show session-local speaker turns, highlight uncertainty and retain the source text. Then use tests B and C to decide whether VAD and batching improve this particular deployment.
