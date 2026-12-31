# ParrotletX

**Offline speech pipeline for Conversation Harness · 0.4.2 · Release candidate**

Turn a consultation recording into a reviewable session. Start from audio or replay saved ASR chunks against the original recording. Text is preserved when word timing or speaker identity cannot be resolved. Every session requires clinician review. Clinical notes and speaker roles are outside this package.

**Release status** — The CLI, Python API, local models, stage runner, evaluation tools and offline review page are implemented. 0.4.1 ran on the target T4 with the clinic profile in Hindi-English, English and Kannada. The worker of 0.4.2 processed 50 recordings in a row there, with one model load, without an error and with the same results as 0.4.1. A recording from a clinic room and a real Kannada conversation are still missing. See the [measured performance](#performance) and the full [validation record](docs/VALIDATION.md) before interpreting timestamps or deploying.

## Performance

Measured with 0.4.2 on one NVIDIA Tesla T4 (AWS `g4dn.xlarge`). Everything ran offline with `configs/clinic.yaml`, and the worker kept the recognizer loaded.

| Recording | Length | Processing time | Words with a speaker | Word error rate | Letter error rate |
|---|---:|---:|---:|---:|---:|
| Hindi-English clip | 70 s | 47 s | 156 of 176 | 11.2% | 8.1% |
| Kannada, read sentences | 106 s | 63 s | 120 of 121 | 13.9% | 2.5% |
| English call | 180 s | 69 s | 360 of 363 | – | – |
| Short visit in English | 49 s | 35 s | 111 of 113 | – | – |
| Short visit in Hindi | 40 s | 39 s | 94 of 94 | – | – |
| Short visit in Kannada | 46 s | 48 s | 74 of 75 | – | – |
| English call, five times in a row | 15 min | 271 s | 1,812 of 1,829 | – | – |

A dash means that no reference text exists. The first three times are medians of 16 or 17 runs. The others are single runs.

| Resource | Measured |
|---|---|
| Loading the recognizer | 49 to 64 s, once per start of the worker |
| Recognition | 0.25 to 0.37 s per second of audio, fastest for English |
| Word timing and speakers | 18 to 38 s per recording |
| GPU memory | At most 10.9 GiB for recognition. At least 1.8 of 15 GiB stayed free in the later stages |
| Host memory | At least 8.8 of 16 GiB stayed free |
| 50 recordings in a row | No error, the same result for the same recording every time, no growth in memory |
| Killed process | A new one started by itself and continued with the saved windows |

**How to read these numbers**

- The error rates come from two recordings with 314 words of reference text. They are a first sign, not an accuracy claim. All medicine names in the Hindi-English clip were recognized correctly.
- The speaker column counts words that received a label. It does not say that every label is right. A listener confirmed the speakers of the English call. In two AI-generated visits, one person received two labels.
- No recording from a clinic room has been measured yet.

## Transcribe with one model load

With FFmpeg, the recognition dependencies and your existing Parrotlet checkpoint, run the following Python code. No speaker or alignment weights are needed for this call.

```python
import parrotletx as px

with px.load_model("~/parrotlet/model") as model:
    result = model.transcribe("~/parrotlet/sambhu1.wav")
    second = model.transcribe("~/parrotlet/sambhu2.wav")

print(result["status"], len(result["segments"]))
```

After building the 0.4.2 image on EC2, `bash deploy/ec2.sh asr sambhu1 sambhu2` exercises the same interface using only the existing ASR weights and WAVs.

The full text is in `result["text"]`. Read [the Python API guide](docs/ASR_API.md) for installation, model IDs, batching, optional language detection and passing a result directly into `run_pipeline`. See [the runnable example](examples/reuse_model.py) for timing two recordings without printing transcripts.

## Start here

1. Open the extracted repository root in Codex Desktop. Review [AGENTS.md](AGENTS.md) and [the handoff](docs/CODEX_HANDOFF.md).
2. Run the CPU suite below on Linux or macOS. Python 3.11 is the deployment target. Use a virtual environment and install FFmpeg first.
3. For the EC2 pilot follow [AWS deployment](docs/AWS_DEPLOYMENT.md). Start with the two frozen transcripts. Keep the existing server installation intact.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]' scipy
python -m unittest discover -s tests -v
parrotletx doctor --device cpu
```

Core tests skip optional model libraries when unavailable. The [model-enabled tests](docs/TESTING.md) include actual neural-network inference on small tensors. The checked-in [runtime lock](deploy/runtime.lock) is for a Linux x86-64 GPU image. Do not install that lock on a Mac.

### Replay with only the core package

Use a private local WAV and matching ASR chunk JSON. These commands exercise session construction and review without loading large models. They deliberately leave word time and speaker labels empty.

```bash
parrotletx inspect ~/parrotlet/sambhu1.wav ~/parrotlet/sambhu1.json
parrotletx run ~/parrotlet/sambhu1.wav --chunks ~/parrotlet/sambhu1.json \
  --device cpu --no-align --no-diarize --out runs/replay-local
parrotletx check-run runs/replay-local
```

Open [review/index.html](review/index.html) in a local browser. Choose the generated `session.json` and the original audio. The browser checks file identity before playback. Timed words play with 350 ms of context. Untimed words play the source chunk. The viewer reads files locally and makes no service calls.

### Full inference with provisioned models

In the model environment, verify the locked snapshots first. See [model specifications](docs/MODEL_SPECIFICATIONS.md) for the asset layout. Place options with multiple values after the input file.

```bash
parrotletx verify --models ./models --asr-dir ~/parrotlet/model parrotlet hi en pyannote
parrotletx run ~/parrotlet/sambhu1.wav --config configs/t4.yaml \
  --asr-dir ~/parrotlet/model --out runs/first
```

Each recognized window is saved as soon as it finishes. If a run stops, repeat the command with `--resume` to continue at the first missing window. By default, a window without usable text stops the run. For a recording that must be reviewed despite a gap, use `--failure-policy partial`. See [failed windows](#failed-windows).

Use `--chunks FILE` to skip recognition, `--no-diarize` for alignment alone and `--resume` on the same directory for compatible completed stages. `--vad energy` reproduces the historical segmentation control. Use batch size one for the baseline. Run one GPU job at a time.

### Choose the language of the recording

[configs/clinic.yaml](configs/clinic.yaml) is the profile for clinic recordings. [configs/t4.yaml](configs/t4.yaml) keeps the behavior of 0.3.1. Set the languages for each recording.

| Conversation | Option | Text can use |
|---|---|---|
| English | `--languages en` | Latin letters |
| Hindi, or Hindi and English | `--languages hi en` | Devanagari and Latin letters |
| Kannada, or Kannada and English | `--languages kn en` | Kannada and Latin letters |

```bash
parrotletx run recording.wav --config configs/clinic.yaml --languages hi en \
  --asr-dir ~/parrotlet/model --out runs/visit-1
```

The profile turns on four options. Each also works alone.

| Option | Effect | Default |
|---|---|---|
| `--script-lock` | The recognizer can only write the letters in the table above. Without it, clear English speech sometimes came out in Hindi or Malayalam letters. A window that wanted other letters gets the review flag `script_limited` | Off |
| `--word-times extended` | Keeps the time of a word with weak evidence and marks it `weak_timing`. Also times English words at the start or end of a window and next to numbers, and Hindi words with a letter that the timing model lacks, such as डॉक्टर. Numbers stay untimed | `strict` |
| `--quiet-speech` | Looks again for a voice that is much quieter than the main one, such as a patient far from the microphone. Such lines read `(quiet voice)` in the conversation and get the review flag `quiet_speech`. A voice from a corridor can appear in the same way | Off |
| `--diarization nemotron` | Speaker model that follows short replies better. It counts the speakers itself and needs [a separate library directory](docs/MODEL_SPECIFICATIONS.md#nemotron-speaker-model) | `pyannote` |

Keep `en` in the list for Hindi and Kannada, because medicine names are usually written in English. The lock knows only these three languages. For a Marathi or Telugu recording, leave it off.

### Process recordings one after another

Checking and loading the recognizer takes about 50 seconds on the T4. A worker does this once and then waits for recordings. Every recording can have its own languages.

```bash
parrotletx worker --queue ~/queue --runs ~/runs --config configs/clinic.yaml --asr-dir ~/parrotlet/model
```

Add recordings from another terminal, at any time.

```bash
parrotletx submit visit1.wav --queue ~/queue --languages hi en
parrotletx jobs --queue ~/queue
parrotletx cancel visit1-1a2b3c4d5e6f7a8b --queue ~/queue
```

The result of a job is in `~/runs/<job>`, with the same files as a normal run.

| State | Meaning |
|---|---|
| `queued` | Waiting |
| `processing` | The worker is busy with it |
| `review_required` | Finished |
| `incomplete` | Finished, but some speech has no text |
| `failed` | Stopped by an error, which `jobs` shows |
| `cancelled` | Cancelled by the operator |

The same recording with the same languages is accepted once, also under another file name. Use `--again` for a separate run. A failed, incomplete or cancelled recording can be submitted again and keeps its finished windows. A job ID contains the file name, so keep patient names out of file names. On EC2 use the [helper](docs/AWS_DEPLOYMENT.md#6-keep-the-model-loaded).

### Full pipeline in Python

```python
from parrotletx import Settings, run_pipeline

if __name__ == "__main__":
    cfg = Settings.load("configs/t4.yaml", asr_dir="~/parrotlet/model")
    result = run_pipeline("recording.wav", "runs/new", cfg)
    print(result["summary"])
```

The main guard is required for spawned workers. The package also exposes individual stages for callers that already manage model instances. [Architecture](docs/ARCHITECTURE.md) describes the contracts. [Tests](tests/test_pipeline.py) show how to inject an alternative provider.

## Output contract

| File | How to use it |
|---|---|
| `state.json` | Consume a session only after status is `complete`. `incomplete` means that some speech has no text. The session digest is computed over canonical JSON. |
| `session.json` | Versioned transcript, words, turns, speaker evidence, review flags and model provenance |
| `transcript.txt` | UTF-8 chunk text, joined with a single space and followed by one newline. Written only for a complete run |
| `transcript.partial.txt` | Replaces `transcript.txt` in an incomplete run. Each gap is marked with its time and reason |
| `conversation.txt` | One line per speaker turn, for reading. `[? ...]` marks words inside a line that another voice may have said. It says nothing about the words themselves. `UNKNOWN` lines have no known speaker. Written when at least one word has a speaker |
| `conversation.partial.txt` | Replaces `conversation.txt` in an incomplete run and shows each gap |
| `benchmark.json` | Counts, timing, checkpoint reuse, retries and GPU peaks when available |
| `run.json`, stage JSON and `asr-windows/` | Private restart data. Treat these files as sensitive. Saved windows are removed once recognition is complete. |

Use `parrotletx check-run DIR` or `read_verified_run(DIR)` on a finished run to check the completion flag, session digest, recording identity in the manifest, session IDs, summary and text export. Keep the hidden lock file with the run. Verification checks internal consistency only.

### Failed windows

| `failure_policy` | A window has no usable text | Use |
|---|---|---|
| `strict` (default) | The run fails and finished windows are kept for `--resume` | Benchmarks and routine runs |
| `partial` | The run finishes as `incomplete`, lists the interval in `failed_intervals` and exits with status 3 | Review of a recording that cannot otherwise finish |

The reasons are `empty_transcript`, `token_limit` and `non_finite_scores`. A run with no text at all always fails. An incomplete session sets `finalization_blocked`, and `check-run` and `read_verified_run` reject it. `check-run --allow-incomplete` verifies it for review only. Resume retries the failed windows, and the run becomes complete only when every window has text. Replaying an incomplete session keeps its gaps.

### Exit status

| Status | Meaning |
|---|---|
| 0 | Every recording is complete |
| 1 | An error stopped the work |
| 2 | Invalid arguments |
| 3 | Finished, but some speech has no text |

`parrotletx run`, `parrotletx worker --drain`, the EC2 helper and `examples/reuse_model.py` use the same values.

Use one private directory per recording and experiment. Concurrent writes to the same directory are rejected. A failed job can be retried with `--resume`. A cached stage is excluded from fresh speed claims. Never publish a run directory.

## Engineering guide

[Project history](docs/PROJECT_CONTEXT.md) · [Design](docs/ARCHITECTURE.md) · [Source review](docs/REFERENCE_REVIEW.md) · [Implementation plan](docs/IMPLEMENTATION_PLAN.md) · [Model specifications](docs/MODEL_SPECIFICATIONS.md) · [Testing](docs/TESTING.md) · [Acceptance criteria](docs/ACCEPTANCE_CRITERIA.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

See [NOTICE.txt](NOTICE.txt) and [the applicable third-party license](LICENSE-BSD-2-Clause.txt). Model assets have separate terms. This repository contains no model weights, consultation audio or transcript files.
