# Python recognition API

Use `load_model` to keep one recognizer in memory for several calls. Use `run_pipeline` for a recorded job with restart, alignment, speaker turns and review artifacts. Both paths share the verified decoder, speech window planner, batch order and CUDA memory fallback.

## Use the existing EC2 checkpoint

Use a clean Python environment with FFmpeg installed. On the target Linux GPU host install the locked environment as described in [AWS deployment](AWS_DEPLOYMENT.md). For a standalone Python installation from the repository, `python -m pip install -e '.[asr]'` installs the recognition dependencies. Check disk and GPU headroom before installing. Do not install packages into another service's environment.

```python
from pathlib import Path

import parrotletx as px

root = Path.home() / "parrotlet"
with px.load_model(
    "ekacare/parrotlet-a-2.5-pro",
    asr_dir=root / "model",
    device="cuda",
    compute_type="bfloat16",
    vad_method="silero",
) as model:
    first = model.transcribe(root / "sambhu1.wav")
    audio = px.load_audio(root / "sambhu2.wav")
    second = model.transcribe(audio, batch_size=1)

print(len(first["segments"]), len(second["segments"]))
```

The [runnable example](../examples/reuse_model.py) prints only counts and timing. A warm call reuses the model, never the previous transcript. Each call starts its time axis at the beginning of its own recording.

```bash
python examples/reuse_model.py --checkpoint ~/parrotlet/model \
  ~/parrotlet/sambhu1.wav ~/parrotlet/sambhu2.wav
```

## Model resolution

- `px.load_model("~/parrotlet/model")` uses that snapshot directly. A `pathlib.Path` also works.
- `px.load_model()` and `px.load_model("ekacare/parrotlet-a-2.5-pro")` use the pinned snapshot under `./models/parrotlet`. Set `models` to change the parent directory. An explicit `asr_dir` overrides the default location. Supply the directory once.
- Without an existing snapshot, provision separately with `parrotletx fetch parrotlet`. The loader never downloads weights or executes a checkpoint's Python. The initial integrity check reads the selected files once per load.
- `config` accepts a `Settings` object or YAML path, for example `config="configs/t4.yaml"`. Explicit arguments take priority. Relative paths in YAML resolve from its directory.
- `device` accepts `cuda` or `cpu`. `compute_type` selects `bfloat16` or `float32` for the decoder. The T4 baseline uses BF16 with FP32 acoustic layers. No silent precision change occurs.
- `vad_method="silero"` is the default. `"energy"` selects the legacy 22–28 second cut search for long clips. It is a comparison mode and can retain background noise.
- `batch_size` defaults to one. Override it per call with `model.transcribe(audio, batch_size=2)`. The setting applies to windows of one recording. A higher value helps only when there are multiple windows. The scheduler ceiling of 32 provides no guarantee of available memory. Inspect `result["provenance"]["oom_retries"]` before comparing throughput.

## Recognition results

Pass a local path or a one-dimensional floating NumPy waveform containing 16,000 samples per second. A raw array carries no sample rate. Use `px.load_audio(path)` to decode, resample and mix channels. The optional `progress_callback` receives a fraction in `(0, 1]` after each successful batch and once at completion for silence. It receives no transcript text.

The return value is a JSON-compatible `TranscriptionResult`. Importing the package does not load PyTorch or model weights.

| Field | Meaning |
|---|---|
| `status` | `transcribed`, `partial` or `no_speech`. Silence returns an empty segment list and empty text. |
| `text` | Complete transcript with a single space between source windows |
| `segments` | Ordered records containing `chunk_id`, `text`, `start` and `end` in seconds, exact `start_sample` and `end_sample`, and optional language evidence |
| `failed_intervals` | Windows without usable text. Always empty under the default policy |
| `audio` and `duration_seconds` | Normalized waveform fingerprint, sample format, count and original duration |
| `language` and `languages` | Single agreed language or null, and distinct accepted window labels. Disabled by default. |
| `revision` and `provenance` | Snapshot, package, device, decoding, VAD and batch settings, retries and optional language detector revision |
| `review_flags` | Forced cuts, windows limited by the script lock and quiet voices that need listening checks. Later stages add marker, timing and speaker flags. |

The window end is exclusive. Word timing and speaker labels come from the downstream stages. No file is written by `transcribe`. Use a context manager or call `model.close()`. Calls on one handle are serial. Concurrent or reentrant calls fail with a busy error. Repeated close calls are safe. The handle releases its own references. Process isolation in the full runner remains preferable for enforcing GPU stage boundaries.

### One model for recordings in different languages

```python
with px.load_model("~/parrotlet/model", config="configs/clinic.yaml") as model:
    first = model.transcribe("visit1.wav", languages=["hi", "en"])
    second = model.transcribe("visit2.wav", languages=["kn", "en"])
```

`languages` applies to one call. Without it, the loaded configuration applies. The result lists them under `provenance.script_lock`.

The full pipeline can use the same loaded model. Its settings must match, except for the languages and those of later stages.

```python
from dataclasses import replace

with px.load_model("~/parrotlet/model", config="configs/clinic.yaml") as model:
    cfg = replace(model.settings, languages=("kn", "en"))
    session = px.run_pipeline("visit2.wav", "runs/visit2", cfg, recognizer=model)
```

`px.JobQueue` and `px.serve` are the queue and the worker behind the command line.

### Keep the text in the letters of the clinic

```python
import parrotletx as px

cfg = px.Settings(languages=("hi", "en"), script_lock=True)
with px.load_model("~/parrotlet/model", config=cfg) as model:
    result = model.transcribe("recording.wav")
```

Use `("en",)` for English and `("kn", "en")` for Kannada. A window in which the recognizer preferred other letters has the review flag `script_limited`. Listen to it before using its text. `result["provenance"]["script_lock"]` lists the languages, or is null when the lock was off. The setting is unrelated to the optional language detection below, which never changes text.

### Look for quiet voices

`px.Settings(quiet_speech=True)` looks again for a voice that is much quieter than the main one. Each such voice has the review flag `quiet_speech` with its bounds in samples. A sound that turned out to have no words is reported as `quiet_sound_without_text` and is not a failure. The recognizer always gets the original audio. See the [design](ARCHITECTURE.md#quiet-voices).

### Windows without usable text

`transcribe` raises on the first window with empty text, a reached token limit or non-finite scores. To keep the remaining text, load the model with a profile that sets `failure_policy: partial`, for example `config=px.Settings(failure_policy="partial")`. The result then has `status` set to `partial` and one entry per gap in `failed_intervals`, with `chunk_id`, bounds in seconds and samples, and `reason`. Nothing is written to disk. A call without any usable text still raises.

`run_pipeline(..., transcription=result)` accepts a partial result only with the same policy, and the session stays `incomplete`. `load_chunks` rejects a partial source unless `allow_partial=True`, because a plain chunk list cannot carry the gaps.

## Continue without decoding a second time

Use the same recording for both calls. Close the ASR handle first to release its memory. Provision the alignment and diarization assets before running this example.

```python
import parrotletx as px

if __name__ == "__main__":
    audio_file = "recording.wav"
    with px.load_model("~/parrotlet/model") as model:
        result = model.transcribe(audio_file)

    cfg = px.Settings.load("configs/t4.yaml", models="~/parrotletx-models")
    session = px.run_pipeline(audio_file, "runs/visit-1", cfg, transcription=result)
    print(session["summary"])
```

The runner verifies the canonical waveform fingerprint, time bounds, status and text before replay. It skips VAD and ASR. A different recording or a changed segment invalidates the handoff if it conflicts with the fingerprint, times or joined text. Checks cannot authenticate a maliciously rewritten result. Pass either `transcription` or `chunks_path`. A saved full result JSON works with `--chunks`. Keep it in private storage. Passing the whole result to `px.align(audio, result, aligner)` preserves identity checks. The older list of `Chunk` records and `result["segments"]` are also accepted, without a recording fingerprint on a bare list.

## Optional acoustic language detection

For Python environments use `python -m pip install -e '.[asr,language]'`. Provision a separate verified CPU classifier with `parrotletx fetch voxlingua`. For a shared model parent use `parrotletx fetch --models ~/parrotletx-models voxlingua` and pass the same `models` directory to `load_model`.

```python
import parrotletx as px

with px.load_model("~/parrotlet/model", language_detection=True) as model:
    result = model.transcribe("recording.wav")
    print(result["language"], result["languages"])
```

For a language-only query call `model.detect_language(audio)`. It uses the detector on demand and skips ASR decoding. This separate query does not enable labels on later transcriptions. Avoid a second pass when the result already contains estimates.

A window shorter than one second, silence or a score below 0.5 yields no language. The score is uncalibrated. A recording gets a single label only if every window has the same accepted label. A single label can miss language switches within a window. On the two Hindi-English calls the detector abstained often and returned unexpected languages on some windows. Treat labels as experimental diagnostics. They never change text, model selection, alignment or speaker assignments.

## Troubleshooting

| Symptom | Check |
|---|---|
| Missing files or digest failure | Run `parrotletx verify --asr-dir ~/parrotlet/model parrotlet` and confirm the snapshot revision. Keep the original intact. |
| Not enough free memory | The loaded profile sets `asr_min_free_gpu_gib` or `asr_min_free_ram_gib`. Free the resource or adjust the profile. Both are off by default in Python. |
| CUDA unavailable | Check the driver, GPU access inside the container and installed torch build. CPU inference with the full model requires substantial RAM. |
| Non-finite output, token cap or empty active window | The call raises an exception. Verify precision and use a shorter window profile for a separate run. |
| Model is busy or closed | Finish the previous call or reopen a closed model. Keep one GPU owner per device. |
| No reliable language label | Check detector provisioning and window lengths. Leave uncertain labels unset. |
