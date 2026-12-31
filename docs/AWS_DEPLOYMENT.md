# AWS pilot runbook

Use a dedicated checkout on the Ubuntu EC2 host. These commands assume Docker, the NVIDIA container runtime and a GPU available to this workload. No command here starts or stops another deployment. Use the checked-in helpers from the repository root. The runbook applies to this release candidate. The 0.4.1 container ran on the T4. The worker of 0.4.2 has not been tested there.

## 1. Verify resources first

```bash
bash deploy/ec2.sh preflight
df -h "$HOME" /
ls -lh ~/parrotlet/{sambhu1,sambhu2}.{wav,json}
ls -ld ~/parrotlet/model/{encoder,projector,decoder}
```

Verify free VRAM and host memory and check the filesystem used by Docker. A historical reading of 5.9 GiB free at root is insufficient headroom for the planned image build. Recheck current storage, allocate space for image layers, build cache and outputs, and allow for a second image during upgrades. The default Hindi, English and speaker assets need about 1.67 GB of model files beyond the existing ASR checkpoint. Kannada adds about 1.26 GB and the Nemotron speaker model about 0.4 GB. The 0.3.1 image used 13.6 GB on disk. The Nemotron libraries add an estimated 0.2 GB. These numbers exclude Docker, temporary files and the free-space reserve. Do not prune unrelated resources.

## 2. Build the image

```bash
bash deploy/ec2.sh build
bash deploy/ec2.sh doctor
```

`doctor` exits with an error when the container has no GPU or too little free memory for the profile, and lists each problem.

Use an immutable image digest for promoted deployments. The Docker build allowlist includes code, a configuration and dependency lock. It excludes recordings, weights and secrets. Do not move to real recordings if the import check fails.

### Exercise ASR independently

The new `asr` action exercises the public Python API inside the updated image. It needs the original local ASR snapshot and the selected WAV files only. It mounts both recordings read-only, disables networking and loads the model once. It prints aggregate timing, retry and character counts. It does not save transcripts or run language detection, alignment or diarization.

```bash
bash deploy/ec2.sh asr sambhu1 sambhu2
```

Use `PX_BATCH_SIZE=2 bash deploy/ec2.sh asr sambhu1 sambhu2` only as a separate experiment after the batch-one baseline. This changes the number of windows per forward pass. The two recordings are always decoded sequentially. Use the full workflow below for text comparison and private session output.

### Capacity checks and limits

Before `asr`, `full`, `control` and `batch`, the helper checks the GPU and host memory separately and reports every problem. `replay` checks only that the GPU is idle and both can be read. The helper never stops another process.

| Variable | Default | Meaning |
|---|---|---|
| `PX_MIN_GPU_MIB` | 12288 | Free GPU memory required to load the recognizer. The measured peak was 10.76 GiB |
| `PX_MIN_RAM_MIB` | 10240 | Available host memory required. A cautious limit. The measured peak on the T4 host was about 4.1 GiB |
| `PX_ALLOW_SHARED_GPU` | 0 | Set to 1 to run next to another GPU process |
| `PX_MEMORY` | 13g | Container memory limit. Keep it above the host requirement and below physical memory |
| `PX_CONFIG` | none | Absolute path of a YAML profile that replaces the one in the image |
| `PX_LANGUAGES` | from the profile | Languages of the recording, for example `"hi en"`. Selects the word timing models and the letters of the script lock |

The runner repeats the memory check inside the container using the limits in the profile. Adjust both when changing them.

### Use another profile without rebuilding

```bash
cp configs/t4.yaml "$HOME/t4-short.yaml"
# Edit limit_seconds, target_seconds, max_tokens or failure_policy in the copy.
PX_CONFIG="$HOME/t4-short.yaml" PX_TAG=short01 bash deploy/ec2.sh full sambhu1
```

### Use the clinic profile

[configs/clinic.yaml](../configs/clinic.yaml) turns on the script lock, extended word times, the check for quiet voices and the Nemotron speaker model, and merges speech across pauses of up to 5 seconds. Use a new tag, so that earlier results stay available for comparison.

```bash
export PX_CONFIG="$PWD/configs/clinic.yaml"
bash deploy/ec2.sh doctor
PX_LANGUAGES="hi en" bash deploy/ec2.sh verify
PX_LANGUAGES="hi en" PX_TAG=clinic01 bash deploy/ec2.sh full visit-hindi
PX_LANGUAGES="en" PX_TAG=clinic01 bash deploy/ec2.sh full visit-english
```

`verify` without names checks every model that the profile and languages use. Kannada needs `bash deploy/ec2.sh fetch kn` first. Read `conversation.txt` in each run directory next to the audio.

The profile is mounted read-only. Model paths in it are replaced by the container paths. `control` and `batch` still set their own segmentation and batch size.

## 3. Provision separate model assets

Confirm model usage terms, accept the [Community-1 access conditions](https://huggingface.co/pyannote/speaker-diarization-community-1) under an authorized account and use a read-scoped token. On an interactive Bash host the following subshell limits token lifetime. Do not enter the token in chat or put it in an image.

```bash
(
  set -e
  read -rsp "Hugging Face read token " HF_TOKEN
  echo
  export HF_TOKEN
  bash deploy/ec2.sh fetch hi en pyannote
)
bash deploy/ec2.sh verify
```

The Nemotron speaker model has no access condition. Fetch it without a token with `bash deploy/ec2.sh fetch nemotron`.

Verification checks the existing ASR snapshot under `~/parrotlet/model` without modifying it. The independent model store defaults to `~/parrotletx-models`. Override `PX_DATA`, `PX_MODELS` or `PX_RUNS` with absolute paths to relocate these directories. The model-fetch action does not need access to any audio. The offline run action does not use the token.

## 4. Replay before changing ASR

```bash
export PX_TAG=pilot01
bash deploy/ec2.sh replay
```

The helper submits `sambhu1` and `sambhu2` sequentially by default. Supply other basenames as arguments after the action. The helper expects WAV files and a matching JSON file for replay. The container receives only the selected inputs and the current private output directory. The two JSON files can be flat arrays with `chunk_start`, `chunk_end` and `text` or session files with a `chunks` array.

In the core Python environment, verify each result before review.

```bash
for name in sambhu1 sambhu2; do
  parrotletx check-run "${PX_RUNS:-$HOME/parrotletx-runs}/$PX_TAG-replay-$name"
done
```

Open the matching session in `review/index.html` on an authorized computer with the identical original recording. Review speaker changes inside the first long chunk, marker handling, drug names, quantities, negations, mixed-language boundaries and unknown speakers. The viewer requires matching audio file bytes. A matching file only proves which recording the new session processed.

## 5. Compare segmentation and batches

```bash
bash deploy/ec2.sh control
bash deploy/ec2.sh full
bash deploy/ec2.sh batch
```

The control uses the earlier energy cuts with the new loader. Full uses Silero with batch size one. Batch uses Silero with batch size two. Inspect the run identifiers, stage load times, memory peaks, retries, output coverage and transcript changes. The fallback to a smaller batch must be reported. No WER comparison is valid until human references are supplied.

From a core Python installation use the following comparison for each recording.

```bash
root="${PX_RUNS:-$HOME/parrotletx-runs}"
parrotletx compare "$root/$PX_TAG-full-sambhu1/session.json" "$root/$PX_TAG-batch-sambhu1/session.json"
```

## 6. Keep the model loaded

The worker loads the recognizer once and then processes every recording that you submit. It uses [configs/clinic.yaml](../configs/clinic.yaml) unless `PX_CONFIG` names another profile.

```bash
bash deploy/ec2.sh worker
PX_LANGUAGES="hi en" bash deploy/ec2.sh submit visit1
PX_LANGUAGES="kn en" bash deploy/ec2.sh submit visit2
bash deploy/ec2.sh jobs
bash deploy/ec2.sh stop
```

`worker` returns when the model is ready and leaves the container running in the background. `submit`, `jobs`, `cancel JOB` and `stop` work from any terminal and need no GPU. Results are in `~/parrotletx-runs/<job>`. `stop` returns a running job to the queue, and the next worker continues it. The worker does not start by itself after a restart of the instance.

| Variable | Default | Meaning |
|---|---|---|
| `PX_QUEUE` | `~/parrotletx-queue` | Private directory of the queue |
| `PX_AGAIN` | 0 | Set to 1 to submit a finished recording once more |
| `PX_READY_SECONDS` | 600 | How long `worker` waits for the model |

`docker logs parrotletx-worker` shows one line per event, without transcripts. If the worker stopped by itself, for example because less than 1 GiB of disk space was free, `jobs` shows the reason. Start it again with `worker`, and it continues with the waiting jobs.

Finished jobs stay in the queue directory as a record. Delete them together with their run directories under your retention process.

### Test the stability

```bash
PX_JOBS=50 PX_TAG=soak01 bash deploy/ec2.sh stability \
  eka-hindi-combined=hi,en conversation-3min=en kannada-public=kn,en
```

This processes the recordings in turn, 50 jobs in total, with one loaded model. It fails when a job fails, when the same recording gives another result, when a result differs from the earlier run `v041-full-NAME`, or when free memory shrinks. Set `PX_REFERENCE` for another earlier run. All figures are in `report.json` in the directory `stability-<tag>`. Allow about one minute per job.

## 7. Recovery

- If the helper fails on one file, use the same tag and retry only that file, for example `PX_RESUME=1 bash deploy/ec2.sh replay sambhu1`. If no run manifest was created, choose a new tag and retry without the resume flag. The helper reserves an output directory before starting the container.
- A timeout, bad model digest or failed worker prevents a complete status. Read the message, then check GPU headroom, the exact profile and asset verification. Never silently substitute FP16. For a token-limit error, set a shorter window or a larger token cap in a copied profile, pass it with `PX_CONFIG` and use a new tag.
- Finished ASR windows are kept after any failure. `PX_RESUME=1` with the same tag and profile continues at the first missing window. Changing a setting that affects text decodes all windows again.
- Exit status 0 means complete, 1 an error, 2 invalid arguments and 3 a run that finished with failed intervals under `failure_policy: partial`. This holds for `asr` too. The helper continues with the next recording and returns 3 at the end. Do not pass that session to clinical documentation. Resume the run, or review each gap against the audio.
- `docker stop` and Ctrl-C end the worker, remove temporary audio and mark the run failed. After a power loss or `docker kill`, resume the same run to clear leftovers, or handle the directory under the retention process.
- A mismatched waveform requires a new output directory. Damaged checkpoints fail closed. Use a new tag and retain the failed run for authorized diagnosis.
- To roll back, select the previously validated image using `PX_IMAGE` and a fresh tag. No external service or original ASR data needs modification.

The helper serializes use of device 0 among jobs sharing a results root. It cannot prevent unrelated processes from using the same GPU. The first validation target is one recording at a time.
