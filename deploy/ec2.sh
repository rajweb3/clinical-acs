#!/usr/bin/env bash
# Invoke from the repository root. No instance or existing service is changed.
set -euo pipefail
umask 077
image=${PX_IMAGE:-parrotletx:0.3.0}
data=${PX_DATA:-"$HOME/parrotlet"}
models=${PX_MODELS:-"$HOME/parrotletx-models"}
results=${PX_RUNS:-"$HOME/parrotletx-runs"}
action=${1:-help}
private_user="$(id -u):$(id -g)"
case "$action" in
  preflight)
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
    docker info --format '{{.DockerRootDir}}'
    free -h
    df -h "$HOME" /
    docker system df
    exit 0
    ;;
  build)
    docker build -t "$image" .
    exit 0
    ;;
  fetch)
    shift
    mkdir -p "$models"
    # HF_TOKEN is read from the environment. No recording or existing ASR mount.
    docker run --rm --user "$private_user" -e HF_TOKEN --mount "type=bind,src=$models,dst=/models" \
      "$image" fetch --models /models "$@"
    exit 0
    ;;
  asr|replay|full|verify|doctor|control|batch) ;;
  *) echo 'Usage: deploy/ec2.sh preflight | build | fetch hi en pyannote | doctor | verify | asr | replay | full | control | batch'
     exit 2 ;;
esac
mkdir -p "$results"
exec 9>"$results/.device-0.lock"
flock -n 9 || { echo 'Another run owns this device lock' >&2; exit 1; }
common=(--rm --init --network none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=1g
        --cap-drop ALL --security-opt no-new-privileges --gpus device=0
        --user "$private_user" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1)
if [[ "$action" == doctor ]];then
  docker run "${common[@]}" "$image" doctor
  exit 0
fi
if [[ "$action" == asr ]]; then
  # Exercise the Python API with one model load. Only aggregate diagnostics leave the container.
  shift
  if (( $# == 0 )); then set -- sambhu1 sambhu2; fi
  size=${PX_BATCH_SIZE:-1}
  [[ "$size" =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || { echo 'Invalid batch size' >&2; exit 2; }
  inputs=()
  common+=(--mount "type=bind,src=$data/model,dst=/asr,readonly")
  for name in "$@"; do
    [[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
    [[ -r "$data/$name.wav" ]] || { echo 'Input WAV missing' >&2; exit 1; }
    dst="/input-${#inputs[@]}.wav"
    common+=(--mount "type=bind,src=$data/$name.wav,dst=$dst,readonly")
    inputs+=("$dst")
  done
  docker run "${common[@]}" --entrypoint python "$image" /app/examples/reuse_model.py \
    --checkpoint /asr --batch-size "$size" "${inputs[@]}"
  exit 0
fi
common+=(--mount "type=bind,src=$models,dst=/models,readonly")
opts=(--config /app/configs/t4.yaml --models /models)
if [[ "$action" != replay ]]; then
  common+=(--mount "type=bind,src=$data/model,dst=/asr,readonly")
  opts+=(--asr-dir /asr)
fi
if [[ "$action" == verify ]]; then
  docker run "${common[@]}" "$image" verify "${opts[@]}" parrotlet hi en pyannote
  exit 0
fi
tag=${PX_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
shift
if (( $# == 0 ));then set -- sambhu1 sambhu2;fi
for name in "$@"; do
  [[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
  [[ -r "$data/$name.wav" ]] || { echo 'Input WAV missing' >&2; exit 1; }
  if [[ "$action" == replay && ! -r "$data/$name.json" ]]; then
    echo 'Replay JSON missing' >&2
    exit 1
  fi
  output="$results/$tag-$action-$name"
  if [[ ${PX_RESUME:-0} == 1 ]]; then
    [[ ! -L "$output" && -f "$output/run.json" ]] || { echo 'No private run to resume' >&2; exit 1; }
  else
    mkdir -m 0700 "$output"
  fi
  mounts=(--mount "type=bind,src=$data/$name.wav,dst=/input.wav,readonly"
          --mount "type=bind,src=$output,dst=/output")
  extra=()
  case "$action" in
    replay)
      mounts+=(--mount "type=bind,src=$data/$name.json,dst=/chunks.json,readonly")
      extra+=(--chunks /chunks.json) ;;
    control) extra+=(--vad energy --batch-size 1) ;;
    batch) extra+=(--batch-size 2) ;;
  esac
  if [[ ${PX_RESUME:-0} == 1 ]];then extra+=(--resume);fi
  docker run "${common[@]}" "${mounts[@]}" "$image" run /input.wav \
    "${opts[@]}" "${extra[@]}" --out /output
done
