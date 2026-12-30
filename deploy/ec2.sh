#!/usr/bin/env bash
# Invoke from the repository root. No instance or existing service is changed.
set -euo pipefail
umask 077
image=${PX_IMAGE:-parrotletx:0.4.1}
data=${PX_DATA:-"$HOME/parrotlet"}
models=${PX_MODELS:-"$HOME/parrotletx-models"}
results=${PX_RUNS:-"$HOME/parrotletx-runs"}
config=${PX_CONFIG:-}
memory=${PX_MEMORY:-13g}
languages=${PX_LANGUAGES:-}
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
  *) echo 'Usage: deploy/ec2.sh preflight | build | fetch hi en pyannote nemotron | doctor | verify | asr | replay | full | control | batch'
     exit 2 ;;
esac
[[ "$memory" =~ ^[1-9][0-9]*[mg]$ ]] || { echo 'PX_MEMORY must look like 13g or 13000m' >&2; exit 2; }
if [[ -n "$config" ]]; then
  [[ "$config" == /* && "$config" != *,* && -f "$config" && -r "$config" ]] || {
    echo 'PX_CONFIG must be the absolute path of a readable YAML file' >&2; exit 2; }
fi
spoken=()
if [[ -n "$languages" ]]; then
  [[ "$languages" =~ ^(en|hi|kn)(\ (en|hi|kn))*$ ]] || {
    echo 'PX_LANGUAGES must list en, hi or kn separated by spaces, for example "hi en"' >&2; exit 2; }
  read -r -a spoken <<< "$languages"
  spoken=(--languages "${spoken[@]}")
fi

# Two independent checks on the host. Both report before anything starts. Nothing is stopped.
require_capacity() {
  local min_gpu=$1 min_ram=$2 problems=0 busy free
  [[ "$min_gpu$min_ram" =~ ^[0-9]+$ ]] || { echo 'PX_MIN_GPU_MIB and PX_MIN_RAM_MIB must be whole MiB' >&2; return 1; }
  if ! busy=$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader) ||
     ! free=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) ||
     [[ ! "$free" =~ ^[0-9]+$ ]]; then
    echo 'GPU 0 cannot be queried. Check nvidia-smi' >&2; problems=1
  else
    if [[ -n "$busy" && "${PX_ALLOW_SHARED_GPU:-0}" != 1 ]]; then
      echo 'Another process is using GPU 0. Wait for it, or set PX_ALLOW_SHARED_GPU=1' >&2; problems=1
    fi
    if (( free < min_gpu )); then
      echo "GPU 0 has $free MiB free, $min_gpu MiB required" >&2; problems=1
    fi
  fi
  free=$(free -m | awk '/^Mem:/ {print $7}')
  if [[ ! "$free" =~ ^[0-9]+$ ]]; then
    echo 'Available host memory cannot be read. Check free -m' >&2; problems=1
  elif (( free < min_ram )); then
    echo "Host has $free MiB of memory available, $min_ram MiB required" >&2; problems=1
  fi
  return "$problems"
}

mkdir -p "$results"
exec 9>"$results/.device-0.lock"
flock -n 9 || { echo 'Another run owns this device lock' >&2; exit 1; }
common=(--rm --init --network none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=1g
        --cap-drop ALL --security-opt no-new-privileges --gpus device=0
        --memory "$memory" --memory-swap "$memory" --stop-timeout 30
        --user "$private_user" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1)
profile=/app/configs/t4.yaml
if [[ -n "$config" ]]; then
  common+=(--mount "type=bind,src=$config,dst=/config.yaml,readonly")
  profile=/config.yaml
fi
if [[ "$action" == doctor ]];then
  docker run "${common[@]}" "$image" doctor --config "$profile"
  exit 0
fi
case "$action" in
  asr|full|control|batch)
    require_capacity "${PX_MIN_GPU_MIB:-12288}" "${PX_MIN_RAM_MIB:-10240}" || exit 1 ;;
  replay) require_capacity 0 0 || exit 1 ;;
esac
if [[ "$action" == asr ]]; then
  # Exercise the Python API with one model load. Only aggregate diagnostics leave the container.
  shift
  if (( $# == 0 )); then set -- sambhu1 sambhu2; fi
  # An external profile supplies the batch size unless PX_BATCH_SIZE is set explicitly.
  size=${PX_BATCH_SIZE:-1}
  [[ "$size" =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || { echo 'Invalid batch size' >&2; exit 2; }
  inputs=()
  selected=(--checkpoint /asr)
  if [[ -n "$config" ]]; then selected+=(--config "$profile"); fi
  if [[ -z "$config" || -n "${PX_BATCH_SIZE:-}" ]]; then selected+=(--batch-size "$size"); fi
  common+=(--mount "type=bind,src=$data/model,dst=/asr,readonly")
  for name in "$@"; do
    [[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
    [[ -r "$data/$name.wav" ]] || { echo 'Input WAV missing' >&2; exit 1; }
    dst="/input-${#inputs[@]}.wav"
    common+=(--mount "type=bind,src=$data/$name.wav,dst=$dst,readonly")
    inputs+=("$dst")
  done
  docker run "${common[@]}" --entrypoint python "$image" /app/examples/reuse_model.py \
    "${selected[@]}" "${inputs[@]}" ${spoken[@]+"${spoken[@]}"} || {
    code=$?
    if [[ "$code" == 3 ]]; then echo 'A recording has speech without text' >&2; fi
    exit "$code"; }
  exit 0
fi
common+=(--mount "type=bind,src=$models,dst=/models,readonly")
opts=(--config "$profile" --models /models ${spoken[@]+"${spoken[@]}"})
if [[ "$action" != replay ]]; then
  common+=(--mount "type=bind,src=$data/model,dst=/asr,readonly")
  opts+=(--asr-dir /asr)
fi
if [[ "$action" == verify ]]; then
  # Without names, every model that the profile and languages use is checked.
  docker run "${common[@]}" "$image" verify "${opts[@]}"
  exit 0
fi
tag=${PX_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
shift
if (( $# == 0 ));then set -- sambhu1 sambhu2;fi
finished=0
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
  extra=(--out /output)
  case "$action" in
    replay)
      mounts+=(--mount "type=bind,src=$data/$name.json,dst=/chunks.json,readonly")
      extra+=(--chunks /chunks.json) ;;
    control) extra+=(--vad energy --no-quiet-speech --batch-size 1) ;;
    batch) extra+=(--batch-size 2) ;;
  esac
  if [[ ${PX_RESUME:-0} == 1 ]];then extra+=(--resume);fi
  code=0
  docker run "${common[@]}" "${mounts[@]}" "$image" run /input.wav \
    "${opts[@]}" "${extra[@]}" || code=$?
  # Status 3 is a finished run with failed intervals. Continue, then report it.
  case "$code" in
    0) ;;
    3) finished=3; echo 'A run has untranscribed intervals and cannot be finalized' >&2 ;;
    *) exit "$code" ;;
  esac
done
exit "$finished"
