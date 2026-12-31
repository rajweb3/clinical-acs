# Delivery sequence and maintenance plan

| Milestone | Repository entry point | Evidence or remaining gate |
|---|---|---|
| 1. Reproduce source ingestion | `audio.py`, `transcribe.py`, `schema.py` | Replay legacy chunk arrays and session inputs. Reject inconsistent text, times or recording fingerprints. |
| 2. Time and label frozen text | `alignment/`, `diarization/`, `attribution.py` | Real Hindi and English checkpoints tested for timing. Complete a gated real diarization run. |
| 3. Produce new text | `vads/`, `asr/native.py`, `batching.py` | Actual Silero detections and small-network batch parity tested. Compare the full model on the T4 against historical output. |
| 4. Run unattended | `workers.py`, `pipeline.py`, `storage.py`, `jobs.py`, `service.py` | Timeouts, process release, stage and window checkpoints, per-directory locks, failure policies, signal cleanup and restart tests. Exercise interruptions on the host. |
| 5. Review and evaluate | `session.py`, `evaluation.py`, `review/index.html` | Measure timing coverage, playback and anonymous speaker accuracy on reviewed references. |
| 6. Release | `Dockerfile`, `deploy/`, CI and runbook | Build on x86-64, complete GPU matrix, document residual errors and obtain sign-off. |

## Extension contract

Use `Settings` with a provider name prefixed by `custom_` and a matching entry in `run_pipeline(..., registry=..., registry_revision=...)`. Pass importable top-level factories, each taking the immutable settings and returning the relevant protocol implementation. The custom aligner receives a complete chunk. The native multilingual scheduler loads one approved vocabulary-specific provider at a time. A custom factory is trusted local Python, never a class imported from configuration text. Its owner must check model identities, keep inference offline, and change the registry revision when its behavior or assets change.

## Decisions still requiring evidence

1. Determine a minimum acceptable timing coverage and boundary error by language before tuning against held-out data. Review difficult cross-script words and short replies.
2. Compare one and two simultaneous windows on identical audio. Assess output differences around the generation limit and review CUDA retries. Keep one as the default until approved.
3. Decide whether a larger instance is justified using full-stage utilization and latency. Resolve storage first. Record whether bottlenecks come from model loading, inference or adjacent stages.
4. Define the intended production access controls, retention, deletion handling and clinical quality policy before any live use. This package processes recordings offline. There is no externally exposed server.
