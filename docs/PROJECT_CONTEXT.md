# Project context

The immediate goal is a self-hosted transcript with speaker turns and word playback for clinician review. Downstream clinical notes can consume the session later. The alternate medical ASR experiment is paused. Existing services on the target machine must remain untouched.

## Evidence from the earlier EC2 experiments

The operator reported Ubuntu on a g4dn.xlarge, a Tesla T4 with 15,360 MiB of GPU memory and about 15 GiB of host RAM. The last root volume report showed 5.9 GiB available on 96 GiB. Recheck before building images. The operator already has a local model under `~/parrotlet/model` and two WAV/JSON pairs under `~/parrotlet/`.

The original loader chose the decoder dtype using a native BF16 capability check. That selected FP16. Encoder, projector and decoder input remained finite, yet every inspected decoder logit step was non-finite on two clips and the decoder emitted only padding. Explicit BF16 produced valid output using the same inputs. Keep the encoder and projector in FP32. The observed decoder behavior is evidence for this software stack and differs from a claim about hardware acceleration.

| Earlier ASR baseline | Audio | Windows | Processing | Load |
|---|---:|---:|---:|---:|
| Short English sample | 20.7819 s | 1 | 8.112 s | 13.829 s |
| Second English sample | 52.415 s | 2 | 12.085 s | 14.082 s |
| First Hindi-English file | 92.916 s | 4 | 25.748 s | 13.973 s |
| Second Hindi-English file | 104.724 s | 5 | 23.506 s | 13.733 s |

These are prior measurements of ASR only. Peak PyTorch allocation was about 10.76 GiB. The two mixed-language examples returned 846 and 584 characters respectively. They do not provide reference accuracy. Both lack verified per-word boundaries and speaker labels. One ASR chunk can contain multiple speakers. The second recording has two marker occurrences in one chunk. Preserve each occurrence for review.

## Boundaries

Operate one heavy model stage at a time. Maintain a clean standalone project with no dependence on historical deployments. Keep the CLI useful for replay and evaluation. Retain both raw audio-derived timestamps and the original text. Treat new model providers, clinical role assignment and clinical note generation as separate decisions.
