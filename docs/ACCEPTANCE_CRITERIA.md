# Release gates

**Current decision — evaluation only.** A passing test suite supports code review. Deployment approval requires independent evidence for the remaining gates.

| Gate | Evidence to collect | Status |
|---|---|---|
| Source and packaging | Lint, format, tests, binary notice files and importable package | Local checks recorded in [validation](VALIDATION.md) |
| Input and restart integrity | Bounds checks, replay identity, damaged checkpoint rejection, missing-output recovery | Local tests passed |
| Offline alignment | Verify Hindi and English assets, replay both files, preserve all source text and flag uncertainty | Passed for execution. Coverage remains low. |
| Reusable ASR API | Verified local loading with a tiny test checkpoint, sequential reuse, segment order and fingerprint-checked handoff | Local mechanics passed. Full T4 test pending. |
| Optional language ID | Representative language and code-switch annotations | Experimental. Unexpected labels observed. Off by default. |
| Speaker labeling | Real Community-1 run on full WAVs, anonymous-label mapping and reference DER | Pending gated weights |
| ASR and resource use | Full checkpoint on the T4, BF16, no non-finite values, complete output, headroom and one worker at a time | Pending target machine |
| Deployment | Docker build, model access review, disabled-network inference, failure recovery and rollback | Pending target machine |
| VAD and batch quality | No observed WER increase on the agreed held-out set, critical-term review, no lost windows or reordered text. Compare paired uncertainty. | Pending human references |
| Multilingual coverage | Validate timing, overlap and unknown rates by language, including Kannada-English | Pending representative labeled audio |
| Governance | Security review, data retention, license approval and clinician verification before use | Pending owner review |

## Stop conditions

Do not promote a configuration that silently drops a window, changes a frozen transcript, guesses a clinical role, converts an unsupported token into a confident timestamp, or masks non-finite generation. A no-speech result warrants inspection on any recording expected to contain speech. Treat clinical errors individually even when aggregate WER improves.

Before examining a held-out set, the product and clinical owners should set acceptable coverage, boundary errors, DER, critical-error tolerance, latency and cost. These limits are intentionally unclaimed. Keep batch size one until the identical-window trial is approved. Retain a release record with commit, config, model revisions, test counts, hardware, benchmark output, unresolved failures and dates.
