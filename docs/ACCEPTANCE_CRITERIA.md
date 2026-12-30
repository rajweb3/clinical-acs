# Release gates

**Current decision — evaluation only.** A passing test suite supports code review. Deployment approval requires independent evidence for the remaining gates.

| Gate | Evidence to collect | Status |
|---|---|---|
| Source and packaging | Lint, format, tests, binary notice files and importable package | Local checks recorded in [validation](VALIDATION.md) |
| Input and restart integrity | Bounds checks, replay identity, damaged checkpoint rejection, missing-output recovery | Local tests passed |
| Window recovery and failure policy | Resume at a failed window, invalidation, interruption cleanup, explicit gaps and blocked finalization | Local mechanics passed, including the built-in recognizer with a miniature model. Interruption on the T4 pending. |
| Capacity checks | Separate GPU and host memory checks, container limit, busy GPU refusal | Local tests passed with simulated tools. The checks ran on the T4 host. Measured peaks are 11,261 MiB of GPU and about 4.1 GiB of host memory. |
| Offline alignment | Verify Hindi and English assets, replay both files, preserve all source text and flag uncertainty | Passed for execution. Coverage remains low. |
| Reusable ASR API | Verified local loading with a tiny test checkpoint, sequential reuse, segment order and fingerprint-checked handoff | Local mechanics passed. Full T4 test pending. |
| Optional language ID | Representative language and code-switch annotations | Experimental. Unexpected labels observed. Off by default. |
| Speaker labeling | Real Community-1 run on full WAVs, anonymous-label mapping and reference DER | Community-1 ran on the T4 and missed all 12 short patient replies of a real Hindi-English clip. Nemotron found at least 9 of them on CPU. Its T4 run, an English conversation and a DER are pending. |
| ASR and resource use | Full checkpoint on the T4, BF16, no non-finite values, complete output, headroom and one worker at a time | Passed for 0.3.1 on five recordings. Repeat with 0.4.0. |
| Script lock | English, Hindi-English and Kannada recordings on the T4, with and without the lock, reviewed by a listener | The filter repaired both affected windows of an English call in a T4 trial. The built-in option and Kannada are pending. |
| Extended word timing | Reference word times, or a listening check on a sample of weak words | A user confirmed 26 seconds of a real clip by ear. Reference times are pending. |
| Deployment | Docker build, model access review, disabled-network inference, failure recovery and rollback | The 0.3.1 image was built and ran offline on the target. The 0.4.0 build, failure recovery and rollback are pending. |
| VAD and batch quality | No observed WER increase on the agreed held-out set, critical-term review, no lost windows or reordered text. Compare paired uncertainty. | Pending human references |
| Multilingual coverage | Validate timing, overlap and unknown rates by language, including Kannada-English | Pending representative labeled audio |
| Governance | Security review, data retention, license approval and clinician verification before use | Pending owner review, including the OpenMDW 1.1 terms of the Nemotron model |

## Stop conditions

Do not finalize a session whose status is `incomplete` or benchmark a run made with `failure_policy: partial`. Do not promote a configuration that silently drops a window, changes a frozen transcript, guesses a clinical role, converts an unsupported token into a confident timestamp, or masks non-finite generation. A no-speech result warrants inspection on any recording expected to contain speech. Treat clinical errors individually even when aggregate WER improves.

Before examining a held-out set, the product and clinical owners should set acceptable coverage, boundary errors, DER, critical-error tolerance, latency and cost. These limits are intentionally unclaimed. Keep batch size one until the identical-window trial is approved. Retain a release record with commit, config, model revisions, test counts, hardware, benchmark output, unresolved failures and dates.
