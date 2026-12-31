# Release gates

**Current decision — evaluation only.** A passing test suite supports code review. Deployment approval requires independent evidence for the remaining gates.

| Gate | Evidence to collect | Status |
|---|---|---|
| Source and packaging | Lint, format, tests, binary notice files and importable package | Local checks recorded in [validation](VALIDATION.md) |
| Input and restart integrity | Bounds checks, replay identity, damaged checkpoint rejection, missing-output recovery | Local tests passed |
| Window recovery and failure policy | Resume at a failed window, invalidation, interruption cleanup, explicit gaps and blocked finalization | Local mechanics passed, including the built-in recognizer with a miniature model. On the T4, a killed engine, a stopped worker and a cancelled job behaved as planned. |
| Capacity checks | Separate GPU and host memory checks, container limit, busy GPU refusal | Local tests passed with simulated tools. The checks ran on the T4 host. Measured peaks are 11,261 MiB of GPU and about 4.1 GiB of host memory. |
| Offline alignment | Verify Hindi and English assets, replay both files, preserve all source text and flag uncertainty | Passed for execution. Coverage remains low. |
| Reusable ASR API | Verified local loading with a tiny test checkpoint, sequential reuse, segment order and fingerprint-checked handoff | Local mechanics passed. Full T4 test pending. |
| Optional language ID | Representative language and code-switch annotations | Experimental. Unexpected labels observed. Off by default. |
| Speaker labeling | Real Community-1 run on full WAVs, anonymous-label mapping and reference DER | Community-1 ran on the T4 and missed all 12 short patient replies of a real Hindi-English clip. Nemotron found at least 9 of them. On the T4 it gave exactly two voices on a Hindi-English clip and an English call, and a listener confirmed the speakers of the call. It gave one voice two labels on AI-generated visits. A DER is pending. |
| ASR and resource use | Full checkpoint on the T4, BF16, no non-finite values, complete output, headroom and one worker at a time | Passed for 0.3.1 on five recordings, for 0.4.0 on four, for 0.4.1 on three and for 0.4.2 on three. |
| Script lock | English, Hindi-English and Kannada recordings on the T4, with and without the lock, reviewed by a listener | Passed on the T4 with 0.4.0. The English call has no letters of another script, the Hindi-English text did not change and Kannada stayed in Kannada and Latin letters. Kannada needs a reader's review. |
| Quiet voices | A patient far from the microphone, short replies and voices outside the room, on real recordings | Passed on the T4 with read speech. The recognizer got 121 of 122 words instead of 80, and two recordings without quiet voices kept their text. A recording from a clinic room is pending. |
| Worker and queue | 50 recordings in different languages with one loaded model on the T4, equal results, stable memory, crash recovery and separate patients | Local tests passed, including 300 jobs with a miniature model. In a T4 trial with 0.4.1, four recordings gave identical sessions with the recognizer kept loaded. With 0.4.2, 50 jobs with one model load gave the same words, times and speakers as 0.4.1, and free memory did not shrink. A killed engine and a stopped worker continued with their saved windows. Passed on the T4. A real long visit is pending. |
| Extended word timing | Reference word times, or a listening check on a sample of weak words | A user confirmed 26 seconds of a real clip by ear. Reference times are pending. |
| Deployment | Docker build, model access review, disabled-network inference, failure recovery and rollback | The 0.3.1, 0.4.0, 0.4.1 and 0.4.2 images were built and ran offline on the target. Recovery after a killed process and after a stop passed there. Rollback is pending. |
| VAD and batch quality | No observed WER increase on the agreed held-out set, critical-term review, no lost windows or reordered text. Compare paired uncertainty. | Pending human references |
| Multilingual coverage | Validate timing, overlap and unknown rates by language, including Kannada-English | Pending representative labeled audio |
| Governance | Security review, data retention, license approval and clinician verification before use | Pending owner review, including the OpenMDW 1.1 terms of the Nemotron model |

## Stop conditions

Do not finalize a session whose status is `incomplete` or benchmark a run made with `failure_policy: partial`. Do not promote a configuration that silently drops a window, changes a frozen transcript, guesses a clinical role, converts an unsupported token into a confident timestamp, or masks non-finite generation. A no-speech result warrants inspection on any recording expected to contain speech. Treat clinical errors individually even when aggregate WER improves.

Before examining a held-out set, the product and clinical owners should set acceptable coverage, boundary errors, DER, critical-error tolerance, latency and cost. These limits are intentionally unclaimed. Keep batch size one until the identical-window trial is approved. Retain a release record with commit, config, model revisions, test counts, hardware, benchmark output, unresolved failures and dates.
