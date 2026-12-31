# Codex Desktop handoff

Open the extracted folder containing `pyproject.toml` and `AGENTS.md`. The local Git repository contains the starter baseline and implementation history. Keep private AWS inputs outside the checkout.

## Changes in 0.4.2

A worker keeps the recognizer loaded and processes a private queue. Read the section on the worker in the [architecture](ARCHITECTURE.md#worker-and-queue), then `jobs.py`, `service.py` and `tests/test_service.py`. `run_pipeline` accepts the loaded model as `recognizer`, and `transcribe` accepts `languages` for one recording. Existing commands and calls work as before.

The first T4 run of the worker led to two corrections. Language tags of the recognizer are in no conversation line, and Hindi words with a letter that the timing model lacks get a time. Both are confirmed on the T4. A second run showed that English words must be kept away from the Kannada timing model, and a third one confirmed that correction. `STAGE_REVISION` in `pipeline.py` is part of every cache key. Raise it when a stage changes its result within one version.

The stability run of 50 jobs passed on the T4. The next step is recordings from a clinic room, made with consent. For speed, look at recognition first. It takes 229 of the 271 seconds for a recording of 15 minutes. A batch of two was slower on the T4 and changed the text, so do not start there. Recognition during the visit, or a GPU with native BF16 support, are candidates. Neither has been measured. Keeping the small models loaded saves the same few seconds for every recording, so it helps short visits most. A web service belongs on top of the queue, in a later release.

## Changes in 0.4.1

An independent review and the first Kannada run on the T4 led to four changes. The detector looks again for quiet voices when `quiet_speech` is on. A replay no longer repeats outdated findings. The ASR-only path returns status 3 for incomplete recordings. The T4 results of 0.4.0 are in the [validation record](VALIDATION.md). `configs/clinic.yaml` turns the new check on, and `configs/t4.yaml` still keeps the behavior of 0.3.1.

The T4 run recovered 41 of the 42 missing words of the public Kannada clip and left the text of the two other recordings unchanged. The pipeline needs recordings from a clinic room, made with consent.

## Changes in 0.4.0

Four options, all off by default. `configs/t4.yaml` keeps the behavior of 0.3.1 and `configs/clinic.yaml` turns the options on. Read the [changelog](../CHANGELOG.md), then the script lock, extended timing and speaker model sections of the [architecture](ARCHITECTURE.md). The next step is a T4 run with the clinic profile on a Hindi-English and an English recording. Change a default only after both pass. Kannada needs its own recording and timing model.

Still deferred: aligning both languages of a window in one pass, timing words with one unsupported letter, primary speakers during slight overlap, decoder confidence, keeping models loaded between recordings, merging two labels of one voice, a range for the number of speakers and hash-locked dependencies.

## Changes in 0.3.1

Reliability only. Read the [changelog](../CHANGELOG.md) and the window checkpoint section of the [architecture](ARCHITECTURE.md). No detection, decoding, alignment, diarization or assignment rule changed. Stage cache keys use the new package version, so resuming an older run directory recomputes it. The host memory requirement is a cautious limit. The measured peak on the T4 host was about 4.1 GiB.

Deferred at that time: timing words with one unsupported letter, second-language retries next to numbers or punctuation, grouping of untimed words and longer windows. 0.4.0 covers the last three.

## Changes in 0.3.0

Start with the [Python API](ASR_API.md) and `tests/test_asr_api.py`. The new in-process recognizer reuses weights and returns a fingerprinted ASR result. The full runner accepts that result after the recognizer closes. Keep the earlier CLI, low-level functions and session schema compatible. Stage cache keys now use the 0.3.0 package version. Use a fresh run directory when preserving the earlier baseline. T4 results are in the [validation record](VALIDATION.md).

## Suggested first task

> Review the implemented pipeline against AGENTS.md, docs/ARCHITECTURE.md and docs/ACCEPTANCE_CRITERIA.md. Read docs/VALIDATION.md before interpreting the tests. Reproduce the local suite and inspect the stage boundaries, native batch path, clinical review safeguards and deployment commands. Report reproducible defects by severity, file, line and failing test. Keep external deployment and publication out of the review. For a requested fix, add a regression test and show the evidence after the change.

## Context to carry forward

The product owner wants the entire codebase maintained here. The main risk is useful timing coverage on Hindi-English and Kannada-English conversations. Start by building human timing references before tuning the model. Keep frozen transcript replay available so changes to diarization and alignment can be evaluated independently of speech recognition.

The target machine and working precision settings are described in [project context](PROJECT_CONTEXT.md). The next integration task is the [T4 pilot](AWS_DEPLOYMENT.md). No credentials, recordings, model files or cloud connection are transferred with this repository. The prior chat is unnecessary for the technical handoff.
