# Test and evaluation guide

## Local checks

Use Python 3.11 or 3.12, FFmpeg and a clean environment. The package also supports a lightweight CPU-only installation. The Linux CI workflow separates core validation from speech tests.

```bash
python -m pip install -e '.[test]' scipy
ruff check src tests examples
ruff format --check src tests examples
python -m unittest discover -s tests -v
bash -n deploy/ec2.sh
```

For the speech tests on Linux CPU, install the CPU pair and optional libraries first.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchaudio==2.9.1
python -m pip install transformers==4.57.3 silero-vad==6.2.0
python -m pip install --no-deps --target ~/speaker-libs -r deploy/speaker.lock
PARROTLETX_SPEAKER_LIBS=~/speaker-libs OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

Without `PARROTLETX_SPEAKER_LIBS` one test is skipped, the one that builds a miniature model with the real speaker library. Install that directory with the same Python version that runs the tests.

Check the skipped count. Synthetic tests cover batch IDs and failure recovery, forced cuts, sample offsets, blank handling, impossible CTC paths, source-text invariants, a mixed-language retry with two real boundaries, conflicting speakers, nested intervals, evaluation metrics, privacy, stale inputs, changed settings and checkpoint corruption. The tensor suite checks one versus two clips using tiny freshly initialized models. Those tests establish mechanics only.

## Public API tests

`tests/test_asr_api.py` exercises loading, reuse, batch overrides, VAD, progress, mixed language estimates, round-trip JSON, direct session handoff and error handling without downloads. `tests/test_public_native.py` creates a temporary, synthetic local model directory. It invokes the actual loader, tensor generation and batching on CPU and checks rejection of a damaged checkpoint. Its miniature neural networks are randomly initialized and its test manifest is scoped to the fixture. Never pass a test digest into a real model loader.

Run `python examples/reuse_model.py --help` to see the standalone smoke test. On the T4 run the ASR-only check from [the deployment guide](AWS_DEPLOYMENT.md) before the full pipeline. Time the initial load separately from both recordings. Do not compare inference from different recordings as if the only change were model warm-up.

## Recovery and failure tests

`tests/test_recovery.py` runs real worker processes on synthetic audio. It covers resume at a failed window, invalidation, damaged window files, both failure policies, batch isolation, termination signals, a killed parent, a killed worker and replay of incomplete sessions. `tests/test_errors.py` checks messages, exit codes and the independent capacity checks. It also fails when a new value is placed in a raised message without review. `tests/test_review.py` runs the review page's script with Node or the macOS JavaScript engine.

`tests/test_worker_integration.py` needs PyTorch and Transformers. It creates a miniature random model in a temporary directory and runs the command line with the built-in recognizer in real workers. The shipped lock must reject that model, so the tests pin it in a temporary copy of the package. They also check that the tested package itself did not change. Never copy that approach outside a test, and never commit a generated model or lock. The three classes take about 20 to 40 seconds each and can run in parallel.

```bash
cd tests
for name in BuiltInRecognizerTests CrashRecoveryTests PartialSessionTests; do
  PYTHONPATH=../src python -m unittest -v test_worker_integration.$name &
done
wait
```

`tests/fixtures/release-0.3.0` was written by the released 0.3.0 code from one second of synthetic audio. Keep it unchanged to prove that older artifacts still load.

`examples/stability.py` processes recordings many times with one loaded model. `test_worker_integration.py` runs it with the miniature model. See the [deployment guide](AWS_DEPLOYMENT.md#test-the-stability) for the real one.

Test classes are independent, so the slower ones can run at the same time, for example `python -m unittest test_recovery.PolicyTests` from `tests/`. The deployment tests need `flock` and are skipped on macOS.

## Language, timing and speaker tests

| File | What it covers |
|---|---|
| `tests/test_scripts.py` | Letters per language, the decoder filter in real greedy decoding, numerical guard order, finished batch rows, flags across resume and replay, and cache keys |
| `tests/test_word_times.py` | Weak words, letters that the model lacks, window edges, runs with numbers, punctuation, and that strict timing gives the earlier result. Both alignment routes get the same cases |
| `tests/test_language_tags.py` | Tags such as `<hi>` in the source text, the conversation, the review flags, the error rates and a window with nothing else |
| `tests/test_speakers.py` | The separate library. A stand-in package proves that only the speaker worker imports it, that its version invalidates the stage, and that a missing library stops the run before any stage |
| `tests/test_quiet_speech.py` | A voice far below the main one, short replies in long silence, edges, sounds without words, flags, restart and replay |
| `tests/test_replay.py` | A replay reports its own findings, keeps those about the text and keeps remarks by people |
| `tests/test_jobs.py` | Job states, duplicates, simultaneous submissions, recovery, cancellation and privacy of the queue |
| `tests/test_service.py` | The worker in real processes that crash, hang, run out of memory, lose the GPU, meet a full disk, are stopped or are killed. Also the verdict of the stability tool |
| `tests/test_conversation.py` | Lines for reading, short replies, ties, long silences, missing intervals and verification of the exported file |

These tests use synthetic input. They show that the rules hold, not that times or speakers are correct on real speech. See the [validation record](VALIDATION.md) for the runs on public recordings.

## Real model tests

Follow [the AWS runbook](AWS_DEPLOYMENT.md) or use the same commands without Docker in an isolated, compatible environment. To test alignment without the gated speaker weights run the following command after provisioning the two CTC models.

```bash
parrotletx run ~/parrotlet/sambhu1.wav --chunks ~/parrotlet/sambhu1.json \
  --models ./models --device cpu --languages hi en --no-diarize --out runs/alignment-1
```

Do not report an ASR accuracy gain from replaying frozen text. Real inference results must identify which stages ran and which used checkpoints. Repeated runs with `--resume` test restart behavior. New directories are needed for honest throughput comparisons.

## Human reference format

Create one private reference JSON per audio file. Use an independently checked transcript and recording-local anonymous labels. Include the normalized audio SHA-256 from your pairing manifest if available. Do not create gold references from the predictions being evaluated. Here is a synthetic example.

```json
{
  "transcript": "Good morning",
  "critical_phrases": ["Good morning"],
  "speaker_turns": [
    {"start_seconds": 0.2, "end_seconds": 1.6, "speaker_id": "voice-A"}
  ],
  "words": [
    {"text": "Good", "speaker_id": "voice-A", "start_seconds": 0.2, "end_seconds": 0.6},
    {"text": "morning", "speaker_id": "voice-A", "start_seconds": 0.8, "end_seconds": 1.6}
  ]
}
```

Only `transcript` is required. When providing `words`, include every whitespace-separated token in order and omit timing fields on unlabeled words. Provide complete reference turns to score speakers. Speaker metrics require SciPy.

```bash
parrotletx evaluate runs/test/session.json private/reference.json
parrotletx compare runs/control/session.json runs/test/session.json
```

- WER is Levenshtein edit distance divided by reference word count. Strict uses whitespace tokens. Normalized uses NFC, case folding and punctuation separation, and ignores invisible characters such as the joiners of Indian scripts. CER uses concatenated normalized Unicode code points. An empty reference produces null rates and separate insertion counts.
- Critical phrase counts are exact token checks. Independently inspect medication, dose, unit, negation and speaker errors.
- Boundary errors use exact matched text blocks, summarized by median and 95th percentile in milliseconds. A match count must accompany errors. Repeated phrases can match the wrong occurrence and require human review.
- DER uses optimal one-to-one label assignment by overlap, zero collar and overlapping speech included. Speaker accuracy on text matches counts unassigned words with a labeled reference as errors. Always report the denominator.
- Compare reports paired output disagreement, not ground truth. Confirm identical windows for batch comparisons. Use `failure_policy: strict` for every benchmark. `timed_fraction` is coverage, not accuracy. `weak_timing_fraction` tells how much of it rests on weak evidence, and only reference word times give a timing error. Both reports include `failed_windows`, and any nonzero value rules the run out of accuracy or speed claims. Evaluate separate Hindi, English, Hinglish, Kannada and Kannada-English sets. Add quiet replies, background noise, long continuous speech, many speakers and silence. Separate tuning calls from held-out calls.
