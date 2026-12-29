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
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

Check the skipped count. Synthetic tests cover batch IDs and failure recovery, forced cuts, sample offsets, blank handling, impossible CTC paths, source-text invariants, a mixed-language retry with two real boundaries, conflicting speakers, nested intervals, evaluation metrics, privacy, stale inputs, changed settings and checkpoint corruption. The tensor suite checks one versus two clips using tiny freshly initialized models. Those tests establish mechanics only.

## Public API tests

`tests/test_asr_api.py` exercises loading, reuse, batch overrides, VAD, progress, mixed language estimates, round-trip JSON, direct session handoff and error handling without downloads. `tests/test_public_native.py` creates a temporary, synthetic local model directory. It invokes the actual loader, tensor generation and batching on CPU and checks rejection of a damaged checkpoint. Its miniature neural networks are randomly initialized and its test manifest is scoped to the fixture. Never pass a test digest into a real model loader.

Run `python examples/reuse_model.py --help` to see the standalone smoke test. On the T4 run the ASR-only check from [the deployment guide](AWS_DEPLOYMENT.md) before the full pipeline. Time the initial load separately from both recordings. Do not compare inference from different recordings as if the only change were model warm-up.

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

- WER is Levenshtein edit distance divided by reference word count. Strict uses whitespace tokens. Normalized uses NFC, case folding and punctuation separation. CER uses concatenated normalized Unicode code points. An empty reference produces null rates and separate insertion counts.
- Critical phrase counts are exact token checks. Independently inspect medication, dose, unit, negation and speaker errors.
- Boundary errors use exact matched text blocks, summarized by median and 95th percentile in milliseconds. A match count must accompany errors. Repeated phrases can match the wrong occurrence and require human review.
- DER uses optimal one-to-one label assignment by overlap, zero collar and overlapping speech included. Speaker accuracy on text matches counts unassigned words with a labeled reference as errors. Always report the denominator.
- Compare reports paired output disagreement, not ground truth. Confirm identical windows for batch comparisons. Evaluate separate Hindi, English, Hinglish, Kannada and Kannada-English sets. Add quiet replies, background noise, long continuous speech, many speakers and silence. Separate tuning calls from held-out calls.
