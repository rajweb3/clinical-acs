# Model specifications

The source of truth is [models.lock.json](../src/parrotletx/models.lock.json). Verification covers selected file sizes, LFS SHA-256 values, Git object identifiers for small repository files and an independently checked SHA-256 digest of the ASR prompt source. Treat the lockfile and provisioning source as trusted release inputs. File identities enforce the chosen revision. They do not grant usage rights.

| Key | Model and local purpose | Pinned revision |
|---|---|---|
| `parrotlet` | [Eka Care Parrotlet-a 2.5 Pro](https://huggingface.co/ekacare/parrotlet-a-2.5-pro) for medical speech transcription | `520dad753507b5480cccb3d5f6709c05fc5b2485` |
| `hi` | [Hindi wav2vec2](https://huggingface.co/theainerd/Wav2Vec2-large-xlsr-hindi) | `3020b7d543a987afd986f1a5a241d47c588fe865` |
| `en` | [English wav2vec2](https://huggingface.co/facebook/wav2vec2-base-960h) | `22aad52d435eb6dbaf354bdad9b0da84ce7d6156` |
| `kn` | [Kannada wav2vec2](https://huggingface.co/amoghsgopadi/wav2vec2-large-xlsr-kn) | `8fe9e06a881196a2f6d0a4104a1d46f67d4b9cad` |
| `voxlingua` | [SpeechBrain VoxLingua107](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) for optional CPU language estimates | `0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9` |
| `pyannote` | [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1), local gated diarizer | `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee` |
| `nemotron` | [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization), optional speaker model | `52a432672732425e4c19765b9fec9b5810e6f4ba` |

The [Silero](https://github.com/snakers4/silero-vad) model is supplied by the pinned `silero-vad==6.2.0` wheel. Keep the accompanying licenses with any redistribution. The Parrotlet model card links separate Health AI Developer Foundations terms. Review terms for every model before commercial use. The tests establish technical behavior only.

The optional SpeechBrain 1.1.2 detector uses about 85 MB of separate classifier and embedding weights. Its ECAPA architecture follows the [pinned configuration](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa/blob/0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9/hyperparams.yaml). Only the two checked state dictionaries and label table are loaded. The application does not execute the repository YAML. Keep it disabled for routine transcription. See [observed limitations](VALIDATION.md).

## Offline asset layout

Store each snapshot under `MODELS/<key>/`. A read-only `--asr-dir` can point directly at an existing verified snapshot with encoder, decoder and projector subdirectories. Explicit `fetch` retrieves only locked files. `verify` recomputes identities. Do not edit an original snapshot to fix an error. Provision a fresh directory and retain the control. A changed release needs review and a new lock.

## Inference behavior

- **Parrotlet** accepts 16 kHz mono audio. Reject slices over 30 seconds. The [model interface](https://huggingface.co/ekacare/parrotlet-a-2.5-pro/blob/main/modelling_speech-llm.py) supplies the prompt. The local loader checks its source digest, parses a literal and never executes the Python file. It loads the encoder and projector with strict state checks and the decoder from the local safe tensors. FP32 acoustic layers feed BF16 decoder embeddings. Prompt positions, decoder EOS and padding follow the tested model interface. Native generation uses one fixed-width feature batch and an attention mask for the entire projected context. Greedy generation uses a 1.2 repetition penalty and 256-token default cap. The model sometimes writes a language tag such as `<hi>` as normal text at the start of a window. Empty text, non-finite scores or reaching the limit without EOS fail the stage under the default policy, or become explicit failed intervals under `failure_policy: partial`.
- **Alignment** uses local CTC emissions. The CTC blank identifiers are 63 for Hindi, 0 for English and 100 for Kannada. The loader checks the tokenizer against the model. A missing SpecAugment masking vector on the English checkpoint is permitted only for evaluation mode. Missing production weights or shape conflicts fail. Frame conversion uses the convolutional receptive field and stride. The minimum of per-token mean probabilities is a conservative evidence score, not a calibrated probability of correct timing. Repeated frames, nonzero blanks and repeated labels have separate tests.
- **Mixed scripts** use configured vocabulary coverage and language priority. Retry fully representable secondary spans only inside two acceptable primary boundaries. Marker tokens, unsupported numbers, weak boundaries and other ambiguous phrases can remain untimed. Marathi and Telugu ASR support does not imply corresponding alignment support.
- **Speech detection** uses Silero with its default threshold. The optional check for quiet voices runs the same model on amplified pieces of 3 seconds. Silero ignores speech shorter than 250 ms, so a very short reply that stands alone in silence can still be missed.
- **Script lock** is optional. At each decoding step it removes every token that contains a letter outside the selected languages, after the check for non-finite scores. It removes 98,839 of 262,148 tokens for English, 85,085 for Hindi with English and 97,539 for Kannada with English. Latin letters, digits, punctuation and symbols always remain. Single bytes of longer characters are removed too, so rare letters without a token of their own cannot be written. For Hindi these are letters that standard Hindi does not use. For Kannada the main one is the nukta dot, which did not occur in 5,454 words of public Kannada text. Decoding is greedy, so a window whose text already uses only allowed letters does not change.
- **Extended word timing** is optional. It keeps the time of a word whose lowest letter score is below `min_token_score` and marks it as weak. It also lets the edge of a window bound a run of English words, and lets a run contain numbers or markers. Those stay untimed. The Hindi model has no output for ॉ, ऑ, ः, ॅ, ळ, ञ and ङ. In a word where at least half of the letters are known, such a letter takes the unknown token of the model, and the word is always marked as weak. This applies only to letters of the main script of the model. The Kannada model also knows eight Latin letters, and an English word must still go to the English model.
- **Speakers** use whole-recording regular and exclusive output. A time shared by two voices remains ambiguous. Automatic speaker count is the baseline. A supplied count is an experimental control. Never persist voice embeddings in the session.

### Nemotron speaker model

Select it with `diarization: nemotron`. It needs three files of about 397 MB in total, no access request and no Python from its repository. It uses 99 million parameters, finds up to eight speakers and reports activity every 10 ms. It splits long recordings itself, so memory grows slowly with length. There is no setting for a known number of speakers, and `num_speakers` is rejected.

The model class exists only in Transformers 5.18 and later. The recognizer needs a version below 5. The newer library therefore goes into a directory of its own, which only the speaker worker reads. The Docker image contains it. Elsewhere, install it once with the same Python that runs ParrotletX, version 3.11 or later. The directory contains compiled files for that version only.

```bash
python -m pip install --no-deps --target ~/speaker-libs -r deploy/speaker.lock
export PARROTLETX_SPEAKER_LIBS=~/speaker-libs
parrotletx fetch --models ./models nemotron
```

`doctor` checks the directory for a profile that selects this model. A run fails before recognition when the library is missing or too old. The version is recorded in `provenance.speaker_runtime` and is part of the speaker stage's cache key. Anyone who can write to that directory can run code in the worker, so protect it like the installation itself.

The model card names the OpenMDW 1.1 license and commercial use. The owner still has to confirm the terms before deployment.

### Target environment

For a deployment build, the lock targets Linux x86-64, Python 3.11, PyTorch and torchaudio 2.9.1, torchcodec 0.9.0 and Transformers 4.57.3. The earlier successful EC2 test used CUDA 12.6 wheels. The new PyPI lock resolves CUDA 12.8 libraries, so verify the driver and run a fresh parity benchmark before promotion.
