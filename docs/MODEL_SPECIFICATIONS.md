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

The [Silero](https://github.com/snakers4/silero-vad) model is supplied by the pinned `silero-vad==6.2.0` wheel. Keep the accompanying licenses with any redistribution. The Parrotlet model card links separate Health AI Developer Foundations terms. Review terms for every model before commercial use. The tests establish technical behavior only.

The optional SpeechBrain 1.1.2 detector uses about 85 MB of separate classifier and embedding weights. Its ECAPA architecture follows the [pinned configuration](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa/blob/0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9/hyperparams.yaml). Only the two checked state dictionaries and label table are loaded. The application does not execute the repository YAML. Keep it disabled for routine transcription. See [observed limitations](VALIDATION.md).

## Offline asset layout

Store each snapshot under `MODELS/<key>/`. A read-only `--asr-dir` can point directly at an existing verified snapshot with encoder, decoder and projector subdirectories. Explicit `fetch` retrieves only locked files. `verify` recomputes identities. Do not edit an original snapshot to fix an error. Provision a fresh directory and retain the control. A changed release needs review and a new lock.

## Inference behavior

- **Parrotlet** accepts 16 kHz mono audio. Reject slices over 30 seconds. The [model interface](https://huggingface.co/ekacare/parrotlet-a-2.5-pro/blob/main/modelling_speech-llm.py) supplies the prompt. The local loader checks its source digest, parses a literal and never executes the Python file. It loads the encoder and projector with strict state checks and the decoder from the local safe tensors. FP32 acoustic layers feed BF16 decoder embeddings. Prompt positions, decoder EOS and padding follow the tested model interface. Native generation uses one fixed-width feature batch and an attention mask for the entire projected context. Greedy generation uses a 1.2 repetition penalty and 256-token default cap. Empty text, non-finite scores or reaching the limit without EOS fail the stage under the default policy, or become explicit failed intervals under `failure_policy: partial`.
- **Alignment** uses local CTC emissions. The CTC blank identifiers are 63 for Hindi, 0 for English and 100 for Kannada. The loader checks the tokenizer against the model. A missing SpecAugment masking vector on the English checkpoint is permitted only for evaluation mode. Missing production weights or shape conflicts fail. Frame conversion uses the convolutional receptive field and stride. The minimum of per-token mean probabilities is a conservative evidence score, not a calibrated probability of correct timing. Repeated frames, nonzero blanks and repeated labels have separate tests.
- **Mixed scripts** use configured vocabulary coverage and language priority. Retry fully representable secondary spans only inside two acceptable primary boundaries. Marker tokens, unsupported numbers, weak boundaries and other ambiguous phrases can remain untimed. Marathi and Telugu ASR support does not imply corresponding alignment support.
- **Speakers** use whole-recording regular and exclusive output. A time shared by two voices remains ambiguous. Automatic speaker count is the baseline. A supplied count is an experimental control. Never persist voice embeddings in the session.

For a deployment build, the lock targets Linux x86-64, Python 3.11, PyTorch and torchaudio 2.9.1, torchcodec 0.9.0 and Transformers 4.57.3. The earlier successful EC2 test used CUDA 12.6 wheels. The new PyPI lock resolves CUDA 12.8 libraries, so verify the driver and run a fresh parity benchmark before promotion.
