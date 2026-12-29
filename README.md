# ParrotletX | Python starter

This is a modular library for offline experiments. The command line validates a WAV and its existing chunk JSON. Inference uses the Python API with locally supplied models. The project contains no weights, credentials, recordings or installer for GPU libraries.

## Local checks

Use Python 3.10 or later, NumPy and the FFmpeg executable. From this directory in a compatible environment, run the following commands.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -m unittest discover -s tests -v
python3 -m parrotletx ~/parrotlet/sambhu1.wav ~/parrotlet/sambhu1.json
python3 -m parrotletx ~/parrotlet/sambhu2.wav ~/parrotlet/sambhu2.json
```

The last two commands read files without changing them. They print timing coverage, marker counts and oversize IDs. A successful check only confirms that the chunks fit the waveform. Confirm source identity separately.

## Add model providers

Pass locally provisioned models from the caller. The core has no automatic model download or model loader. The example functions below show where the stages connect.

```python
import parrotletx as px

def transcribe_new(audio, silero, get_speech_timestamps, loaded_asr):
    vad = px.SileroVAD(silero, get_speech_timestamps)
    return px.transcribe(audio, vad, px.ParrotletASR(loaded_asr), batch_size=1)

def time_existing(audio, chunks, processor, acoustic_model, calibrated_floor):
    provider = px.Wav2Vec2Aligner(processor, acoustic_model, min_score=calibrated_floor)
    return px.align(audio, chunks, px.AlignmentRouter([provider]))

def identify_speakers(audio, community_pipeline):
    return px.PyannoteDiarizer(community_pipeline).diarize(audio)

def join(words, timeline):
    assigned = px.assign_word_speakers(words, timeline)
    return px.group_turns(assigned)
```

To skip ASR, call `px.load_audio(wav_path)` then `px.load_chunks(json_path, len(audio))`. Supply the returned chunks to the timing stage. An aligner receives a window and its original bounds. Its word times must be absolute sample indices. Attach speaker labels from full-recording diarization only after alignment. Preserve the original chunk text for display. The caller owns model lifetimes and serialization. On a single GPU, release the previous model before loading the next one.

## Limits of the starter

- The wrapper expects a preloaded model with a working single-waveform transcribe method. A custom loader can implement the ASR protocol if its decoder needs separate preprocessing or precision controls.
- Real batched execution requires an adapter that implements it. The bundled Parrotlet wrapper accepts one waveform. The batch scheduler checks capability and preserves IDs.
- For wav2vec2 use a matching local character CTC processor and model with a valid blank token. The router checks vocabulary in caller-selected order. It does not infer language, transliterate, expand digits or splice mixed-language alignments. Unsupported windows retain every raw word without word times. Marker tokens are flagged. The CTC path uses the model stride as an approximate frame clock. Calibrate offsets and score thresholds with labeled speech.
- The pyannote adapter expects the Community-1 output interface. Overlapping voices and weak evidence remain unlabeled. Neither a voice identity nor a clinician role is inferred.
- The supplied CPU tests use synthetic waveforms, scores, regions and provider doubles. Real weights, GPU inference, transcript accuracy and speaker accuracy require separate validation. Clinical use requires review.
- Configuration loading, a persistent stage runner and clinical record export remain design targets. See the accompanying architecture document for the roadmap.
