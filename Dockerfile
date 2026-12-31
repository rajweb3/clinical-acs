FROM python:3.11-slim-bookworm
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 HOME=/tmp HF_HOME=/tmp/hf HF_HUB_DISABLE_TELEMETRY=1 \
    PYANNOTE_METRICS_ENABLED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY deploy/runtime.lock /app/
RUN python -m pip install --only-binary=:all: -r runtime.lock && python -m pip check
# The optional speaker model needs a newer Transformers than the recognizer. Only the speaker
# worker reads this directory.
ENV PARROTLETX_SPEAKER_LIBS=/opt/speaker
COPY deploy/speaker.lock /app/
RUN python -m pip install --only-binary=:all: --no-deps --target /opt/speaker -r speaker.lock
COPY pyproject.toml LICENSE-BSD-2-Clause.txt NOTICE.txt ./
COPY src ./src
COPY configs ./configs
COPY examples/reuse_model.py examples/stability.py ./examples/
RUN python -m pip install --no-deps . && python -m pip check \
    && python -c "from pyannote.audio import Pipeline; from transformers import Wav2Vec2ForCTC, WhisperFeatureExtractor; from silero_vad import load_silero_vad; load_silero_vad()" \
    && PYTHONPATH=/opt/speaker python -c "from transformers import AutoProcessor, Nemotron3DiarizationForAudioFrameClassification"
USER 10001:10001
ENTRYPOINT ["parrotletx"]
CMD ["--help"]
