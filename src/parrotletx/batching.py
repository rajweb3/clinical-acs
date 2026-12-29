from .schema import Chunk, RATE


def transcribe_windows(audio, windows, asr, batch_size=1):
    if not 1 <= batch_size <= asr.max_batch_size:
        raise ValueError("Batch size exceeds the provider capability")
    previous = 0
    for span in windows:
        if span.start < previous or span.end > len(audio) or span.end-span.start > 30*RATE:
            raise ValueError("Invalid or overlapping window")
        previous = span.end
    chunks = []
    for index in range(0, len(windows), batch_size):
        group = windows[index:index+batch_size]
        items = {f"c{i:03}": span for i, span in enumerate(group, index+1)}
        outputs = asr.transcribe_batch({k: audio[s.start:s.end] for k, s in items.items()})
        if set(items) != set(outputs):
            raise ValueError("ASR returned missing or unexpected IDs")
        for key, span in items.items():
            if not isinstance(outputs[key], str) or not outputs[key].strip():
                raise ValueError(f"Missing transcript for {key}")
            chunks.append(Chunk(key, span, outputs[key]))
    return chunks
