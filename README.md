# daybell-audio-core

Shared, model-agnostic algorithms for DayBell speaker attribution and transcript reconciliation.

The package deliberately does **not** load models or process audio. Callers provide timestamped diarization turns, transcript segments, and (optionally) ECAPA embeddings. The same deterministic code can then run in DayBell Windows and PersonalHub.

## Install

```bash
pip install .
```

## Quick start

```python
from daybell_audio_core import AudioCoreConfig, attribute_segments

segments, diagnostics = attribute_segments(
    segments=[{"start": 1.0, "end": 2.0, "text": "Hello"}],
    turns=[{"speaker": "SPEAKER_00", "start": 0.8, "end": 2.2}],
    config=AudioCoreConfig(),
)
```

See the API docstrings and tests for the channel reconciliation API.

## Design boundary

Included: interval arithmetic, conservative segment-to-speaker attribution, isolated-flip smoothing, stable speaker labels, cosine/mutual-best cross-channel matching, turn merging, transcript deduplication, and structured diagnostics.

Excluded: Pyannote/SpeechBrain/Whisper inference, VAD, audio decoding/resampling, Torch/CUDA, persistence, queues, HTTP APIs, and UI.

## Compatibility

Python 3.10+. Runtime dependency-free. Configuration defaults are explicit and versioned; tune them against a shared golden-recording corpus before changing production behavior.
