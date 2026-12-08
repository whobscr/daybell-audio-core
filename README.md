# daybell-audio-core

Shared, model-agnostic algorithms for DayBell transcript attribution, speaker
identity reconciliation, turn merging, embedding matching and cross-channel
deduplication.

The package does **not** capture audio or run T-One, Whisper, Diart, Pyannote,
SpeechBrain or PyTorch. Model inference and audio buffering remain in host
applications. The same deterministic post-inference code is used by Windows
and PersonalHub.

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

## Compatibility

Python 3.10 and newer. The core is platform-independent and intentionally has
no model-inference, GPU, audio-device or framework dependencies; Windows and
Linux hosts can use the same package and configuration document.

## Processing profiles

`AudioCoreConfig.for_profile(name)` supports three host workflows:

- `tone_streaming`: T-One live streaming;
- `whisper_batch`: live Whisper batches with overlap;
- `recorded_whisper`: Whisper over a completed recording.

The two live profiles currently share the live attribution thresholds, but
remain separately named so they can be tuned independently without changing
recorded-audio semantics. Audio capture, batch overlap, recognizer lifecycle,
partial-text reconciliation and UI stay in Windows.

Recorded defaults preserve PersonalHub behavior:
`min_speaker_coverage=0.50`, `ambiguity_margin=0.10`, and
`cross_channel_similarity_threshold=0.55`. The live profiles use
`live_speaker_coverage=0.35` and `live_ambiguity_margin=0.15`.
DIART's model-specific cluster distance is intentionally host-owned, not part
of the model-agnostic shared configuration.

## Configuration synchronization

`AudioCoreConfig` is the validated algorithm configuration. Exchange the
portable document returned by `create_config_document()`. Apply a local edit
with `update_config_document(document, changes, client_id=...,
updated_at=...)`, then reconcile concurrent edits with
`merge_config_documents(server_document, local_document)`.

Every field has independent metadata: UTC ISO-8601 timestamp, stable
installation client id and change id. Merge ordering is per field. Equal
metadata with conflicting values is resolved by canonical value ordering,
making merge deterministic and commutative. Default values are fallbacks and
never outrank explicit edits. Schema v1 and legacy documents without field
metadata are migrated using fallback ranks; unknown future fields are ignored
on read and are never overwritten by an older client.

Transcript attribution resolves exact equal-overlap ties by canonical diarization
turn order (start, end, speaker), so input iteration order cannot change the result.
Embedding identity and cross-channel matching reject exact threshold or margin
boundaries as ambiguous.

PersonalHub is the authoritative synchronization coordinator. Every Windows
installation must have its own persistent client id. Clients submit only
changed fields and apply the canonical document returned by PersonalHub.
Offline timestamps are retained; the coordinator should clamp client clocks
more than five minutes ahead of server time and record the clamp in diagnostics.
All clients periodically fetch the latest canonical document so settings
changed on another machine propagate automatically.

A configuration document's `algorithm_version` is tracked with its own
timestamp/client/change metadata. Merging equally ranked documents from
different algorithm versions records a `mixed:` provenance value. A subsequent
edit made by the current library version advances that metadata and completes
the migration, so `mixed:` does not remain permanently stuck. Schema-2 partial
documents without per-field metadata are treated as legacy imports: their
explicit values are applied rather than compared with fallback defaults.

## Embedding profiles

For order-independent ECAPA profile updates, persist the serialized exact-decimal
`sum_vector` and `sample_count` returned by `merge_embedding_centroid_state`;
normalize only when comparing via `embedding_centroid`. The accumulator sum is
stored as decimal strings so JSON persistence does not round after each sample.
Existing float sums remain readable, but precision already lost by old updates
cannot be reconstructed. The legacy `merge_embedding_centroid` helper accepts
a normalized centroid and is order-dependent; it emits a deprecation warning,
so new integrations must use the accumulator API. Embeddings with a maximum
absolute component below `1e-12` are rejected as degenerate, preserving the
previous near-zero-vector contract. Candidate keys passed to
`match_embedding_candidates` must be unique stable strings or integers;
duplicate or unstable keys raise `ValueError` rather than producing a
non-deterministic match.

## Design boundary

The core owns deterministic post-inference math and portable configuration.
Hosts own device/audio capture, model loading and inference, model-specific
settings (including DIART cluster distance), persistence and UI. Default speaker
labels remain Russian (`Спикер N`) for PersonalHub compatibility; hosts can
supply `speaker_label_factory` to localize them explicitly.

## Development

```bash
pip install -e ".[dev]"
pytest
```
