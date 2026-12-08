"""Shared deterministic audio diarization algorithms for DayBell."""
from .attribution import attribute_segments, build_speaker_annotations
from .channels import match_channel_speakers, merge_channel_annotations
from .config import (
    ALGORITHM_VERSION, CONFIG_SCHEMA_VERSION, AudioCoreConfig,
    create_config_document, merge_config_documents, update_config_document,
)
from .deduplication import deduplicate_cross_channel_segments
from .embeddings import (
    cosine_similarity, embedding_centroid, match_embedding_candidates,
    merge_embedding_centroid, merge_embedding_centroid_state, normalize_embedding,
)
from .intervals import merge_speaker_turns, overlap_seconds
from .labels import normalize_speaker_labels
from .smoothing import smooth_isolated_speaker_flips

__version__ = "0.2.0"
__all__ = [
    "ALGORITHM_VERSION", "CONFIG_SCHEMA_VERSION", "AudioCoreConfig",
    "attribute_segments", "build_speaker_annotations", "cosine_similarity",
    "create_config_document", "deduplicate_cross_channel_segments", "embedding_centroid",
    "match_channel_speakers", "match_embedding_candidates", "merge_channel_annotations",
    "merge_config_documents", "merge_embedding_centroid", "merge_embedding_centroid_state",
    "merge_speaker_turns", "normalize_embedding", "normalize_speaker_labels",
    "overlap_seconds", "smooth_isolated_speaker_flips", "update_config_document",
]
