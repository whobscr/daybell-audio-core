"""Shared deterministic audio diarization algorithms for DayBell."""
from .attribution import attribute_segments, build_speaker_annotations
from .channels import match_channel_speakers, merge_channel_annotations
from .config import AudioCoreConfig
from .deduplication import deduplicate_cross_channel_segments
from .embeddings import cosine_similarity, normalize_embedding
from .intervals import merge_speaker_turns, overlap_seconds
from .labels import normalize_speaker_labels
from .smoothing import smooth_isolated_speaker_flips

__version__ = "0.1.1"
__all__ = [
    "AudioCoreConfig", "attribute_segments", "build_speaker_annotations",
    "cosine_similarity", "deduplicate_cross_channel_segments",
    "match_channel_speakers", "merge_channel_annotations", "merge_speaker_turns",
    "normalize_embedding", "normalize_speaker_labels", "overlap_seconds",
    "smooth_isolated_speaker_flips",
]
