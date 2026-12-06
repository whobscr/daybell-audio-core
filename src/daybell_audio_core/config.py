"""Versioned configuration for deterministic post-inference algorithms."""
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class AudioCoreConfig:
    """Explicit thresholds; validate them against a shared golden-recording corpus."""
    min_speaker_coverage: float = 0.50
    ambiguity_margin: float = 0.10
    smoothing_enabled: bool = True
    smoothing_max_gap_seconds: float = 0.45
    smoothing_max_coverage: float = 0.65
    cross_channel_similarity_threshold: float = 0.55
    cross_channel_similarity_margin: float = 0.08
    turn_merge_gap_seconds: float = 0.15
    deduplication_overlap_ratio: float = 0.50
    deduplication_max_gap_seconds: float = 1.0

    def __post_init__(self):
        for name in ("min_speaker_coverage", "ambiguity_margin", "smoothing_max_coverage",
                     "cross_channel_similarity_threshold", "cross_channel_similarity_margin",
                     "deduplication_overlap_ratio"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in ("smoothing_max_gap_seconds", "turn_merge_gap_seconds",
                     "deduplication_max_gap_seconds"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")

ALGORITHM_VERSION = "1"
