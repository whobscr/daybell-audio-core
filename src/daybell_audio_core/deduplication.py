"""Conservative cross-channel duplicate transcript segment removal."""
import re
from collections.abc import Iterable, Mapping

from .config import AudioCoreConfig
from .intervals import overlap_seconds


def normalize_text(value):
    return re.sub(r"\W+", " ", str(value or "").casefold(), flags=re.UNICODE).strip()


def deduplicate_cross_channel_segments(
    segments: Iterable[Mapping],
    config: AudioCoreConfig | None = None,
):
    """Drop same-speaker overlaps across channels; unknown speakers stay separate."""
    cfg = config or AudioCoreConfig()
    ordered = sorted(
        (dict(item) for item in segments),
        key=lambda item: (float(item["start"]), float(item["end"])),
    )
    kept, removed = [], 0
    for row in ordered:
        text = normalize_text(row.get("text", ""))
        duplicate = None
        # None is intentionally not an identity: two unattributed utterances
        # must never be merged solely because their text and times happen to match.
        if text and row.get("_source_channel") is not None and row.get("speaker_key") is not None:
            for index in range(len(kept) - 1, -1, -1):
                previous = kept[index]
                if float(row["start"]) - float(previous["end"]) > cfg.deduplication_max_gap_seconds:
                    break
                if (
                    previous.get("_source_channel") == row.get("_source_channel")
                    or previous.get("speaker_key") != row.get("speaker_key")
                    or normalize_text(previous.get("text", "")) != text
                ):
                    continue
                shortest = min(
                    float(row["end"]) - float(row["start"]),
                    float(previous["end"]) - float(previous["start"]),
                )
                if shortest <= 0:
                    continue
                overlap = overlap_seconds(
                    row["start"], row["end"], previous["start"], previous["end"]
                )
                if overlap / shortest >= cfg.deduplication_overlap_ratio:
                    duplicate = index
                    break
        if duplicate is None:
            kept.append(row)
        else:
            removed += 1
            if float(row.get("speaker_overlap_ratio") or 0) > float(
                kept[duplicate].get("speaker_overlap_ratio") or 0
            ):
                kept[duplicate] = row
    for row in kept:
        row.pop("_source_channel", None)
    return kept, removed
