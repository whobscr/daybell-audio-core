"""Conservative cross-channel duplicate transcript segment removal."""
import re
from collections.abc import Iterable, Mapping
from .config import AudioCoreConfig
from .intervals import overlap_seconds

def normalize_text(value):
    return re.sub(r"\W+", " ", str(value or "").casefold(), flags=re.UNICODE).strip()

def deduplicate_cross_channel_segments(segments: Iterable[Mapping],
                                      config: AudioCoreConfig | None = None):
    """Drop only same-speaker, same-text overlaps across different source channels."""
    cfg = config or AudioCoreConfig()
    ordered = sorted((dict(x) for x in segments), key=lambda x: (float(x["start"]),float(x["end"])))
    kept, removed = [], 0
    for row in ordered:
        text = normalize_text(row.get("text", ""))
        duplicate = None
        if text and row.get("_source_channel") is not None:
            for i in range(len(kept)-1, -1, -1):
                prev = kept[i]
                if float(row["start"])-float(prev["end"]) > cfg.deduplication_max_gap_seconds:
                    break
                if (prev.get("_source_channel") == row.get("_source_channel")
                    or prev.get("speaker_key") != row.get("speaker_key")
                    or normalize_text(prev.get("text","")) != text):
                    continue
                shortest = min(float(row["end"])-float(row["start"]),
                               float(prev["end"])-float(prev["start"]))
                if shortest <= 0:
                    continue
                overlap = overlap_seconds(row["start"],row["end"],prev["start"],prev["end"])
                if overlap/shortest >= cfg.deduplication_overlap_ratio:
                    duplicate = i
                    break
        if duplicate is None:
            kept.append(row)
        else:
            removed += 1
            if float(row.get("speaker_overlap_ratio") or 0) > float(kept[duplicate].get("speaker_overlap_ratio") or 0):
                kept[duplicate] = row
    for row in kept:
        row.pop("_source_channel", None)
    return kept, removed
