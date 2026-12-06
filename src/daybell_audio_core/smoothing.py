"""Conservative correction of isolated word-level speaker flips."""
from collections.abc import Iterable, Mapping

def smooth_isolated_speaker_flips(segments: Iterable[Mapping], max_gap_seconds=0.45,
                                  max_current_coverage=0.65):
    """Correct a single intervening label only when both adjacent labels agree."""
    if max_gap_seconds < 0 or not 0 <= max_current_coverage <= 1:
        raise ValueError("Invalid smoothing thresholds")
    rows = sorted((dict(x) for x in segments), key=lambda x: (float(x["start"]), float(x["end"])))
    diagnostics = []
    for i in range(1, len(rows) - 1):
        previous, current, following = rows[i-1:i+2]
        left, old, right = previous.get("speaker_key"), current.get("speaker_key"), following.get("speaker_key")
        reason = "not_isolated_flip"
        if left and right and left == right and old not in (None, left):
            gap_left = float(current["start"]) - float(previous["end"])
            gap_right = float(following["start"]) - float(current["end"])
            coverage = float(current.get("speaker_overlap_ratio") or 0)
            if gap_left > max_gap_seconds or gap_right > max_gap_seconds:
                reason = "gap_too_large"
            elif coverage >= max_current_coverage:
                reason = "current_label_confident"
            else:
                current["speaker_key"] = left
                current["speaker_overlap_ratio"] = max(
                    float(previous.get("speaker_overlap_ratio") or 0),
                    float(following.get("speaker_overlap_ratio") or 0))
                current["speaker_assignment_smoothed"] = True
                reason = "smoothed_isolated_flip"
        diagnostics.append({"segment_index": i, "decision": reason})
    return rows, diagnostics
