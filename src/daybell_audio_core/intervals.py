"""Pure interval operations; timestamps are absolute seconds."""
from collections import defaultdict
from collections.abc import Iterable, Mapping

def overlap_seconds(start_a, end_a, start_b, end_b):
    """Return non-negative overlap duration between two intervals."""
    return max(0.0, min(float(end_a), float(end_b)) - max(float(start_a), float(start_b)))

def merge_speaker_turns(turns: Iterable[Mapping], max_gap_seconds: float = 0.15) -> list[dict]:
    """Merge overlapping/nearby turns belonging to the same speaker."""
    if max_gap_seconds < 0:
        raise ValueError("max_gap_seconds must not be negative")
    grouped = defaultdict(list)
    for turn in turns:
        start, end = float(turn["start"]), float(turn["end"])
        if start >= 0 and end > start:
            grouped[str(turn["speaker"])].append((start, end))
    result = []
    for speaker, spans in grouped.items():
        spans.sort()
        current_start = current_end = None
        for start, end in spans:
            if current_start is None:
                current_start, current_end = start, end
            elif start <= current_end + max_gap_seconds:
                current_end = max(current_end, end)
            else:
                result.append({"speaker": speaker, "start": current_start, "end": current_end})
                current_start, current_end = start, end
        if current_start is not None:
            result.append({"speaker": speaker, "start": current_start, "end": current_end})
    return sorted(result, key=lambda x: (x["start"], x["end"], x["speaker"]))
