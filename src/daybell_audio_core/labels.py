"""Stable recording-local speaker label normalization."""
from collections.abc import Iterable, Mapping

def normalize_speaker_labels(turns: Iterable[Mapping], prefix="SPEAKER_", digits=2):
    """Rename raw labels in first-seen order and return (turns, mapping)."""
    if digits < 1:
        raise ValueError("digits must be positive")
    first_seen, rows = {}, []
    for item in turns:
        key, start, end = str(item["speaker"]), float(item["start"]), float(item["end"])
        if start < 0 or end <= start:
            continue
        first_seen[key] = min(first_seen.get(key, float("inf")), start)
        rows.append({"speaker": key, "start": start, "end": end})
    ordered = sorted(first_seen, key=lambda key: (first_seen[key], key))
    mapping = {key: f"{prefix}{i:0{digits}d}" for i, key in enumerate(ordered)}
    result = [{"speaker": mapping[x["speaker"]], "start": x["start"], "end": x["end"]} for x in rows]
    result.sort(key=lambda x: (x["start"], x["end"], x["speaker"]))
    return result, mapping
