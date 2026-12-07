"""Map transcript segments to diarization turns with explainable decisions."""
from collections import defaultdict
import math
from collections.abc import Iterable, Mapping
from .config import AudioCoreConfig
from .intervals import overlap_seconds
from .smoothing import smooth_isolated_speaker_flips

def attribute_segments(segments: Iterable[Mapping], turns: Iterable[Mapping],
                       config: AudioCoreConfig | None = None):
    """Return copied segments and diagnostics: assigned/no_overlap/insufficient_coverage/ambiguous."""
    cfg = config or AudioCoreConfig()
    valid = []
    for turn in turns:
        start, end = float(turn["start"]), float(turn["end"])
        if (math.isfinite(start) and math.isfinite(end)
                and start >= 0 and end > start and turn.get("speaker") is not None):
            valid.append({"speaker": str(turn["speaker"]), "start": start, "end": end})
    result, diagnostics = [], []
    for index, source in enumerate(segments):
        row = dict(source)
        start, end = float(row["start"]), float(row["end"])
        duration = end - start
        if (not math.isfinite(start) or not math.isfinite(end)
                or start < 0 or duration <= 0):
            raise ValueError(f"Invalid segment interval at index {index}")
        overlaps = defaultdict(float)
        for turn in valid:
            amount = overlap_seconds(start, end, turn["start"], turn["end"])
            if amount:
                overlaps[turn["speaker"]] += amount
        ranked = sorted(overlaps.items(), key=lambda x: -x[1])  # stable: preserve diarization turn order for ties
        if not ranked:
            row.update(speaker_key=None, speaker_overlap_ratio=None)
            diagnostics.append({"segment_index": index, "decision": "no_overlap", "candidates": []})
            result.append(row)
            continue
        key, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        coverage, margin = min(1.0, best/duration), (best-second)/duration
        if coverage < cfg.min_speaker_coverage:
            decision, assigned = "insufficient_coverage", None
        elif margin < cfg.ambiguity_margin:
            decision, assigned = "ambiguous", None
        else:
            decision, assigned = "assigned", key
        row["speaker_key"] = assigned
        row["speaker_overlap_ratio"] = coverage if assigned else None
        diagnostics.append({
            "segment_index": index, "decision": decision, "speaker_key": assigned,
            "coverage": coverage, "margin": margin, "best_candidate": key,
            "best_overlap_seconds": best, "second_overlap_seconds": second,
            "candidates": [{"speaker_key": k, "overlap_seconds": v,
                            "coverage": min(1.0, v/duration)} for k, v in ranked],
        })
        result.append(row)
    if cfg.smoothing_enabled:
        result, smooth_diag = smooth_isolated_speaker_flips(
            result, cfg.smoothing_max_gap_seconds, cfg.smoothing_max_coverage)
        diagnostics.extend({"segment_index": x["segment_index"], **x}
                           for x in smooth_diag if x["decision"] == "smoothed_isolated_flip")
    return result, diagnostics

def build_speaker_annotations(turns: Iterable[Mapping], exclusive_turns: Iterable[Mapping],
                              segments: Iterable[tuple[float, float, str]],
                              config: AudioCoreConfig | None = None):
    """Build PersonalHub-compatible speakers/turns/assignments plus diagnostics."""
    cfg = config or AudioCoreConfig()
    valid_turns = [
        {"speaker": str(x["speaker"]), "start": float(x["start"]), "end": float(x["end"])}
        for x in turns
        if math.isfinite(float(x["start"])) and math.isfinite(float(x["end"]))
        and float(x["start"]) >= 0 and float(x["end"]) > float(x["start"])
    ]
    first, last, counts = {}, {}, {}
    for turn in valid_turns:
        key = turn["speaker"]
        first[key] = min(first.get(key, turn["start"]), turn["start"])
        last[key] = max(last.get(key, turn["end"]), turn["end"])
        counts[key] = counts.get(key, 0) + 1
    ordered = sorted(first, key=lambda x: (first[x], x))
    speakers = [{"speaker_key": key, "display_name": f"Спикер {i+1}",
                 "first_seen_seconds": first[key], "last_seen_seconds": last[key],
                 "turn_count": counts[key]} for i, key in enumerate(ordered)]
    exclusive = [{"speaker": str(x["speaker"]), "start": float(x["start"]), "end": float(x["end"])}
                 for x in exclusive_turns if str(x["speaker"]) in first
                 and math.isfinite(float(x["start"])) and math.isfinite(float(x["end"]))
                 and float(x["start"]) >= 0 and float(x["end"]) > float(x["start"])]
    words = [{"start": a, "end": b, "text": text} for a, b, text in segments]
    assigned, diagnostics = attribute_segments(words, exclusive, cfg)
    assignments = [{"speaker_key": x.get("speaker_key"),
                    "overlap_ratio": x.get("speaker_overlap_ratio")} for x in assigned]
    return {"speakers": speakers, "turns": valid_turns,
            "assignments": assignments, "diagnostics": diagnostics}
