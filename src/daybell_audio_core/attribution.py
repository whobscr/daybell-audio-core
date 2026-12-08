"""Map transcript segments to diarization turns with explainable decisions."""
from collections import defaultdict
import math
from collections.abc import Iterable, Mapping

from .config import AudioCoreConfig
from .intervals import overlap_seconds
from .smoothing import smooth_isolated_speaker_flips


def attribute_segments(segments: Iterable[Mapping], turns: Iterable[Mapping],
                       config: AudioCoreConfig | None = None):
    """Return copied segments and diagnostics.

    Equal-overlap candidates use canonical turn order (start, end, speaker),
    so a zero-margin tie is independent of host iteration order.
    """
    cfg = config or AudioCoreConfig()
    valid = []
    for turn in turns:
        start, end = float(turn["start"]), float(turn["end"])
        if (math.isfinite(start) and math.isfinite(end)
                and start >= 0 and end > start and turn.get("speaker") is not None):
            valid.append({"speaker": str(turn["speaker"]), "start": start, "end": end})
    valid.sort(key=lambda turn: (turn["start"], turn["end"], turn["speaker"]))
    result, diagnostics = [], []
    for index, source in enumerate(segments):
        row = dict(source)
        start, end = float(row["start"]), float(row["end"])
        duration = end - start
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or duration <= 0:
            raise ValueError(f"Invalid segment interval at index {index}")
        parts = defaultdict(list)
        for turn in valid:
            left = max(start, turn["start"])
            right = min(end, turn["end"])
            if right > left:
                parts[turn["speaker"]].append((left, right))
        overlaps = {}
        for speaker, spans in parts.items():
            spans.sort(key=lambda item: (item[0], item[1]))
            covered = []
            current_start = current_end = None
            for left, right in spans:
                if current_start is None:
                    current_start, current_end = left, right
                elif left <= current_end:
                    current_end = max(current_end, right)
                else:
                    covered.append(current_end - current_start)
                    current_start, current_end = left, right
            if current_start is not None:
                covered.append(current_end - current_start)
            overlaps[speaker] = math.fsum(covered)
        ranked = sorted(overlaps.items(), key=lambda item: -item[1])
        if not ranked:
            row.update(speaker_key=None, speaker_overlap_ratio=None)
            diagnostics.append({"segment_index": index, "decision": "no_overlap", "candidates": []})
            result.append(row)
            continue
        key, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        # Normalize small floating-point differences caused by interval
        # fragmentation before applying strict decision boundaries.
        coverage = min(1.0, round(best / duration, 9))
        margin = max(0.0, round((best - second) / duration, 9))
        if coverage <= cfg.min_speaker_coverage:
            decision, assigned = "insufficient_coverage", None
        elif cfg.ambiguity_margin > 0 and margin <= cfg.ambiguity_margin:
            decision, assigned = "ambiguous", None
        else:
            decision, assigned = "assigned", key
        row["speaker_key"] = assigned
        row["speaker_overlap_ratio"] = coverage if assigned else None
        diagnostics.append({
            "segment_index": index, "decision": decision, "speaker_key": assigned,
            "coverage": coverage, "margin": margin, "best_candidate": key,
            "best_overlap_seconds": best, "second_overlap_seconds": second,
            "candidates": [
                {"speaker_key": candidate, "overlap_seconds": amount,
                 "coverage": min(1.0, round(amount / duration, 9))} for candidate, amount in ranked
            ],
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
                              config: AudioCoreConfig | None = None, *,
                              speaker_label_factory=None):
    """Build annotations; smoothed words inherit adjacent assignment confidence."""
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
    label_factory = speaker_label_factory or (lambda index: f"Спикер {index}")
    speakers = [{"speaker_key": key, "display_name": label_factory(i+1),
                 "first_seen_seconds": first[key], "last_seen_seconds": last[key],
                 "turn_count": counts[key]} for i, key in enumerate(ordered)]
    exclusive = [{"speaker": str(x["speaker"]), "start": float(x["start"]), "end": float(x["end"])}
                 for x in exclusive_turns if str(x["speaker"]) in first
                 and math.isfinite(float(x["start"])) and math.isfinite(float(x["end"]))
                 and float(x["start"]) >= 0 and float(x["end"]) > float(x["start"])]
    words = [{"start": a, "end": b, "text": text} for a, b, text in segments]
    assigned, diagnostics = attribute_segments(words, exclusive, cfg)
    assignments = []
    for word in assigned:
        speaker = word.get("speaker_key")
        ratio = None
        if speaker is not None:
            if word.get("speaker_assignment_smoothed"):
                ratio = float(word.get("speaker_overlap_ratio") or 0.0)
            else:
                ratio = max(
                    (overlap_seconds(word["start"], word["end"], turn["start"], turn["end"])
                     / (turn["end"] - turn["start"])
                     for turn in exclusive if turn["speaker"] == speaker),
                    default=0.0,
                )
            ratio = round(ratio, 9)
        assignments.append({"speaker_key": speaker, "overlap_ratio": ratio})
    return {"speakers": speakers, "turns": valid_turns,
            "assignments": assignments, "diagnostics": diagnostics}
