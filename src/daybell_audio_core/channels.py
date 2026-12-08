"""Cross-channel identity matching and annotation key reconciliation."""
from collections.abc import Mapping, Sequence

from .config import AudioCoreConfig
from .embeddings import cosine_similarity


def _best(scores, fixed, left_side):
    ranked = sorted(
        ((score, b if left_side else a) for (a, b), score in scores.items()
         if (a if left_side else b) == fixed),
        key=lambda item: (-item[0], item[1]),
    )
    return (ranked[0], ranked[1][0] if len(ranked) > 1 else float("-inf")) if ranked else None


def match_channel_speakers(channel_results: Sequence[Mapping],
                           config: AudioCoreConfig | None = None):
    """Mutual-best matching; exact threshold and margin boundaries are ambiguous."""
    cfg = config or AudioCoreConfig()
    if len(channel_results) != 2:
        return {}
    left = {str(x["speaker_key"]): x for x in channel_results[0].get("speakers", [])
            if x.get("speaker_key") and x.get("embedding")}
    right = {str(x["speaker_key"]): x for x in channel_results[1].get("speakers", [])
             if x.get("speaker_key") and x.get("embedding")}
    scores = {}
    for lk, lrow in left.items():
        for rk, rrow in right.items():
            score = cosine_similarity(lrow["embedding"], rrow["embedding"])
            if score is not None:
                scores[(lk, rk)] = score
    matches = {}
    for lk in sorted(left):
        best = _best(scores, lk, True)
        if best is None:
            continue
        (score, rk), second_l = best
        reverse = _best(scores, rk, False)
        if reverse is None:
            continue
        (reverse_score, reverse_l), second_r = reverse
        if (reverse_l == lk
            and score > cfg.cross_channel_similarity_threshold
            and score-second_l > cfg.cross_channel_similarity_margin
            and reverse_score-second_r > cfg.cross_channel_similarity_margin):
            matches[(1, rk)] = (0, lk)
    return matches


def merge_channel_annotations(annotations_by_channel: Mapping[int, Mapping],
                              segment_order: Sequence[tuple[int, int]], matches=None,
                              *, speaker_label_factory=None):
    """Assign global speaker IDs, remap turns and restore requested segment order."""
    matches = matches or {}
    label_factory = speaker_label_factory or (lambda index: f"Speaker {index}")
    rows = []
    for channel, annotation in annotations_by_channel.items():
        for speaker in annotation.get("speakers", []):
            rows.append((float(speaker.get("first_seen_seconds", 0)), channel, speaker))
    rows.sort(key=lambda x: (x[0], x[1], str(x[2]["speaker_key"])))
    parent = {(ch, str(row["speaker_key"])): (ch, str(row["speaker_key"])) for _, ch, row in rows}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for right, left in matches.items():
        if right in parent and left in parent and right[0] != left[0]:
            parent[find(right)] = find(left)
    groups = {}
    for row in rows:
        key = (row[1], str(row[2]["speaker_key"]))
        groups.setdefault(find(key), []).append(row)
    ordered = sorted(groups.values(), key=lambda group: min(
        (x[0], x[1], str(x[2]["speaker_key"])) for x in group
    ))
    key_map, speakers = {}, []
    for i, group in enumerate(ordered, 1):
        new = f"speaker_{i}"
        for _, ch, speaker in group:
            key_map[(ch, str(speaker["speaker_key"]))] = new
        combined = dict(group[0][2])
        combined.update(
            speaker_key=new,
            display_name=label_factory(i),
            first_seen_seconds=min(x[0] for x in group),
            last_seen_seconds=max(float(x[2].get("last_seen_seconds", x[0])) for x in group),
            turn_count=sum(int(x[2].get("turn_count", 0)) for x in group),
        )
        speakers.append(combined)
    turns, lookup = [], {}
    for channel, annotation in annotations_by_channel.items():
        for turn in annotation.get("turns", []):
            new = key_map.get((channel, str(turn["speaker"])))
            if new:
                turns.append({**turn, "speaker": new})
        for i, assignment in enumerate(annotation.get("assignments", [])):
            old = assignment.get("speaker_key")
            lookup[(channel, i)] = {
                "speaker_key": key_map.get((channel, str(old))) if old is not None else None,
                "overlap_ratio": assignment.get("overlap_ratio"),
            }
    turns.sort(key=lambda x: (x["start"], x["end"], x["speaker"]))
    return {
        "speakers": speakers,
        "turns": turns,
        "assignments": [lookup[(ch, i)] for ch, i in segment_order],
        "speaker_key_map": key_map,
    }
