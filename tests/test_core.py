import pytest
from daybell_audio_core import (
    AudioCoreConfig, attribute_segments, build_speaker_annotations,
    cosine_similarity, deduplicate_cross_channel_segments, match_channel_speakers,
    merge_channel_annotations, merge_speaker_turns, normalize_speaker_labels,
    smooth_isolated_speaker_flips,
)


def test_attribution_and_no_overlap():
    rows, diag = attribute_segments([{"start":0,"end":2},{"start":3,"end":4}],
        [{"speaker":"A","start":.2,"end":1.8}])
    assert rows[0]["speaker_key"] == "A" and rows[1]["speaker_key"] is None
    assert [x["decision"] for x in diag] == ["assigned","no_overlap"]


def test_low_coverage_is_unassigned():
    rows, diag = attribute_segments([{"start":0,"end":2}],[{"speaker":"A","start":0,"end":.8}])
    assert rows[0]["speaker_key"] is None and diag[0]["decision"] == "insufficient_coverage"


def test_ambiguous_overlap_is_unassigned():
    rows, diag = attribute_segments([{"start":0,"end":2}],
        [{"speaker":"A","start":0,"end":1.1},{"speaker":"B","start":.9,"end":2}])
    assert rows[0]["speaker_key"] is None and diag[0]["decision"] == "ambiguous"


def test_smoothing_only_isolated_low_confidence_flip():
    rows = [{"start":0,"end":1,"speaker_key":"A","speaker_overlap_ratio":.9},
            {"start":1,"end":1.5,"speaker_key":"B","speaker_overlap_ratio":.2},
            {"start":1.5,"end":2,"speaker_key":"A","speaker_overlap_ratio":.8}]
    result, diag = smooth_isolated_speaker_flips(rows)
    assert result[1]["speaker_key"] == "A"
    assert result[1]["speaker_assignment_smoothed"] and diag[0]["decision"] == "smoothed_isolated_flip"


def test_smoothing_preserves_confident_flip():
    rows = [{"start":0,"end":1,"speaker_key":"A"},{"start":1,"end":1.5,"speaker_key":"B","speaker_overlap_ratio":.8},
            {"start":1.5,"end":2,"speaker_key":"A"}]
    result, _ = smooth_isolated_speaker_flips(rows)
    assert result[1]["speaker_key"] == "B"


def test_normalize_labels_by_first_seen():
    rows, mapping = normalize_speaker_labels([{"speaker":"B","start":3,"end":4},{"speaker":"A","start":1,"end":2}])
    assert mapping == {"A":"SPEAKER_00","B":"SPEAKER_01"} and rows[0]["speaker"] == "SPEAKER_00"


def test_cosine_similarity_invalid_dimensions():
    assert cosine_similarity([1,0],[1,0]) == pytest.approx(1)
    assert cosine_similarity([1],[0,1]) is None


def test_mutual_best_matching():
    cfg = AudioCoreConfig(cross_channel_similarity_threshold=.7)
    channels = [{"speakers":[{"speaker_key":"A","embedding":[1,0]},{"speaker_key":"B","embedding":[0,1]}]},
                {"speakers":[{"speaker_key":"X","embedding":[.99,.01]},{"speaker_key":"Y","embedding":[.01,.99]}]}]
    assert match_channel_speakers(channels,cfg) == {(1,"X"):(0,"A"),(1,"Y"):(0,"B")}


def test_mutual_best_rejects_ambiguous_candidate():
    cfg = AudioCoreConfig(cross_channel_similarity_threshold=.5,cross_channel_similarity_margin=.2)
    channels = [{"speakers":[{"speaker_key":"A","embedding":[1,0]}]},
                {"speakers":[{"speaker_key":"X","embedding":[.8,.6]},{"speaker_key":"Y","embedding":[.8,-.6]}]}]
    assert match_channel_speakers(channels,cfg) == {}


def test_merge_turns_per_speaker():
    rows = merge_speaker_turns([{"speaker":"A","start":0,"end":1},{"speaker":"A","start":1.1,"end":2},
                                {"speaker":"B","start":1.05,"end":2}])
    assert len(rows)==2 and next(x for x in rows if x["speaker"]=="A")["end"]==2


def test_cross_channel_dedup_prefers_better_assignment():
    rows, count = deduplicate_cross_channel_segments([
        {"start":0,"end":2,"text":"Hello!","speaker_key":"A","speaker_overlap_ratio":.6,"_source_channel":0},
        {"start":.2,"end":2.1,"text":"hello","speaker_key":"A","speaker_overlap_ratio":.9,"_source_channel":1}])
    assert count==1 and len(rows)==1 and rows[0]["speaker_overlap_ratio"]==.9
    assert "_source_channel" not in rows[0]


def test_dedup_keeps_same_channel_other_speakers_and_unassigned_segments():
    rows, count = deduplicate_cross_channel_segments([
        {"start":0,"end":1,"text":"same","speaker_key":"A","_source_channel":0},
        {"start":0,"end":1,"text":"same","speaker_key":"A","_source_channel":0},
        {"start":0,"end":1,"text":"same","speaker_key":"B","_source_channel":1},
        {"start":0,"end":1,"text":"same","speaker_key":None,"_source_channel":0},
        {"start":0,"end":1,"text":"same","speaker_key":None,"_source_channel":1}])
    assert count==0 and len(rows)==5


def test_server_annotation_shape_uses_turn_relative_overlap_ratio():
    result = build_speaker_annotations([{"speaker":"A","start":0,"end":2}],
        [{"speaker":"A","start":0,"end":2}],[(.2,1.8,"words")])
    assert result["speakers"][0]["speaker_key"]=="A"
    assert result["assignments"][0]["speaker_key"]=="A"
    assert result["assignments"][0]["overlap_ratio"]==pytest.approx(.8)


def test_merge_channel_annotations_remaps_matched_keys():
    data = {
      0: {"speakers":[{"speaker_key":"A","first_seen_seconds":0,"last_seen_seconds":2,"turn_count":1}],
          "turns":[{"speaker":"A","start":0,"end":2}],"assignments":[{"speaker_key":"A","overlap_ratio":.9}]},
      1: {"speakers":[{"speaker_key":"X","first_seen_seconds":1,"last_seen_seconds":3,"turn_count":2}],
          "turns":[{"speaker":"X","start":1,"end":3}],"assignments":[{"speaker_key":"X","overlap_ratio":.8}]}}
    result = merge_channel_annotations(data,[(0,0),(1,0)],{(1,"X"):(0,"A")})
    assert len(result["speakers"])==1
    assert result["assignments"][0]["speaker_key"]==result["assignments"][1]["speaker_key"]
    assert result["speakers"][0]["turn_count"]==3


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        AudioCoreConfig(min_speaker_coverage=1.5)


def test_equal_overlap_preserves_first_diarization_candidate():
    rows, diagnostics = attribute_segments(
        [{"start": 0, "end": 2}],
        [{"speaker": "B", "start": 0, "end": 1},
         {"speaker": "A", "start": 1, "end": 2}],
        AudioCoreConfig(min_speaker_coverage=0, ambiguity_margin=0),
    )
    assert rows[0]["speaker_key"] == "B"
    assert diagnostics[0]["decision"] == "assigned"


def test_invalid_non_finite_transcript_intervals_are_rejected():
    for interval in [
        {"start": float("nan"), "end": 1.0},
        {"start": 0.0, "end": float("inf")},
        {"start": float("-inf"), "end": 1.0},
    ]:
        with pytest.raises(ValueError, match="Invalid segment interval"):
            attribute_segments([interval], [])


def test_non_finite_diarization_turns_are_ignored():
    rows, diagnostics = attribute_segments(
        [{"start": 0.0, "end": 1.0}],
        [
            {"speaker": "invalid-nan", "start": float("nan"), "end": 1.0},
            {"speaker": "invalid-inf", "start": 0.0, "end": float("inf")},
            {"speaker": "valid", "start": 0.1, "end": 0.9},
        ],
    )
    assert rows[0]["speaker_key"] == "valid"
    assert diagnostics[0]["decision"] == "assigned"



def test_overlapping_turns_for_same_speaker_use_union_coverage():
    rows, diagnostics = attribute_segments(
        [{"start": 0.0, "end": 2.0}],
        [{"speaker": "A", "start": 0.0, "end": 1.2},
         {"speaker": "A", "start": 0.8, "end": 1.6}],
        AudioCoreConfig(min_speaker_coverage=0.9, ambiguity_margin=0.0),
    )
    assert rows[0]["speaker_key"] is None
    assert diagnostics[0]["coverage"] == pytest.approx(0.8)



def test_exact_coverage_threshold_is_rejected():
    rows, diagnostics = attribute_segments(
        [{"start": 0.0, "end": 2.0}],
        [{"speaker": "A", "start": 0.0, "end": 1.0}],
        AudioCoreConfig(min_speaker_coverage=0.5, ambiguity_margin=0.0),
    )
    assert rows[0]["speaker_key"] is None
    assert diagnostics[0]["decision"] == "insufficient_coverage"


def test_exact_positive_ambiguity_margin_is_rejected():
    rows, diagnostics = attribute_segments(
        [{"start": 0.0, "end": 2.0}],
        [{"speaker": "A", "start": 0.0, "end": 1.1},
         {"speaker": "B", "start": 1.1, "end": 2.0}],
        AudioCoreConfig(min_speaker_coverage=0.0, ambiguity_margin=0.1),
    )
    assert rows[0]["speaker_key"] is None
    assert diagnostics[0]["decision"] == "ambiguous"


def test_smoothed_annotation_keeps_transferred_confidence():
    result = build_speaker_annotations(
        [
            {"speaker": "A", "start": 0.0, "end": 1.0},
            {"speaker": "B", "start": 1.4, "end": 1.6},
            {"speaker": "A", "start": 2.0, "end": 3.0},
        ],
        [
            {"speaker": "A", "start": 0.0, "end": 1.0},
            {"speaker": "B", "start": 1.4, "end": 1.6},
            {"speaker": "A", "start": 2.0, "end": 3.0},
        ],
        [(0.1, 0.9, "first"), (1.1, 1.9, "middle"), (2.1, 2.9, "last")],
        AudioCoreConfig(min_speaker_coverage=0.2, ambiguity_margin=0.0),
    )
    assert result["assignments"][1]["speaker_key"] == "A"
    assert result["assignments"][1]["overlap_ratio"] == pytest.approx(1.0)
    assert result["assignments"][1]["overlap_ratio"] > 0.0


def test_equal_overlap_tie_break_is_independent_of_turn_input_order():
    config = AudioCoreConfig(min_speaker_coverage=0.0, ambiguity_margin=0.0)
    turns = [
        {"speaker": "B", "start": 0.0, "end": 1.0},
        {"speaker": "A", "start": 1.0, "end": 2.0},
    ]
    first, _ = attribute_segments([{"start": 0.0, "end": 2.0}], turns, config)
    second, _ = attribute_segments([{"start": 0.0, "end": 2.0}], list(reversed(turns)), config)
    assert first[0]["speaker_key"] == second[0]["speaker_key"] == "B"


def test_default_speaker_labels_preserve_russian_host_contract():
    result = build_speaker_annotations(
        [{"speaker": "A", "start": 0.0, "end": 1.0}],
        [{"speaker": "A", "start": 0.0, "end": 1.0}],
        [(0.0, 1.0, "text")],
    )
    assert result["speakers"][0]["display_name"] == "Спикер 1"
