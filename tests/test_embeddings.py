import math
import pytest

from daybell_audio_core.embeddings import (
    cosine_similarity, embedding_centroid, match_embedding_candidates,
    merge_embedding_centroid, merge_embedding_centroid_state, normalize_embedding,
)


def test_normalize_and_cosine_similarity():
    vector = normalize_embedding([3, 4])
    assert vector == pytest.approx([0.6, 0.8])
    assert cosine_similarity(vector, [0.6, 0.8]) == pytest.approx(1.0)


def test_cosine_similarity_handles_overflow_and_clamps():
    assert cosine_similarity([1e308, 1e308], [1e308, 1e308]) == pytest.approx(1.0)
    assert cosine_similarity([float("nan"), 1], [1, 0]) is None
    assert cosine_similarity([1e-300, 0], [1e-300, 0]) == pytest.approx(1.0)


def test_profile_match_requires_threshold_and_margin():
    key, score = match_embedding_candidates([1, 0], [("a", [1, 0]), ("b", [.99, .01])],
                                             threshold=.5, margin=.08)
    assert key is None and score > .99


def test_profile_match_returns_best_candidate_when_unambiguous():
    key, score = match_embedding_candidates([1, 0], [("a", [1, 0]), ("b", [0, 1])],
                                             threshold=.7, margin=.08)
    assert key == "a" and score == pytest.approx(1.0)


def test_profile_match_rejects_exact_threshold_and_margin_boundary():
    key, _ = match_embedding_candidates([1, 0], [("a", [.8, .6])],
                                         threshold=.8, margin=0)
    assert key is None


def test_profile_match_rejects_unstable_or_duplicate_keys():
    with pytest.raises(ValueError):
        match_embedding_candidates([1, 0], [(object(), [1, 0])], threshold=.5, margin=.1)
    with pytest.raises(ValueError):
        match_embedding_candidates([1, 0], [("a", [1, 0]), ("a", [0, 1])],
                                    threshold=.5, margin=.1)


def test_centroid_accumulator_is_order_independent():
    vectors = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    first = (None, 0)
    for vector in vectors:
        first = merge_embedding_centroid_state(first[0], first[1], vector)
    second = (None, 0)
    for vector in reversed(vectors):
        second = merge_embedding_centroid_state(second[0], second[1], vector)
    assert first[0] == pytest.approx(second[0])
    assert embedding_centroid(*first) == pytest.approx(embedding_centroid(*second))


def test_legacy_centroid_helper_validates_sample_count():
    with pytest.raises(ValueError):
        merge_embedding_centroid([1, 0], [0, 1], 0)
    assert math.sqrt(sum(x*x for x in merge_embedding_centroid([1, 0], [0, 1], 1))) == pytest.approx(1)
