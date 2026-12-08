from datetime import datetime, timezone

import pytest

from daybell_audio_core.config import (
    ALGORITHM_VERSION, CONFIG_SCHEMA_VERSION, AudioCoreConfig,
    create_config_document, merge_config_documents, update_config_document,
)


def test_default_document_contains_fallback_fields():
    document = create_config_document()
    assert document["schema_version"] == CONFIG_SCHEMA_VERSION == 2
    assert document["config"]["min_speaker_coverage"] == 0.50
    assert document["config"]["ambiguity_margin"] == 0.10
    assert document["config"]["cross_channel_similarity_threshold"] == 0.55
    assert set(document["config"]) == set(document["field_versions"])


def test_custom_bootstrap_values_survive_first_update_and_merge():
    custom = create_config_document(
        {"min_speaker_coverage": 0.72, "ambiguity_margin": 0.2},
        updated_at="2026-12-08T10:00:00Z",
    )
    updated = update_config_document(
        custom, {"live_speaker_coverage": 0.4},
        client_id="windows-a", updated_at="2026-12-08T10:01:00Z",
    )
    merged = merge_config_documents(create_config_document(), updated)
    assert merged["config"]["min_speaker_coverage"] == 0.72
    assert merged["config"]["ambiguity_margin"] == 0.2
    assert merged["config"]["live_speaker_coverage"] == 0.4


def test_merge_keeps_independent_edits_from_multiple_clients():
    base = create_config_document()
    laptop = update_config_document(
        base, {"cross_channel_similarity_threshold": 0.72},
        client_id="laptop-a", updated_at="2026-12-08T10:00:00Z",
    )
    desktop = update_config_document(
        base, {"smoothing_max_gap_seconds": 0.6},
        client_id="desktop-b", updated_at="2026-12-08T10:01:00Z",
    )
    merged = merge_config_documents(laptop, desktop)
    assert merged["config"]["cross_channel_similarity_threshold"] == 0.72
    assert merged["config"]["smoothing_max_gap_seconds"] == 0.6


def test_stale_offline_snapshot_cannot_rollback_newer_field():
    base = create_config_document()
    newer = update_config_document(
        base, {"cross_channel_similarity_threshold": 0.8},
        client_id="desktop-b", updated_at="2026-12-08T12:00:00Z",
    )
    stale = update_config_document(
        base, {"cross_channel_similarity_threshold": 0.6},
        client_id="laptop-a", updated_at="2026-12-08T11:00:00Z",
    )
    assert merge_config_documents(newer, stale)["config"]["cross_channel_similarity_threshold"] == 0.8


def test_equal_metadata_conflict_is_deterministic():
    base = create_config_document()
    a = update_config_document(
        base, {"cross_channel_similarity_threshold": 0.6},
        client_id="same-client", updated_at="2026-12-08T12:00:00Z",
    )
    b = update_config_document(
        base, {"cross_channel_similarity_threshold": 0.7},
        client_id="same-client", updated_at="2026-12-08T12:00:00Z",
    )
    assert merge_config_documents(a, b) == merge_config_documents(b, a)


def test_merge_is_associative_for_independent_field_edits():
    base = create_config_document()
    a = update_config_document(base, {"min_speaker_coverage": 0.4},
                               client_id="a", updated_at="2026-12-08T10:00:00Z")
    b = update_config_document(base, {"ambiguity_margin": 0.2},
                               client_id="b", updated_at="2026-12-08T11:00:00Z")
    c = update_config_document(base, {"turn_merge_gap_seconds": 0.3},
                               client_id="c", updated_at="2026-12-08T12:00:00Z")
    assert merge_config_documents(merge_config_documents(a, b), c) == merge_config_documents(
        a, merge_config_documents(b, c)
    )


def test_legacy_v1_document_without_field_versions_migrates():
    legacy = {
        "schema_version": 1, "algorithm_version": "1",
        "config": {"min_speaker_coverage": 0.2, "ambiguity_margin": 0.2},
    }
    merged = merge_config_documents(create_config_document(), legacy)
    assert merged["config"]["min_speaker_coverage"] == 0.2
    assert merged["config"]["ambiguity_margin"] == 0.2
    assert merged["schema_version"] == 2
    assert merged["algorithm_version"] == "mixed:1,2"


def test_partial_legacy_document_does_not_reset_other_values():
    base = update_config_document(
        create_config_document(), {"live_speaker_coverage": 0.4},
        client_id="server", updated_at="2026-12-08T10:00:00Z",
    )
    legacy = {"config": {"min_speaker_coverage": 0.7}}
    merged = merge_config_documents(base, legacy)
    assert merged["config"]["live_speaker_coverage"] == 0.4
    assert merged["config"]["min_speaker_coverage"] == 0.7


def test_timestamp_accepts_dotnet_seven_fractional_digits_and_offsets():
    document = update_config_document(
        create_config_document(), {"min_speaker_coverage": 0.7},
        client_id="pc", updated_at="2026-12-08T10:00:00.1234567+03:00",
    )
    assert document["field_versions"]["min_speaker_coverage"]["updated_at"].endswith("Z")


def test_unknown_fields_are_tolerated_but_not_written():
    merged = merge_config_documents({
        "schema_version": 2, "algorithm_version": ALGORITHM_VERSION,
        "config": {"min_speaker_coverage": 0.7, "future_field": 99},
    })
    assert merged["config"]["min_speaker_coverage"] == 0.7
    assert "future_field" not in merged["config"]


def test_invalid_values_and_metadata_raise_value_error():
    with pytest.raises(ValueError):
        update_config_document(create_config_document(), {"unknown": 1}, client_id="pc")
    with pytest.raises(ValueError):
        AudioCoreConfig(smoothing_enabled=1)
    with pytest.raises(ValueError):
        update_config_document(create_config_document(), {"smoothing_enabled": 1}, client_id="pc")
    with pytest.raises(ValueError):
        update_config_document(create_config_document(), {"min_speaker_coverage": 0.4},
                               client_id="pc", updated_at="2026-12-08T10:00:00")
    with pytest.raises(ValueError):
        update_config_document(create_config_document(), {"min_speaker_coverage": 0.4}, client_id=123)


def test_named_profiles_keep_live_and_recorded_semantics_separate():
    recorded = AudioCoreConfig.for_profile("recorded_whisper")
    tone = AudioCoreConfig.for_profile("tone_streaming")
    batch = AudioCoreConfig.for_profile("whisper_batch")
    assert (recorded.min_speaker_coverage, recorded.ambiguity_margin) == (0.5, 0.1)
    assert (tone.min_speaker_coverage, tone.ambiguity_margin) == (0.35, 0.15)
    assert (batch.min_speaker_coverage, batch.ambiguity_margin) == (0.35, 0.15)



def test_change_id_is_preserved_and_diart_threshold_is_host_validated():
    document = update_config_document(
        create_config_document(), {"diart_cluster_threshold": 1.8},
        client_id="windows-a", change_id="stable-edit-id",
        updated_at="2026-12-08T10:00:00Z",
    )
    metadata = document["field_versions"]["diart_cluster_threshold"]
    assert metadata["change_id"] == "stable-edit-id"
    assert document["config"]["diart_cluster_threshold"] == 1.8
    with pytest.raises(ValueError):
        AudioCoreConfig(diart_cluster_threshold=float("nan"))


def test_schema_v2_partial_without_versions_applies_values_below_defaults():
    merged = merge_config_documents({
        "schema_version": 2,
        "config": {"min_speaker_coverage": 0.4, "smoothing_enabled": False},
    })
    assert merged["config"]["min_speaker_coverage"] == 0.4
    assert merged["config"]["smoothing_enabled"] is False


def test_empty_document_defaults_to_current_schema_and_algorithm():
    assert merge_config_documents({})["algorithm_version"] == ALGORITHM_VERSION
    assert merge_config_documents()["algorithm_version"] == ALGORITHM_VERSION


def test_algorithm_provenance_can_finish_mixed_migration():
    legacy = {"schema_version": 1, "algorithm_version": "1",
              "config": {"min_speaker_coverage": 0.4}}
    mixed = merge_config_documents(create_config_document(), legacy)
    assert mixed["algorithm_version"] == "mixed:1,2"
    migrated = update_config_document(
        mixed, {"live_speaker_coverage": 0.4},
        client_id="current-client", updated_at="2026-12-08T12:00:00Z",
    )
    assert migrated["algorithm_version"] == ALGORITHM_VERSION
    assert merge_config_documents(migrated, create_config_document())["algorithm_version"] == ALGORITHM_VERSION


def test_empty_timestamp_is_rejected_and_dotnet_offsets_are_normalized():
    with pytest.raises(ValueError):
        update_config_document(create_config_document(), {"min_speaker_coverage": 0.4},
                               client_id="pc", updated_at="")
    for timestamp in ("2026-12-08T10:00:00.123456789+0300",
                      "2026-12-08T10:00:00.123456789z"):
        doc = update_config_document(create_config_document(), {"min_speaker_coverage": 0.4},
                                     client_id="pc", updated_at=timestamp)
        assert doc["field_versions"]["min_speaker_coverage"]["updated_at"].endswith("Z")


def test_field_metadata_requires_updated_at():
    with pytest.raises(ValueError, match="requires updated_at"):
        merge_config_documents({
            "schema_version": 2, "config": {"min_speaker_coverage": 0.4},
            "field_versions": {"min_speaker_coverage": {"client_id": "pc", "change_id": "x"}},
        })
