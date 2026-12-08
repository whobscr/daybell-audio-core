"""Versioned, portable configuration for shared audio-core algorithms."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class AudioCoreConfig:
    """Shared thresholds; recorded defaults preserve PersonalHub semantics."""

    min_speaker_coverage: float = 0.50
    ambiguity_margin: float = 0.10
    live_speaker_coverage: float = 0.35
    live_ambiguity_margin: float = 0.15
    smoothing_enabled: bool = True
    smoothing_max_gap_seconds: float = 0.45
    smoothing_max_coverage: float = 0.65
    cross_channel_similarity_threshold: float = 0.55
    cross_channel_similarity_margin: float = 0.08
    turn_merge_gap_seconds: float = 0.15
    deduplication_overlap_ratio: float = 0.50
    deduplication_max_gap_seconds: float = 1.0
    profile_similarity_threshold: float = 0.55
    profile_similarity_margin: float = 0.08
    # Host-owned model-specific DIART setting, carried for Windows compatibility.
    diart_cluster_threshold: float = 1.20

    def __post_init__(self):
        for name in (
            "min_speaker_coverage", "ambiguity_margin", "live_speaker_coverage",
            "live_ambiguity_margin", "smoothing_max_coverage",
            "cross_channel_similarity_threshold", "cross_channel_similarity_margin",
            "deduplication_overlap_ratio", "profile_similarity_threshold",
            "profile_similarity_margin",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and between 0 and 1")
        if not isinstance(self.smoothing_enabled, bool):
            raise ValueError("smoothing_enabled must be bool")
        for name in ("smoothing_max_gap_seconds", "turn_merge_gap_seconds",
                     "deduplication_max_gap_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        value = self.diart_cluster_threshold
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("diart_cluster_threshold must be numeric")
        if not math.isfinite(value) or value <= 0:
            raise ValueError("diart_cluster_threshold must be finite and positive")

    @classmethod
    def for_profile(cls, profile: str, config: "AudioCoreConfig | None" = None):
        """Resolve thresholds for T-One live, live Whisper batch, or recording."""
        cfg = config or cls()
        if profile in ("tone_streaming", "whisper_batch"):
            return replace(cfg, min_speaker_coverage=cfg.live_speaker_coverage,
                           ambiguity_margin=cfg.live_ambiguity_margin)
        if profile == "recorded_whisper":
            return cfg
        raise ValueError(f"Unknown audio-core profile: {profile}")


ALGORITHM_VERSION = "2"
CONFIG_SCHEMA_VERSION = 2
_CONFIG_DEFAULTS = asdict(AudioCoreConfig())
_CONFIG_FIELDS = frozenset(_CONFIG_DEFAULTS)
_EPOCH = "1970-01-01T00:00:00.000000Z"
_DEFAULT_META = {"updated_at": _EPOCH, "client_id": "", "change_id": ""}


def _utc_timestamp(value: str | datetime) -> tuple[datetime, str]:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        normalized = re.sub(r"(\.\d{6})\d+(?=(?:Z|[+-]\d\d:\d\d)$)", r"\1", value)
        try:
            parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("updated_at must be an ISO-8601 timestamp") from exc
    else:
        raise ValueError("updated_at must be an ISO-8601 timestamp")
    if parsed.tzinfo is None:
        raise ValueError("updated_at must include a timezone")
    parsed = parsed.astimezone(timezone.utc)
    return parsed, parsed.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _validate_client_id(client_id: str) -> str:
    if not isinstance(client_id, str):
        raise ValueError("client_id must be a string")
    value = client_id.strip()
    if not value or len(value) > 128:
        raise ValueError("client_id must contain between 1 and 128 characters")
    return value


def _validate_change_id(change_id: str) -> str:
    if not isinstance(change_id, str):
        raise ValueError("change_id must be a string")
    value = change_id.strip()
    if not value or len(value) > 128:
        raise ValueError("change_id must contain between 1 and 128 characters")
    return value


def _validate_values(values: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(values, dict):
        raise ValueError("config must be an object")
    known = {key: value for key, value in values.items() if key in _CONFIG_FIELDS}
    for key, value in known.items():
        default = _CONFIG_DEFAULTS[key]
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be bool")
        elif isinstance(default, (int, float)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be numeric")
    try:
        AudioCoreConfig(**{**_CONFIG_DEFAULTS, **known})
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid audio-core configuration: {exc}") from exc
    return known


def create_config_document(config: AudioCoreConfig | dict | None = None, *,
                           client_id: str = "personalhub",
                           updated_at: str | datetime = _EPOCH) -> dict:
    """Create a document; omitted values are fallbacks, not timestamped edits."""
    client = _validate_client_id(client_id)
    _, timestamp = _utc_timestamp(updated_at)
    if isinstance(config, AudioCoreConfig):
        supplied = asdict(config)
    elif config is None:
        supplied = {}
    elif isinstance(config, dict):
        supplied = dict(config)
    else:
        raise ValueError("config must be an AudioCoreConfig or object")
    unknown = set(supplied) - _CONFIG_FIELDS
    if unknown:
        raise ValueError(f"Unknown audio-core configuration fields: {sorted(unknown)}")
    supplied = _validate_values(supplied)
    values = {**_CONFIG_DEFAULTS, **supplied}
    change_id = str(uuid4()) if timestamp != _EPOCH else "bootstrap"
    versions = {name: dict(_DEFAULT_META) for name in _CONFIG_FIELDS}
    for name in supplied:
        versions[name] = {"updated_at": timestamp, "client_id": client, "change_id": change_id}
    return {"schema_version": CONFIG_SCHEMA_VERSION, "algorithm_version": ALGORITHM_VERSION,
            "config": values, "field_versions": versions}


def update_config_document(document: dict, changes: dict, *, client_id: str,
                           updated_at: str | datetime | None = None,
                           change_id: str | None = None) -> dict:
    """Apply a partial local edit without refreshing untouched field versions."""
    current = merge_config_documents(document)
    if not isinstance(changes, dict) or not changes:
        if changes == {}:
            return current
        raise ValueError("changes must be a non-empty object")
    unknown = set(changes) - _CONFIG_FIELDS
    if unknown:
        raise ValueError(f"Unknown audio-core configuration fields: {sorted(unknown)}")
    normalized = _validate_values(changes)
    client = _validate_client_id(client_id)
    change = _validate_change_id(change_id) if change_id is not None else str(uuid4())
    _, timestamp = _utc_timestamp(updated_at or datetime.now(timezone.utc))
    result = {"schema_version": CONFIG_SCHEMA_VERSION,
              "algorithm_version": current["algorithm_version"],
              "config": dict(current["config"]),
              "field_versions": {key: dict(value) for key, value in current["field_versions"].items()}}
    for name, value in normalized.items():
        result["config"][name] = value
        result["field_versions"][name] = {
            "updated_at": timestamp, "client_id": client, "change_id": change}
    return result


def _document_rank(metadata: dict, value: Any):
    if not isinstance(metadata, dict):
        raise ValueError("field version metadata must be an object")
    parsed, normalized_timestamp = _utc_timestamp(metadata.get("updated_at", _EPOCH))
    client_id, change_id = metadata.get("client_id", ""), metadata.get("change_id", "")
    if not isinstance(client_id, str) or not isinstance(change_id, str):
        raise ValueError("field version client_id and change_id must be strings")
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return (parsed, client_id, change_id, canonical), normalized_timestamp


def merge_config_documents(*documents: dict | None) -> dict:
    """Merge fields deterministically; fallback defaults never outrank real edits."""
    values = dict(_CONFIG_DEFAULTS)
    versions = {key: dict(_DEFAULT_META) for key in _CONFIG_FIELDS}
    ranks = {key: _document_rank(_DEFAULT_META, values[key])[0] for key in _CONFIG_FIELDS}
    algorithm_versions: set[str] = set()

    for document in documents:
        if document is None:
            continue
        if not isinstance(document, dict):
            raise ValueError("Configuration document must be an object")
        schema = document.get("schema_version", 1)
        if isinstance(schema, bool) or schema not in (1, CONFIG_SCHEMA_VERSION):
            raise ValueError(f"Unsupported audio-core configuration schema: {schema}")
        algorithm = document.get("algorithm_version", "1" if schema == 1 else ALGORITHM_VERSION)
        if not isinstance(algorithm, str) or not algorithm.strip():
            raise ValueError("algorithm_version must be a non-empty string")
        if algorithm.startswith("mixed:"):
            algorithm_versions.update(part for part in algorithm[6:].split(",") if part)
        else:
            algorithm_versions.add(algorithm)
        raw = document.get("config") or {}
        if not isinstance(raw, dict):
            raise ValueError("config must be an object")
        incoming = _validate_values(raw)
        field_versions = document.get("field_versions") or {}
        if not isinstance(field_versions, dict):
            raise ValueError("field_versions must be an object")
        legacy_meta = {"updated_at": _EPOCH, "client_id": "legacy", "change_id": "legacy"}
        for name, value in incoming.items():
            metadata = field_versions.get(name, legacy_meta if schema == 1 else _DEFAULT_META)
            rank, stamp = _document_rank(metadata, value)
            if rank > ranks[name]:
                values[name] = value
                versions[name] = {"updated_at": stamp,
                                  "client_id": metadata.get("client_id", ""),
                                  "change_id": metadata.get("change_id", "")}
                ranks[name] = rank

    if not algorithm_versions:
        algorithm = ALGORITHM_VERSION
    elif len(algorithm_versions) == 1:
        algorithm = next(iter(algorithm_versions))
    else:
        algorithm = "mixed:" + ",".join(sorted(algorithm_versions))
    return {"schema_version": CONFIG_SCHEMA_VERSION, "algorithm_version": algorithm,
            "config": values, "field_versions": versions}
