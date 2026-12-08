"""Numerically stable embedding operations; model inference stays in host apps."""
from __future__ import annotations

import math
import sys
import warnings
from decimal import Decimal, InvalidOperation, localcontext
from collections.abc import Iterable, Sequence

from .config import AudioCoreConfig


def _finite_vector(vector: Sequence[float]) -> list[float] | None:
    try:
        values = [float(x) for x in vector]
    except (TypeError, ValueError, OverflowError):
        return None
    if not values or not all(math.isfinite(x) for x in values):
        return None
    return values


def normalize_embedding(vector: Sequence[float]) -> list[float]:
    values = _finite_vector(vector)
    if values is None:
        raise ValueError("Embedding must be finite and non-empty")
    scale = max(abs(value) for value in values)
    if scale < 1e-12:
        raise ValueError("Embedding norm is zero or below the supported minimum")
    scaled = [value / scale for value in values]
    norm = math.hypot(*scaled)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Embedding must have a finite, non-zero norm")
    return [value / norm for value in scaled]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right):
        return None
    try:
        a, b = normalize_embedding(left), normalize_embedding(right)
    except (TypeError, ValueError, OverflowError):
        return None
    score = math.fsum(x * y for x, y in zip(a, b))
    if not math.isfinite(score):
        return None
    return max(-1.0, min(1.0, score))


def match_embedding_candidates(
    embedding: Sequence[float],
    candidates: Iterable[tuple[str | int, Sequence[float]]],
    *,
    threshold: float | None = None,
    margin: float | None = None,
    config: AudioCoreConfig | None = None,
) -> tuple[str | int | None, float]:
    """Match stable unique keys; profile defaults come from shared config."""
    cfg = config or AudioCoreConfig()
    threshold = cfg.profile_similarity_threshold if threshold is None else threshold
    margin = cfg.profile_similarity_margin if margin is None else margin
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or isinstance(margin, bool) or not isinstance(margin, (int, float))
            or not math.isfinite(threshold) or not math.isfinite(margin)
            or not 0 <= threshold <= 1 or margin < 0):
        raise ValueError("Invalid embedding match thresholds")
    ranked, seen = [], set()
    for key, candidate in candidates:
        if not isinstance(key, (str, int)) or isinstance(key, bool):
            raise ValueError("Candidate keys must be stable strings or integers")
        if key in seen:
            raise ValueError(f"Duplicate embedding candidate key: {key!r}")
        seen.add(key)
        score = cosine_similarity(embedding, candidate)
        if score is not None:
            ranked.append((score, type(key).__name__, str(key), key))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    if not ranked:
        return None, -1.0
    best, _, _, key = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else float("-inf")
    if best <= threshold or best - second <= margin:
        return None, best
    return key, best


def _as_exact_decimal(value: float | str) -> Decimal:
    try:
        if isinstance(value, bool):
            raise InvalidOperation
        result = Decimal(value) if isinstance(value, str) else Decimal.from_float(float(value))
    except (InvalidOperation, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Embedding accumulator values must be finite numbers") from exc
    if not result.is_finite():
        raise ValueError("Embedding accumulator values must be finite numbers")
    return result


def merge_embedding_centroid_state(sum_vector: Sequence[float | str] | None, sample_count: int,
                                   incoming: Sequence[float]) -> tuple[list[str], int]:
    """Accumulate exact decimal representations of binary float samples.

    The serialized decimal sum is associative and independent of sample order;
    unlike a float running sum it does not round after each update.
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 0:
        raise ValueError("sample_count must be an integer >= 0")
    new = _finite_vector(incoming)
    if new is None:
        raise ValueError("Incoming embedding must be finite and non-empty")
    if sum_vector is None:
        if sample_count != 0:
            raise ValueError("A non-zero sample_count requires sum_vector")
        old_values = [Decimal(0) for _ in new]
    else:
        if len(sum_vector) != len(new):
            raise ValueError("Embedding accumulator dimensions do not match")
        if sample_count < 1:
            raise ValueError("An existing sum_vector requires sample_count >= 1")
        old_values = [_as_exact_decimal(value) for value in sum_vector]
    try:
        with localcontext() as context:
            context.prec = 2048
            total = [old + Decimal.from_float(value) for old, value in zip(old_values, new)]
    except (InvalidOperation, OverflowError) as exc:
        raise ValueError("Embedding accumulator overflowed") from exc
    max_float = Decimal.from_float(sys.float_info.max)
    if any(not value.is_finite() or abs(value) > max_float for value in total):
        raise ValueError("Embedding accumulator overflowed")
    return [str(value) for value in total], sample_count + 1



def embedding_centroid(sum_vector: Sequence[float | str], sample_count: int) -> list[float]:
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 1:
        raise ValueError("sample_count must be an integer >= 1")
    return normalize_embedding(sum_vector)


def merge_embedding_centroid(existing: Sequence[float], incoming: Sequence[float],
                             sample_count: int) -> list[float]:
    """Legacy normalized-centroid helper; new integrations must persist raw sum + count."""
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 1:
        raise ValueError("sample_count must be an integer >= 1")
    warnings.warn(
        "merge_embedding_centroid is legacy and order-dependent; persist raw sum_vector "
        "and sample_count with merge_embedding_centroid_state instead",
        DeprecationWarning, stacklevel=2,
    )
    old, new = normalize_embedding(existing), normalize_embedding(incoming)
    if len(old) != len(new):
        raise ValueError("Speaker embedding dimensions do not match")
    return normalize_embedding([math.fsum((a * sample_count, b)) for a, b in zip(old, new)])
