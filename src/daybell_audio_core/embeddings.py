"""Embedding math only; model inference belongs to the calling application."""
import math
from collections.abc import Sequence

def normalize_embedding(vector: Sequence[float]) -> list[float]:
    values = [float(x) for x in vector]
    norm = math.sqrt(sum(x*x for x in values))
    if not values or norm == 0:
        raise ValueError("Embedding must be non-empty and have non-zero norm")
    return [x/norm for x in values]

def cosine_similarity(left: Sequence[float], right: Sequence[float]):
    """Cosine similarity; None means incompatible dimensions or invalid vectors."""
    if not left or len(left) != len(right):
        return None
    a, b = [float(x) for x in left], [float(x) for x in right]
    if not all(math.isfinite(x) for x in (*a, *b)):
        return None
    na, nb = math.sqrt(sum(x*x for x in a)), math.sqrt(sum(x*x for x in b))
    if na == 0 or nb == 0:
        return None
    return sum(x*y for x, y in zip(a, b)) / (na*nb)
