"""Similarity metrics for embeddings, implemented from scratch."""

from __future__ import annotations

import math

__version__ = "0.1.0"


def dot(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    return sum(x * y for x, y in zip(a, b))


def norm(a: list[float]) -> float:
    return math.sqrt(dot(a, a))


def cosine(a: list[float], b: list[float]) -> float:
    denominator = norm(a) * norm(b)
    return 0.0 if denominator == 0 else dot(a, b) / denominator


def nearest(query: list[float], vectors: dict[str, list[float]], limit: int = 3) -> list[tuple[str, float]]:
    scored = [(name, cosine(query, vector)) for name, vector in vectors.items()]
    return sorted(scored, key=lambda item: -item[1])[:limit]


def pairwise(vectors: dict[str, list[float]]) -> dict[tuple[str, str], float]:
    names = sorted(vectors)
    return {
        (a, b): cosine(vectors[a], vectors[b])
        for i, a in enumerate(names)
        for b in names[i + 1:]
    }
