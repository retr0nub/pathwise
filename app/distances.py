"""Distance / similarity metrics used by all three search algorithms.

Implemented with NumPy.
"""
from __future__ import annotations

import numpy as np


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return float(1.0 - np.dot(a, b) / (na * nb))


def manhattan(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(np.abs(a - b)))


_METRICS = {
    "cosine": cosine,
    "manhattan": manhattan,
    "euclidean": euclidean,
}


def get_dist_fn(name: str):
    """Unknown metric names fall back to euclidean."""
    return _METRICS.get(name, euclidean)
