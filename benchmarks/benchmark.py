"""Compare the search algorithms on speed and recall@10.

    python benchmarks/benchmark.py [vectors] [dims]

Recall is the share of the true nearest neighbours (found by brute force)
that an algorithm returned. "Matrix" is brute force done as one NumPy
operation, which is the fair speed baseline for small datasets.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.algorithms import HNSW, BruteForce, KDTree
from app.distances import cosine
from app.types import VectorItem

QUERIES, K, EF = 50, 10, 50


def make_data(kind, n, dims, rng):
    if kind == "random":
        return rng.standard_normal((n, dims)).astype(np.float32)
    centers = rng.standard_normal((20, dims))
    return (centers[rng.integers(0, 20, n)] + 0.2 * rng.standard_normal((n, dims))).astype(np.float32)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    dims = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    print(f"{n} vectors, {dims} dims, cosine, k={K}, ef={EF}")
    for kind in ("clustered", "random"):
        rng = np.random.default_rng(7)
        everything = make_data(kind, n + QUERIES, dims, rng)
        data, queries = everything[:n], everything[n:]
        bf, kd, hnsw = BruteForce(), KDTree(dims, normalize=True), HNSW()
        for i, emb in enumerate(data):
            item = VectorItem(id=i, metadata="", category="", emb=emb)
            bf.insert(item)
            kd.insert(item)
            hnsw.insert(item, cosine)
        unit = data / np.linalg.norm(data, axis=1, keepdims=True)

        def matrix(q):
            d = 1.0 - unit @ (q / np.linalg.norm(q))
            top = np.argpartition(d, K)[:K]
            return [(float(d[i]), int(i)) for i in top]

        searches = {
            "brute force": lambda q: bf.knn(q, K, cosine),
            "kd-tree": lambda q: kd.knn(q, K, cosine),
            "hnsw": lambda q: hnsw.knn(q, K, EF, cosine),
            "matrix": matrix,
        }
        truth = [{i for _, i in bf.knn(q, K, cosine)} for q in queries]
        print(f"\n{kind}")
        base = None
        for name, search in searches.items():
            start = time.perf_counter()
            results = [search(q) for q in queries]
            ms = (time.perf_counter() - start) * 1000 / QUERIES
            base = base or ms
            hits = sum(len(t & {i for _, i in r}) for t, r in zip(truth, results))
            print(f"  {name:<12} {ms:8.2f} ms  {base / ms:6.1f}x  recall {hits / (K * QUERIES):.0%}")


if __name__ == "__main__":
    main()
