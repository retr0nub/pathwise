"""VectorDB (16D demo index) and DocumentDB (HNSW over real Ollama
embeddings).
"""
from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .algorithms import BruteForce, KDTree, HNSW
from .distances import get_dist_fn, cosine
from .types import VectorItem, DocItem


@dataclass
class Hit:
    id: int
    meta: str
    cat: str
    emb: list
    dist: float


@dataclass
class SearchOut:
    hits: list[Hit]
    us: int
    algo: str
    metric: str


@dataclass
class BenchOut:
    bf_us: int
    kd_us: int
    hnsw_us: int
    n: int


class VectorDB:
    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.store: dict[int, VectorItem] = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.kdt_cosine = KDTree(dims, normalize=True)
        self.hnsw = HNSW(16, 200)
        self.lock = threading.Lock()
        self.next_id = 1

    def insert(self, meta: str, cat: str, emb: np.ndarray, dist) -> int:
        with self.lock:
            v = VectorItem(id=self.next_id, metadata=meta, category=cat, emb=emb)
            self.next_id += 1
            self.store[v.id] = v
            self.bf.insert(v)
            self.kdt.insert(v)
            self.kdt_cosine.insert(v)
            self.hnsw.insert(v, dist)
            return v.id

    def remove(self, item_id: int) -> bool:
        with self.lock:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.bf.remove(item_id)
            self.hnsw.remove(item_id)
            self.kdt.rebuild(list(self.store.values()))
            self.kdt_cosine.rebuild(list(self.store.values()))
            return True

    def _kdtree_for(self, metric: str) -> KDTree:
        return self.kdt_cosine if metric == "cosine" else self.kdt

    def search(self, q: np.ndarray, k: int, metric: str, algo: str) -> SearchOut:
        with self.lock:
            dfn = get_dist_fn(metric)
            t0 = time.perf_counter()
            if algo == "bruteforce":
                raw = self.bf.knn(q, k, dfn)
            elif algo == "kdtree":
                raw = self._kdtree_for(metric).knn(q, k, dfn)
            else:
                raw = self.hnsw.knn(q, k, 50, dfn)
            us = int((time.perf_counter() - t0) * 1_000_000)

            hits = [
                Hit(id=item_id, meta=self.store[item_id].metadata,
                    cat=self.store[item_id].category,
                    emb=self.store[item_id].emb.tolist(), dist=d)
                for d, item_id in raw if item_id in self.store
            ]
            return SearchOut(hits=hits, us=us, algo=algo, metric=metric)

    def benchmark(self, q: np.ndarray, k: int, metric: str) -> BenchOut:
        with self.lock:
            dfn = get_dist_fn(metric)

            def timed(fn):
                t0 = time.perf_counter()
                fn()
                return int((time.perf_counter() - t0) * 1_000_000)

            bf_us = timed(lambda: self.bf.knn(q, k, dfn))
            kd_us = timed(lambda: self._kdtree_for(metric).knn(q, k, dfn))
            hnsw_us = timed(lambda: self.hnsw.knn(q, k, 50, dfn))
            return BenchOut(bf_us=bf_us, kd_us=kd_us, hnsw_us=hnsw_us, n=len(self.store))

    def all(self) -> list[VectorItem]:
        with self.lock:
            return list(self.store.values())

    def hnsw_info(self) -> dict:
        with self.lock:
            return self.hnsw.get_info()

    def size(self) -> int:
        with self.lock:
            return len(self.store)


class DocumentDB:
    """HNSW-only index for real Ollama embeddings (768D), with a
    brute-force fallback for small collections (fewer than 10 items).
    """

    def __init__(self, path: str | Path | None = None) -> None:
        """With a path, documents are saved in SQLite and reloaded on start.
        The HNSW graph itself is rebuilt from the saved embeddings."""
        self.hnsw = HNSW(16, 200)
        self.bf = BruteForce()
        self.store: dict[int, DocItem] = {}
        self.lock = threading.Lock()
        self.next_id = 1
        self.dims = 0
        self.conn: sqlite3.Connection | None = None
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            # FastAPI handles requests on several threads; self.lock makes sure
            # only one of them uses the connection at a time.
            self.conn = sqlite3.connect(path, check_same_thread=False)
            self.conn.execute("CREATE TABLE IF NOT EXISTS docs "
                              "(id INTEGER PRIMARY KEY, title TEXT, text TEXT, emb BLOB)")
            for item_id, title, text, blob in self.conn.execute(
                    "SELECT id, title, text, emb FROM docs ORDER BY id"):
                self._add(DocItem(id=item_id, title=title, text=text,
                                  emb=np.frombuffer(blob, dtype=np.float32)))

    def _add(self, item: DocItem) -> None:
        if self.dims == 0:
            self.dims = len(item.emb)
        self.next_id = max(self.next_id, item.id + 1)
        self.store[item.id] = item
        vi = VectorItem(id=item.id, metadata=item.title, category="doc", emb=item.emb)
        self.hnsw.insert(vi, cosine)
        self.bf.insert(vi)

    def insert(self, title: str, text: str, emb: np.ndarray) -> int:
        with self.lock:
            item = DocItem(id=self.next_id, title=title, text=text, emb=emb)
            if self.conn is not None:
                with self.conn:  # commits, or rolls back on error
                    self.conn.execute("INSERT INTO docs VALUES (?, ?, ?, ?)",
                                      (item.id, title, text, emb.astype(np.float32).tobytes()))
            self._add(item)
            return item.id

    def search(self, q: np.ndarray, k: int, max_dist: float = 0.7) -> list[tuple[float, DocItem]]:
        with self.lock:
            if not self.store:
                return []
            raw = self.bf.knn(q, k, cosine) if len(self.store) < 10 else self.hnsw.knn(q, k, 50, cosine)
            return [(d, self.store[item_id]) for d, item_id in raw
                    if item_id in self.store and d <= max_dist]

    def remove(self, item_id: int) -> bool:
        with self.lock:
            if item_id not in self.store:
                return False
            if self.conn is not None:
                with self.conn:
                    self.conn.execute("DELETE FROM docs WHERE id = ?", (item_id,))
            del self.store[item_id]
            self.hnsw.remove(item_id)
            self.bf.remove(item_id)
            return True

    def all(self) -> list[DocItem]:
        with self.lock:
            return list(self.store.values())

    def size(self) -> int:
        with self.lock:
            return len(self.store)

    def get_dims(self) -> int:
        return self.dims
