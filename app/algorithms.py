"""BruteForce, KD-Tree and HNSW nearest-neighbor search."""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .types import VectorItem

DistFn = Callable[[np.ndarray, np.ndarray], float]


# =====================================================================
#  BRUTE FORCE
# =====================================================================

class BruteForce:
    def __init__(self) -> None:
        self.items: list[VectorItem] = []

    def insert(self, v: VectorItem) -> None:
        self.items.append(v)

    def knn(self, q: np.ndarray, k: int, dist: DistFn) -> list[tuple[float, int]]:
        r = [(dist(q, v.emb), v.id) for v in self.items]
        r.sort(key=lambda p: p[0])
        return r[:k]

    def remove(self, item_id: int) -> None:
        self.items = [v for v in self.items if v.id != item_id]


# =====================================================================
#  KD-TREE
# =====================================================================

@dataclass
class _KDNode:
    item: VectorItem
    key: np.ndarray  # the vector used for splitting (see KDTree.normalize)
    left: Optional["_KDNode"] = None
    right: Optional["_KDNode"] = None


class KDTree:
    """Binary space partitioning tree. Degrades toward brute force in high
    dimensions (see README's "Why HNSW Wins" section) — kept faithful to
    that limitation rather than "fixed", since the whole point of the demo
    is to *show* the degradation.
    """

    def __init__(self, dims: int, normalize: bool = False) -> None:
        """Pruning compares coordinates, which is only valid for a distance
        that coordinates bound. That holds for Euclidean and Manhattan. For
        cosine, pass normalize=True: the tree then splits on unit vectors,
        where cosine distance = (Euclidean distance)^2 / 2.
        """
        self.dims = dims
        self.normalize = normalize
        self.root: Optional[_KDNode] = None

    def _key(self, v: np.ndarray) -> np.ndarray:
        if not self.normalize:
            return v
        norm = np.linalg.norm(v)
        return v / norm if norm >= 1e-9 else np.zeros_like(v)

    def _bound(self, diff: float) -> float:
        """Smallest possible distance to a point beyond the splitting plane."""
        # The small slack absorbs float32 rounding.
        return 0.5 * diff * diff - 1e-6 if self.normalize else abs(diff) - 1e-6

    def _insert(self, node: Optional[_KDNode], v: VectorItem, key: np.ndarray, depth: int) -> _KDNode:
        if node is None:
            return _KDNode(item=v, key=key)
        axis = depth % self.dims
        if key[axis] < node.key[axis]:
            node.left = self._insert(node.left, v, key, depth + 1)
        else:
            node.right = self._insert(node.right, v, key, depth + 1)
        return node

    def insert(self, v: VectorItem) -> None:
        self.root = self._insert(self.root, v, self._key(v.emb), 0)

    def _knn(self, node: Optional[_KDNode], q: np.ndarray, qkey: np.ndarray, k: int, depth: int,
             dist: DistFn, heap: list[tuple[float, int, VectorItem]]) -> None:
        if node is None:
            return
        dn = dist(q, node.item.emb)
        # max-heap via negated distance (heapq is a min-heap)
        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, node.item.id, node.item))
            if len(heap) > k:
                heapq.heappop(heap)

        axis = depth % self.dims
        diff = float(qkey[axis] - node.key[axis])
        closer, farther = (node.left, node.right) if diff < 0 else (node.right, node.left)
        self._knn(closer, q, qkey, k, depth + 1, dist, heap)
        if len(heap) < k or self._bound(diff) < -heap[0][0]:
            self._knn(farther, q, qkey, k, depth + 1, dist, heap)

    def knn(self, q: np.ndarray, k: int, dist: DistFn) -> list[tuple[float, int]]:
        heap: list[tuple[float, int, VectorItem]] = []
        self._knn(self.root, q, self._key(q), k, 0, dist, heap)
        r = [(-neg_d, item_id) for neg_d, item_id, _ in heap]
        r.sort(key=lambda p: p[0])
        return r

    def rebuild(self, items: list[VectorItem]) -> None:
        self.root = None
        for v in items:
            self.insert(v)


# =====================================================================
#  HNSW — Hierarchical Navigable Small World
# =====================================================================

@dataclass
class _HNode:
    item: VectorItem
    max_layer: int
    nbrs: list[list[int]] = field(default_factory=list)


class HNSW:
    """Multilayer proximity graph. Search is a greedy descent from the top layer down to an entry point, then a beam search (`ef`) at
    layer 0. Defaults: M=16, M0=2*M, ef_build=200.
    """

    def __init__(self, m: int = 16, ef_build: int = 200, seed: int = 42) -> None:
        self.M = m
        self.M0 = 2 * m
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(m)
        self.rng = random.Random(seed)
        self.G: dict[int, _HNode] = {}
        self.top_layer = -1
        self.entry_pt: Optional[int] = None

    def _rand_level(self) -> int:
        u = self.rng.random()
        # guard against log(0)
        u = max(u, 1e-12)
        return int(math.floor(-math.log(u) * self.mL))

    def _search_layer(self, q: np.ndarray, ep: int, ef: int, layer: int,
                       dist: DistFn) -> list[tuple[float, int]]:
        visited = {ep}
        d0 = dist(q, self.G[ep].item.emb)
        candidates = [(d0, ep)]  # min-heap
        found: list[tuple[float, int]] = [(-d0, ep)]  # max-heap (negated)
        heapq.heapify(candidates)
        heapq.heapify(found)

        while candidates:
            cd, cid = heapq.heappop(candidates)
            if len(found) >= ef and cd > -found[0][0]:
                break
            node = self.G.get(cid)
            if node is None or layer >= len(node.nbrs):
                continue
            for nid in node.nbrs[layer]:
                if nid in visited or nid not in self.G:
                    continue
                visited.add(nid)
                nd = dist(q, self.G[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(candidates, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        res = [(-neg_d, nid) for neg_d, nid in found]
        res.sort(key=lambda p: p[0])
        return res

    def _select_nbrs(self, cands: list[tuple[float, int]], max_m: int, dist: DistFn) -> list[int]:
        """Pick neighbours in different directions (HNSW paper, algorithm 4).

        Taking only the closest candidates links a cluster to itself and leaves
        no way out of it. So a candidate is skipped if it is closer to an
        already chosen neighbour than to the node itself. Free places are then
        filled with the closest skipped ones.
        """
        chosen: list[int] = []
        skipped: list[int] = []
        for d, nid in cands:
            if len(chosen) >= max_m:
                break
            emb = self.G[nid].item.emb
            if all(d <= dist(emb, self.G[c].item.emb) for c in chosen):
                chosen.append(nid)
            else:
                skipped.append(nid)
        return chosen + skipped[:max_m - len(chosen)]

    def insert(self, item: VectorItem, dist: DistFn) -> None:
        item_id = item.id
        lvl = self._rand_level()
        self.G[item_id] = _HNode(item=item, max_layer=lvl, nbrs=[[] for _ in range(lvl + 1)])

        if self.entry_pt is None:
            self.entry_pt = item_id
            self.top_layer = lvl
            return

        ep = self.entry_pt
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(self.G[ep].nbrs):
                w = self._search_layer(item.emb, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]

        for lc in range(min(self.top_layer, lvl), -1, -1):
            w = self._search_layer(item.emb, ep, self.ef_build, lc, dist)
            max_m = self.M0 if lc == 0 else self.M
            # A new node gets M links; the bottom layer may later grow to M0.
            sel = self._select_nbrs(w, self.M, dist)
            self.G[item_id].nbrs[lc] = sel

            for nid in sel:
                if nid not in self.G:
                    continue
                nnode = self.G[nid]
                if len(nnode.nbrs) <= lc:
                    nnode.nbrs.extend([] for _ in range(lc + 1 - len(nnode.nbrs)))
                conn = nnode.nbrs[lc]
                conn.append(item_id)
                if len(conn) > max_m:
                    ds = [(dist(nnode.item.emb, self.G[c].item.emb), c)
                          for c in conn if c in self.G]
                    ds.sort(key=lambda p: p[0])
                    nnode.nbrs[lc] = self._select_nbrs(ds, max_m, dist)

            if w:
                ep = w[0][1]

        if lvl > self.top_layer:
            self.top_layer = lvl
            self.entry_pt = item_id

    def knn(self, q: np.ndarray, k: int, ef: int, dist: DistFn) -> list[tuple[float, int]]:
        if self.entry_pt is None:
            return []
        ep = self.entry_pt
        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.G[ep].nbrs):
                w = self._search_layer(q, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]
        w = self._search_layer(q, ep, max(ef, k), 0, dist)
        return w[:k]

    def remove(self, item_id: int) -> None:
        if item_id not in self.G:
            return
        for node in self.G.values():
            for layer in node.nbrs:
                if item_id in layer:
                    layer.remove(item_id)
        if self.entry_pt == item_id:
            self.entry_pt = next((nid for nid in self.G if nid != item_id), None)
        del self.G[item_id]
        if self.entry_pt is None:
            self.top_layer = -1

    def get_info(self) -> dict:
        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes = []
        edges = []
        for item_id, node in self.G.items():
            nodes.append({
                "id": item_id,
                "metadata": node.item.metadata,
                "category": node.item.category,
                "maxLyr": node.max_layer,
            })
            for lc in range(min(node.max_layer, max_l - 1) + 1):
                nodes_per_layer[lc] += 1
                if lc < len(node.nbrs):
                    for nid in node.nbrs[lc]:
                        if item_id < nid:
                            edges_per_layer[lc] += 1
                            edges.append({"src": item_id, "dst": nid, "lyr": lc})
        return {
            "topLayer": self.top_layer,
            "nodeCount": len(self.G),
            "nodesPerLayer": nodes_per_layer,
            "edgesPerLayer": edges_per_layer,
            "nodes": nodes,
            "edges": edges,
        }

    def size(self) -> int:
        return len(self.G)
