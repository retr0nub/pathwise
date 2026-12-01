import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import main
from app.algorithms import HNSW, BruteForce
from app.distances import cosine, get_dist_fn
from app.store import DocumentDB, VectorDB
from app.types import VectorItem


def clustered(n, dims, seed=1):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((20, dims))
    points = centers[rng.integers(0, 20, n)] + 0.2 * rng.standard_normal((n, dims))
    # Different lengths, so that cosine and Euclidean disagree.
    return (points * rng.uniform(0.2, 5, (n, 1))).astype(np.float32)


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "manhattan"])
def test_kdtree_matches_brute_force(metric):
    data = clustered(340, 16)
    data[0] = 0  # a zero vector is a special case for cosine
    db = VectorDB(16)
    for emb in data[:300]:
        db.insert("m", "c", emb, cosine)
    for item_id in range(5, 40):
        assert db.remove(item_id)
    for q in [*data[300:], np.zeros(16, dtype=np.float32)]:
        exact = [h.dist for h in db.search(q, 10, metric, "bruteforce").hits]
        tree = [h.dist for h in db.search(q, 10, metric, "kdtree").hits]
        assert tree == pytest.approx(exact, abs=1e-5)


def test_hnsw_recall_on_clustered_data():
    data = clustered(1050, 32)
    bf, hnsw = BruteForce(), HNSW()
    for i, emb in enumerate(data[:1000]):
        item = VectorItem(i, "", "", emb)
        bf.insert(item)
        hnsw.insert(item, cosine)
    hits = 0
    for q in data[1000:]:
        truth = {i for _, i in bf.knn(q, 10, cosine)}
        hits += len(truth & {i for _, i in hnsw.knn(q, 10, 50, cosine)})
    assert hits / 500 > 0.9


def test_hnsw_keeps_its_link_limit():
    hnsw = HNSW()
    for i, emb in enumerate(clustered(400, 8)):
        hnsw.insert(VectorItem(i, "", "", emb), cosine)
    for node in hnsw.G.values():
        for layer, links in enumerate(node.nbrs):
            assert len(links) <= (hnsw.M0 if layer == 0 else hnsw.M)
            assert len(links) == len(set(links))


def test_unknown_metric_falls_back_to_euclidean():
    assert get_dist_fn("nope") is get_dist_fn("euclidean")


def test_documents_survive_a_restart(tmp_path):
    path = tmp_path / "data" / "docs.db"
    db = DocumentDB(path)
    embs = clustered(3, 8)
    ids = [db.insert(f"t{i}", f"text {i}", e) for i, e in enumerate(embs)]
    db.remove(ids[0])
    db.conn.close()

    again = DocumentDB(path)
    assert [d.text for d in again.all()] == ["text 1", "text 2"]
    assert again.search(embs[2], 1)[0][1].text == "text 2"
    assert again.insert("new", "new", embs[0]) == ids[2] + 1
    again.conn.close()


class FakeOllama:
    gen_model = "fake"

    def __init__(self):
        self.prompts = []

    def embed(self, text):
        return np.array([1, 0] if "cat" in text else [0, 1], dtype=np.float32)

    def generate(self, prompt):
        self.prompts.append(prompt)
        return "an answer"


def test_ask_answers_only_from_documents(monkeypatch):
    fake = FakeOllama()
    monkeypatch.setattr(main, "ollama", fake)
    monkeypatch.setattr(main, "doc_db", DocumentDB())
    main.doc_insert(main.DocInsertBody(title="Cats", text="cat facts"))

    related = main.doc_ask(main.DocAskBody(question="cat?"))
    assert related["answer"] == "an answer"
    assert "cat facts" in fake.prompts[0] and "only the context" in fake.prompts[0]

    unrelated = main.doc_ask(main.DocAskBody(question="dog?"))
    assert unrelated["answer"] == main.NO_ANSWER
    assert len(fake.prompts) == 1
