"""FastAPI port of the C++ httplib server in main.cpp.

Every route below matches the original REST API 1:1 (same paths, same
query/body params, same JSON shape) so the existing index.html frontend
works against this server unmodified.

Run:
    uvicorn app.main:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .chunker import chunk_text
from .demo_data import load_demo
from .distances import get_dist_fn
from .ollama_client import OllamaClient
from .store import DocumentDB, VectorDB

DIMS = 16  # demo vectors; doc embeddings dimension is determined at runtime

app = FastAPI(title="Pathwise")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

db = VectorDB(DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.on_event("startup")
def _startup() -> None:
    load_demo(db)
    up = ollama.is_available()
    print("=== Pathwise ===")
    print("Pathwise server starting...")
    print(f"{db.size()} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print(f"Ollama: {'ONLINE' if up else 'OFFLINE (install from ollama.com)'}")
    if up:
        print(f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}")


# =====================================================================
#  REQUEST BODIES
# =====================================================================

class InsertBody(BaseModel):
    metadata: str
    category: str = ""
    embedding: list[float]


class DocInsertBody(BaseModel):
    title: str
    text: str


class DocAskBody(BaseModel):
    question: str
    k: int = 3


# =====================================================================
#  DEMO VECTOR ENDPOINTS
# =====================================================================

def _parse_vec(s: str) -> list[float]:
    if not s:
        return []
    out = []
    for t in s.split(","):
        try:
            out.append(float(t))
        except ValueError:
            pass
    return out


@app.get("/search")
def search(v: str = "", k: int = 5, metric: str = "cosine", algo: str = "hnsw"):
    q = _parse_vec(v)
    if len(q) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"})
    out = db.search(np.array(q, dtype=np.float32), k, metric, algo)
    return {
        "results": [
            {"id": h.id, "metadata": h.meta, "category": h.cat,
             "distance": round(h.dist, 6), "embedding": [round(x, 4) for x in h.emb]}
            for h in out.hits
        ],
        "latencyUs": out.us,
        "algo": out.algo,
        "metric": out.metric,
    }


@app.post("/insert")
def insert(body: InsertBody):
    if len(body.embedding) != DIMS:
        return JSONResponse({"error": "invalid body"})
    item_id = db.insert(body.metadata, body.category,
                         np.array(body.embedding, dtype=np.float32),
                         get_dist_fn("cosine"))
    return {"id": item_id}


@app.delete("/delete/{item_id}")
def delete(item_id: int):
    return {"ok": db.remove(item_id)}


@app.get("/items")
def items():
    return [
        {"id": v.id, "metadata": v.metadata, "category": v.category,
         "embedding": [round(x, 4) for x in v.emb.tolist()]}
        for v in db.all()
    ]


@app.get("/benchmark")
def benchmark(v: str = "", k: int = 5, metric: str = "cosine"):
    q = _parse_vec(v)
    if len(q) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"})
    b = db.benchmark(np.array(q, dtype=np.float32), k, metric)
    return {"bruteforceUs": b.bf_us, "kdtreeUs": b.kd_us,
            "hnswUs": b.hnsw_us, "itemCount": b.n}


@app.get("/hnsw-info")
def hnsw_info():
    return db.hnsw_info()


@app.get("/stats")
def stats():
    return {
        "count": db.size(),
        "dims": DIMS,
        "algorithms": ["bruteforce", "kdtree", "hnsw"],
        "metrics": ["euclidean", "cosine", "manhattan"],
    }


@app.get("/status")
def status():
    up = ollama.is_available()
    return {
        "ollamaAvailable": up,
        "embedModel": ollama.embed_model,
        "genModel": ollama.gen_model,
        "docCount": doc_db.size(),
        "docDims": doc_db.get_dims(),
        "demoDims": DIMS,
        "demoCount": db.size(),
    }


# =====================================================================
#  DOCUMENT + RAG ENDPOINTS
# =====================================================================

@app.post("/doc/insert")
def doc_insert(body: DocInsertBody):
    if not body.title or not body.text:
        return JSONResponse({"error": "need title and text"})

    chunks = chunk_text(body.text, 250, 30)
    ids = []
    for i, chunk in enumerate(chunks):
        emb = ollama.embed(chunk)
        if emb is None:
            return JSONResponse({
                "error": "Ollama unavailable. Install from https://ollama.com then run: "
                         "ollama pull nomic-embed-text && ollama pull llama3.2"
            })
        title = f"{body.title} [{i + 1}/{len(chunks)}]" if len(chunks) > 1 else body.title
        ids.append(doc_db.insert(title, chunk, emb))

    return {"ids": ids, "chunks": len(chunks), "dims": doc_db.get_dims()}


@app.delete("/doc/delete/{item_id}")
def doc_delete(item_id: int):
    return {"ok": doc_db.remove(item_id)}


@app.get("/doc/list")
def doc_list():
    out = []
    for d in doc_db.all():
        preview = d.text[:120] + ("…" if len(d.text) > 120 else "")
        out.append({
            "id": d.id, "title": d.title, "preview": preview,
            "words": len(d.text.split()),
        })
    return out


@app.post("/doc/search")
def doc_search(body: DocAskBody):
    if not body.question:
        return JSONResponse({"error": "need question"})
    q_emb = ollama.embed(body.question)
    if q_emb is None:
        return JSONResponse({"error": "Ollama unavailable"})
    hits = doc_db.search(q_emb, body.k)
    return {
        "contexts": [
            {"id": d.id, "title": d.title, "distance": round(dist, 4)}
            for dist, d in hits
        ]
    }


@app.post("/doc/ask")
def doc_ask(body: DocAskBody):
    if not body.question:
        return JSONResponse({"error": "need question"})

    q_emb = ollama.embed(body.question)
    if q_emb is None:
        return JSONResponse({"error": "Ollama unavailable"})

    hits = doc_db.search(q_emb, body.k)

    ctx = "".join(f"[{i + 1}] {d.title}:\n{d.text}\n\n" for i, (_, d) in enumerate(hits))
    prompt = (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
        "'the context doesn't mention'. Just answer the question naturally.\n\n"
        f"Context:\n{ctx}"
        f"Question: {body.question}\n\n"
        "Answer:"
    )
    answer = ollama.generate(prompt)

    return {
        "answer": answer,
        "model": ollama.gen_model,
        "contexts": [
            {"id": d.id, "title": d.title, "text": d.text, "distance": round(dist, 4)}
            for dist, d in hits
        ],
        "docCount": doc_db.size(),
    }


# =====================================================================
#  STATIC FRONTEND
# =====================================================================

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
