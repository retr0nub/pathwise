# Pathwise — Vector Search & RAG Engine

A **vector search engine and Retrieval-Augmented Generation (RAG) application** built from scratch in Python.

Pathwise implements **HNSW, KD-Tree, and Brute Force KNN search** and exposes them through a **FastAPI REST API** and interactive web UI. It also supports real document embeddings through **Ollama**, semantic retrieval with HNSW, and local LLM-based answer generation.

> **Built to understand and demonstrate how modern vector search and RAG systems work under the hood.**

---

## 🚀 What Pathwise Does

Pathwise provides two related capabilities:

### 1. Vector Search

Store vectors and search for the most similar vectors using:

- **HNSW** — approximate nearest-neighbor search
- **KD-Tree** — spatial nearest-neighbor search
- **Brute Force** — exact KNN baseline

Supported distance metrics:

- Cosine
- Euclidean
- Manhattan

### 2. RAG

Pathwise can ingest real documents, generate embeddings, retrieve relevant chunks, and use a local LLM to generate answers.

```text
Document
   │
   ▼
Chunking
   │
   ▼
Embedding Model
   │
   ▼
Vector Embeddings
   │
   ▼
HNSW Index
   │
   ▼
Semantic Retrieval
   │
   ▼
Relevant Context
   │
   ▼
Local LLM
   │
   ▼
Answer
```

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **HNSW** | Hierarchical Navigable Small World approximate nearest-neighbor search |
| **KD-Tree** | Recursive spatial partitioning for nearest-neighbor search |
| **Brute Force** | Exact KNN search used as a baseline |
| **Multiple Distance Metrics** | Cosine, Euclidean, and Manhattan |
| **NumPy Vector Math** | Efficient vector and distance calculations |
| **Semantic Search** | Search vectors based on similarity rather than exact keyword matching |
| **Real Embeddings** | Generate 768-dimensional embeddings using Ollama `nomic-embed-text` |
| **RAG Pipeline** | Chunk → embed → index → retrieve → generate |
| **Local LLM** | Generate answers using Ollama `llama3.2` |
| **FastAPI Backend** | REST API for vector search, documents, benchmarking, and RAG |
| **Interactive Web UI** | Search, benchmarks, document ingestion, and AI Q&A |
| **HNSW Inspection** | Inspect graph structure and layer statistics |
| **Benchmarking** | Compare search latency across algorithms |

---

## 🏗️ Architecture

```text
                         ┌──────────────────────┐
                         │       Web UI         │
                         │     HTML / JS        │
                         └──────────┬───────────┘
                                    │ HTTP
                                    ▼
                         ┌──────────────────────┐
                         │       FastAPI        │
                         │      REST API        │
                         └──────────┬───────────┘
                                    │
                ┌───────────────────┴───────────────────┐
                │                                       │
                ▼                                       ▼
       ┌─────────────────┐                     ┌─────────────────┐
       │     VectorDB    │                     │   DocumentDB    │
       │                 │                     │                 │
       │ • Brute Force   │                     │ • HNSW          │
       │ • KD-Tree       │                     │ • Embeddings    │
       │ • HNSW          │                     │ • Chunks        │
       └────────┬────────┘                     └────────┬────────┘
                │                                       │
                │                                       ▼
                │                              ┌─────────────────┐
                │                              │ Ollama Embedding│
                │                              │ nomic-embed-text│
                │                              └────────┬────────┘
                │                                       │
                │                                       ▼
                │                              ┌─────────────────┐
                │                              │ Semantic Search │
                │                              │      HNSW       │
                │                              └────────┬────────┘
                │                                       │
                │                                       ▼
                │                              ┌─────────────────┐
                │                              │   Ollama LLM    │
                │                              │    llama3.2      │
                │                              └────────┬────────┘
                │                                       │
                └───────────────────────────────────────┤
                                                        ▼
                                                     Answer
```

---

## 🧠 How the Vector Search Works

### Brute Force

Brute Force compares the query vector against every stored vector.

```text
Query
  │
  ├──► Vector 1
  ├──► Vector 2
  ├──► Vector 3
  ├──► ...
  └──► Vector N
        │
        ▼
   Calculate distance
        │
        ▼
     Sort results
        │
        ▼
      Top K
```

It provides an **exact ground-truth baseline**, making it useful for evaluating approximate algorithms.

Approximate work:

```text
O(N · D)
```

where `N` is the number of vectors and `D` is the vector dimensionality.

---

### KD-Tree

KD-Tree recursively partitions the vector space across dimensions.

```text
                  Root
                /      \
              Left     Right
             /  \      /   \
           ...  ...   ...   ...
```

During search, branches can be pruned when their distance bounds cannot improve the current candidates.

Coordinate-based pruning is not valid for raw cosine distance, so cosine searches use a second tree built on unit vectors. There, cosine distance equals half the squared Euclidean distance, and pruning is exact.

KD-Trees can work well for lower-dimensional data, but their effectiveness decreases as dimensionality increases due to the **curse of dimensionality**.

---

### HNSW

**Hierarchical Navigable Small World** represents vectors as a multilayer proximity graph.

```text
Layer 2:          A -------- D

Layer 1:          A ---- C ---- D ---- F

Layer 0:      A -- B -- C -- D -- E -- F -- G
```

Search starts from the upper layers to quickly move toward the relevant region and then performs a wider search at the bottom layer.

Pathwise currently uses:

```text
M = 16
ef_construction = 200
random seed = 42
```

The implementation uses approximate nearest-neighbor search to reduce the amount of the vector space that needs to be explored.

---

## 📐 Distance Metrics

Pathwise supports three distance functions.

### Cosine Distance

Measures the angular difference between vectors.

Useful for semantic embeddings where direction is more important than magnitude.

### Euclidean Distance

Measures straight-line distance between vectors.

```text
distance(a, b) = ||a - b||
```

### Manhattan Distance

Measures the sum of absolute coordinate differences.

```text
distance(a, b) = Σ |aᵢ - bᵢ|
```

The underlying vector mathematics is handled using **NumPy**, while the search algorithms and data structures are implemented in Python.

---

## 🤖 RAG Pipeline

Pathwise uses vector search as the retrieval layer of a local RAG system.

### Document Ingestion

```text
Raw Document
     │
     ▼
Text Chunking
     │
     │ 250-word chunks
     │ 30-word overlap
     ▼
Ollama Embedding Model
     │
     ▼
768D Embedding
     │
     ▼
HNSW Index
```

Long documents are divided into overlapping chunks so that relevant information can be retrieved independently.

### Question Answering

```text
User Question
      │
      ▼
Question Embedding
      │
      ▼
HNSW Semantic Search
      │
      ▼
Top Relevant Chunks
      │
      ▼
Prompt + Retrieved Context
      │
      ▼
Llama 3.2
      │
      ▼
Generated Answer
```

This demonstrates the typical retrieval flow behind modern RAG applications.

---

## 🛠️ Tech Stack

### Backend

- Python 3.10+
- FastAPI
- Uvicorn
- Pydantic

### Algorithms & Data Processing

- NumPy
- HNSW
- KD-Tree
- KNN
- Cosine distance
- Euclidean distance
- Manhattan distance

### AI / GenAI

- Ollama
- `nomic-embed-text`
- `llama3.2`
- Vector embeddings
- Retrieval-Augmented Generation (RAG)

### Frontend

- HTML
- CSS
- JavaScript

---

## 📁 Project Structure

```text
pathwise/
│
├── app/
│   ├── main.py             # FastAPI application and REST routes
│   ├── algorithms.py       # Brute Force, KD-Tree, and HNSW
│   ├── store.py            # VectorDB and DocumentDB
│   ├── distances.py        # Cosine / Euclidean / Manhattan
│   ├── ollama_client.py    # Ollama HTTP client
│   ├── chunker.py          # Text chunking for RAG
│   ├── demo_data.py        # Preloaded 16D demo vectors
│   └── types.py            # Vector and document models
│
├── static/
│   └── index.html           # Web interface
│
├── requirements.txt
├── run.py                   # One-command launcher
├── run.bat                  # Windows launcher
├── run.sh                   # Linux/macOS launcher
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Git
- Ollama — required for document embeddings and RAG

### Quick Start

The easiest way to start Pathwise is:

```bash
python run.py
```

The launcher can:

- install missing Python dependencies
- start Ollama when available
- pull the required Ollama models
- start the FastAPI server
- open the application in your browser

Useful options:

```bash
python run.py --no-browser
python run.py --port 9000
python run.py --skip-ollama
```

### Manual Setup

#### 1. Install dependencies

```bash
pip install -r requirements.txt
```

#### 2. Install Ollama

Install Ollama, then pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

The demo vector-search functionality does **not** require Ollama.

Ollama is required for:

- document embeddings
- semantic document search
- RAG question answering

#### 3. Start the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Open:

```text
http://localhost:8080
```

FastAPI interactive documentation:

```text
http://localhost:8080/docs
```

---

## 🖥️ Using the Application

### Search

The Search interface lets you:

1. Enter a query vector.
2. Select an algorithm:
   - HNSW
   - KD-Tree
   - Brute Force
3. Select a distance metric:
   - Cosine
   - Euclidean
   - Manhattan
4. Choose `K`.
5. Run the search.
6. Compare algorithm latency.

The demo database contains:

```text
20 vectors
16 dimensions
4 semantic categories
```

---

### Documents

The Documents interface supports real text embeddings.

1. Enter a document title.
2. Paste document text.
3. Click **Embed & Insert**.
4. Pathwise splits the document into overlapping chunks.
5. Each chunk is converted into an embedding.
6. The embeddings are inserted into the document HNSW index.

---

### Ask AI

After adding documents:

1. Enter a question.
2. Pathwise embeds the question.
3. HNSW searches the document vectors.
4. The most relevant chunks are retrieved.
5. Retrieved context is passed to `llama3.2`.
6. The model generates the answer.

---

## 🔌 REST API

The server runs on:

```text
http://localhost:8080
```

### Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search` | KNN search |
| `POST` | `/insert` | Insert a demo vector |
| `DELETE` | `/delete/{id}` | Delete a vector |
| `GET` | `/items` | List stored vectors |
| `GET` | `/benchmark` | Compare algorithms |
| `GET` | `/hnsw-info` | HNSW graph statistics |
| `GET` | `/stats` | Vector database statistics |

### Document & RAG Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/doc/insert` | Embed and store a document |
| `GET` | `/doc/list` | List stored document chunks |
| `DELETE` | `/doc/delete/{id}` | Delete a document chunk |
| `POST` | `/doc/search` | Semantic search over documents |
| `POST` | `/doc/ask` | Retrieve context and generate an answer |
| `GET` | `/status` | Ollama and system status |

### Example Search

```text
GET /search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=5&metric=cosine&algo=hnsw
```

### Example Document Insert

```json
POST /doc/insert

{
  "title": "Operating Systems Notes",
  "text": "An operating system manages hardware resources and provides services to applications."
}
```

### Example RAG Query

```json
POST /doc/ask

{
  "question": "What does an operating system do?",
  "k": 3
}
```

---

## 📊 Benchmarking

Pathwise can run the same query through all three search implementations:

```text
             Search Query
                  │
       ┌──────────┼──────────┐
       ▼          ▼          ▼
  Brute Force  KD-Tree     HNSW
       │          │          │
       ▼          ▼          ▼
     Exact      Exact    Approximate
       │          │          │
       └──────────┼──────────┘
                  ▼
             Compare latency
```

The bundled demo dataset contains only 20 vectors, so the built-in benchmark is primarily for demonstrating the algorithms.

To measure speed and recall on larger datasets:

```bash
python benchmarks/benchmark.py 5000 64
```

Run the tests with `pip install pytest httpx` and `pytest tests/ -v`.

For meaningful scalability testing, larger datasets should be used and evaluated using:

- Search latency
- Throughput
- Memory usage
- Recall@K
- Index construction time

---

## 🔐 Concurrency

Pathwise protects shared in-memory vector and document stores using locking around critical operations.

This allows the backend to safely handle concurrent access to the in-memory indexes within the application's process.

---

## ⚙️ Design Decisions

### Why implement the algorithms ourselves?

Instead of hiding vector search behind a third-party vector database, Pathwise implements the core search structures directly.

This makes it possible to understand:

- how vectors are indexed
- how nearest neighbors are found
- how HNSW navigates its graph
- why KD-Trees degrade with high-dimensional data
- how approximate search differs from exact search

### Why NumPy?

The algorithms remain implemented in Python, while NumPy performs the underlying vector mathematics.

```text
Python
 ├── HNSW graph logic
 ├── KD-Tree logic
 ├── KNN logic
 ├── indexing
 └── API / storage
          │
          ▼
       NumPy
 ├── vector arrays
 ├── norms
 ├── dot products
 └── distance calculations
```

This provides efficient numerical operations without replacing the core algorithms with a third-party vector-search implementation.

### Why HNSW for real embeddings?

The demo vectors are only 16-dimensional, but real embedding vectors can have hundreds of dimensions.

KD-Trees generally become less effective as dimensionality increases, while HNSW uses graph navigation rather than axis-aligned spatial partitioning.

Therefore, the document/RAG pipeline uses **HNSW** for its embedding index.

### Why Ollama?

Ollama allows the embedding and generation pipeline to run locally without requiring a hosted AI API.

---

## ⚠️ Current Limitations

Pathwise is an educational and portfolio implementation rather than a production vector database.

Current limitations include:

- the search indexes live in memory; documents are saved in SQLite and re-indexed on start
- demo vectors are not saved
- on small datasets, brute force as one NumPy matrix operation is faster than this pure-Python HNSW
- the bundled demo dataset is small
- no persistent index snapshots
- no distributed/sharded indexing
- no authentication or authorization
- no production-grade rate limiting
- no dedicated monitoring system
- RAG quality depends on the selected embedding and LLM models

---

## 🔮 Future Improvements

- [x] Persistent document storage
- [ ] Persistent index snapshots
- [ ] Configurable HNSW `M` and `efSearch`
- [x] HNSW neighbor-selection heuristic
- [x] Recall@K evaluation against brute-force ground truth
- [ ] Large-scale benchmarks: 10K / 100K / 1M vectors
- [ ] Memory and throughput benchmarking
- [ ] RAG source citations
- [x] Grounded answers (context only)
- [ ] Authentication and API keys
- [ ] Structured logging and monitoring
- [x] Automated unit tests
- [ ] CI/CD pipeline
- [ ] Docker support

---

## 🎯 What This Project Demonstrates

Pathwise combines core software engineering with modern AI infrastructure:

```text
Data Structures
       +
Algorithms
       +
Backend Engineering
       +
Vector Search
       +
Embeddings
       +
RAG
       +
Local LLM Inference
       ↓
AI-Enabled Backend System
```

The project demonstrates both sides of a modern AI application:

**Retrieval infrastructure**

```text
Vectors → Indexing → Similarity Search → Relevant Context
```

and

**Generation**

```text
Context → Prompt → LLM → Answer
```

This makes Pathwise useful as a practical demonstration of **backend engineering, algorithms, semantic search, and modern GenAI architecture**.

---

## 📄 License

MIT
