# MiniRAG Studio

> **Zero-dependency, pure-Python Hybrid RAG (BM25 + TF-IDF Cosine + RRF) local notes Q&A studio with inline source citations.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies: Zero](https://img.shields.io/badge/Dependencies-Zero%20(Stdlib%20Only)-10B981)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**MiniRAG Studio** is a lightweight, privacy-first local Retrieval-Augmented Generation (RAG) engine built **from scratch using only the Python standard library** (`sqlite3`, `http.server`, `math`, `urllib`). Drop your study notes (`.md`, `.txt`, `.tex`) into `docs/` or upload them via the Web UI, and ask questions with verifiable `[1][2]` inline citations and transparent retrieval scores.

## Architecture

```mermaid
flowchart LR
    A["Local Notes (.md/.txt/.tex)"] --> B["Sliding-Window Chunker"]
    B --> C["Bilingual Tokenizer (EN + CJK Bigram)"]
    C --> D[("SQLite Index")]
    Q["User Question"] --> C
    D --> E1["BM25 Scorer"]
    D --> E2["TF-IDF Cosine Scorer"]
    E1 --> F["Reciprocal Rank Fusion (RRF)"]
    E2 --> F
    F --> G["Top-K Evidence Chunks"]
    G --> H["Grounded LLM Prompt (DeepSeek API)"]
    H --> I["Answer with [1][2] Citations + Score Breakdown"]
```

## Key Features

- **Zero External Dependencies**: Runs out-of-the-box with Python 3 standard library—no LangChain, no heavy vector DBs, no `pip install` headaches.
- **Hybrid Retrieval from Scratch**: Implements **BM25** (`k1=1.5, b=0.75`), **TF-IDF Cosine Similarity**, and **Reciprocal Rank Fusion (`RRF`, `k=60`)** in clean, readable Python (`rag_engine.py`).
- **Bilingual Chinese + English Support**: Uses English word extraction + CJK unigram/bigram tokenization for accurate Chinese & English note retrieval without external segmentation libraries.
- **Strict Inline Citations**: Every answer cites exact retrieved chunks (`[1]`, `[2]`) with expandable evidence cards showing BM25, TF-IDF, and RRF scores.
- **Modern Local Web UI**: Dark-mode split-pane interface with file upload, paste-to-note modal, Top-K slider, and real-time latency/token telemetry.

## Quick Start

```bash
git clone https://github.com/chuqinyao/mini-rag.git
cd mini-rag

# Optional: set your DeepSeek API key for LLM grounded Q&A (works in retrieval-only mode without a key)
export DEEPSEEK_API_KEY="your-deepseek-api-key"

# Launch the local web studio
python3 app.py
```

Then open **http://127.0.0.1:8765** in your browser!

## Run Unit Tests

```bash
python3 -m unittest discover -s tests -v
```

## Project Structure

```text
mini-rag/
├── app.py                  # Zero-dependency ThreadingHTTPServer + REST API
├── rag_engine.py           # Chunker, bilingual tokenizer, BM25, TF-IDF, RRF, SQLite store
├── static/
│   └── index.html          # Single-file modern dark-mode Web UI
├── docs/                   # Local Markdown/Text knowledge base (3 sample notes included)
├── tests/
│   └── test_rag.py         # Unit tests for tokenizer, chunker & hybrid retrieval
├── LICENSE                 # MIT License
└── README.md
```

## Author

**Qinyao Chu (褚沁尧)** — Independent Researcher & CS Student (`chuqinyao@qq.com`)
