#!/usr/bin/env python3
"""
MiniRAG Engine: Zero-dependency pure-Python Hybrid RAG (BM25 + TF-IDF Cosine + RRF)
with SQLite persistence and bilingual (Chinese + English) tokenization.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"

CJK_RANGE = re.compile(r"[\u4e00-\u9fff]+")
EN_WORD = re.compile(r"[a-zA-Z0-9_+#]+")

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "at", "to",
    "for", "and", "or", "with", "by", "as", "it", "this", "that", "be", "from",
    "的", "了", "在", "是", "和", "与", "或", "有", "我", "你", "他", "这", "那",
}


def tokenize(text: str) -> List[str]:
    """Bilingual tokenizer: English lowercased words + Chinese unigrams & bigrams."""
    tokens: List[str] = []
    # English / alphanumeric terms
    for w in EN_WORD.findall(text.lower()):
        if len(w) > 1 and w not in STOPWORDS:
            tokens.append(w)
    # Chinese character unigrams + bigrams for strong CJK retrieval without external libs
    for seg in CJK_RANGE.findall(text):
        for ch in seg:
            if ch not in STOPWORDS:
                tokens.append(ch)
        for i in range(len(seg) - 1):
            tokens.append(seg[i : i + 2])
    return tokens


def chunk_text(text: str, chunk_size: int = 420, overlap: int = 80) -> List[str]:
    """Paragraph-aware sliding-window text chunker."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[str] = []
    buf = ""

    for para in paragraphs:
        if len(buf) + len(para) + 2 <= chunk_size:
            buf = f"{buf}\n\n{para}" if buf else para
        else:
            if buf:
                chunks.append(buf)
                tail = buf[-overlap:] if overlap > 0 and len(buf) > overlap else ""
                buf = f"{tail}\n\n{para}".strip() if tail else para
            else:
                buf = para
            # Split overly long single paragraphs
            while len(buf) > chunk_size:
                chunks.append(buf[:chunk_size].strip())
                step = max(1, chunk_size - overlap)
                buf = buf[step:].strip()
    if buf:
        chunks.append(buf)
    return chunks


@dataclass
class RetrievedChunk:
    chunk_id: int
    source: str
    chunk_index: int
    content: str
    bm25_score: float
    tfidf_score: float
    rrf_score: float


class MiniRAGEngine:
    """SQLite-backed Hybrid Retrieval Engine (BM25 + TF-IDF Cosine + RRF)."""

    def __init__(self, db_path: Path, docs_dir: Path, chunk_size: int = 420, overlap: int = 80):
        self.db_path = Path(db_path)
        self.docs_dir = Path(docs_dir)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    tokens_json TEXT NOT NULL,
                    doc_len INTEGER NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_source ON chunks(source)")

    def index_document(self, filename: str, content: str) -> int:
        """Save note to docs_dir and (re)index its chunks into SQLite."""
        safe_name = Path(filename).name
        if not safe_name.endswith((".md", ".txt", ".tex")):
            safe_name += ".md"
        (self.docs_dir / safe_name).write_text(content, encoding="utf-8")
        return self._index_chunks(safe_name, content)

    def _index_chunks(self, source: str, content: str) -> int:
        chunks = chunk_text(content, self.chunk_size, self.overlap)
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE source = ?", (source,))
            for idx, ch in enumerate(chunks):
                toks = tokenize(ch)
                conn.execute(
                    "INSERT INTO chunks (source, chunk_index, content, tokens_json, doc_len) VALUES (?, ?, ?, ?, ?)",
                    (source, idx, ch, json.dumps(toks, ensure_ascii=False), len(toks)),
                )
        return len(chunks)

    def delete_document(self, filename: str) -> bool:
        safe_name = Path(filename).name
        fp = self.docs_dir / safe_name
        if fp.exists():
            fp.unlink()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chunks WHERE source = ?", (safe_name,))
            return cur.rowcount > 0

    def rebuild_index(self) -> Dict[str, int]:
        """Re-scan docs_dir and rebuild the entire SQLite index."""
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks")
        stats = {"files": 0, "chunks": 0}
        for fp in sorted(self.docs_dir.iterdir()):
            if fp.is_file() and fp.suffix.lower() in (".md", ".txt", ".tex"):
                text = fp.read_text(encoding="utf-8", errors="ignore")
                n = self._index_chunks(fp.name, text)
                stats["files"] += 1
                stats["chunks"] += n
        return stats

    def list_documents(self) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source, COUNT(*) as chunks, SUM(LENGTH(content)) as chars "
                "FROM chunks GROUP BY source ORDER BY source"
            ).fetchall()
        return [dict(r) for r in rows]

    def retrieve(self, query: str, top_k: int = 4, rrf_k: int = 60) -> List[RetrievedChunk]:
        """Hybrid retrieval combining BM25 and TF-IDF Cosine Similarity via RRF."""
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        with self._connect() as conn:
            rows = conn.execute("SELECT id, source, chunk_index, content, tokens_json, doc_len FROM chunks").fetchall()
        if not rows:
            return []

        n_docs = len(rows)
        docs_tokens = [json.loads(r["tokens_json"]) for r in rows]
        doc_tfs = [Counter(toks) for toks in docs_tokens]
        avg_dl = sum(r["doc_len"] for r in rows) / max(1, n_docs)

        # Document frequency
        df: Counter = Counter()
        for tf in doc_tfs:
            for term in tf:
                df[term] += 1

        # 1) BM25 scoring (k1=1.5, b=0.75)
        k1, b = 1.5, 0.75
        bm25_scores: List[float] = []
        for idx, tf in enumerate(doc_tfs):
            dl = rows[idx]["doc_len"] or 1
            score = 0.0
            for qt in q_tokens:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avg_dl)))
            bm25_scores.append(score)

        # 2) TF-IDF Cosine Similarity
        q_tf = Counter(q_tokens)
        q_vec: Dict[str, float] = {}
        for term, cnt in q_tf.items():
            if df[term] > 0:
                idf = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
                q_vec[term] = (1.0 + math.log(cnt)) * idf
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        tfidf_scores: List[float] = []
        for tf in doc_tfs:
            dot = 0.0
            d_sq = 0.0
            for term, cnt in tf.items():
                idf = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
                w = (1.0 + math.log(cnt)) * idf
                d_sq += w * w
                if term in q_vec:
                    dot += w * q_vec[term]
            d_norm = math.sqrt(d_sq) or 1.0
            tfidf_scores.append(dot / (q_norm * d_norm))

        # 3) Reciprocal Rank Fusion (RRF)
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(sorted(range(n_docs), key=lambda i: bm25_scores[i], reverse=True))}
        tfidf_ranks = {idx: rank + 1 for rank, idx in enumerate(sorted(range(n_docs), key=lambda i: tfidf_scores[i], reverse=True))}

        results: List[RetrievedChunk] = []
        for idx in range(n_docs):
            if bm25_scores[idx] <= 0 and tfidf_scores[idx] <= 0:
                continue
            rrf = 1.0 / (rrf_k + bm25_ranks[idx]) + 1.0 / (rrf_k + tfidf_ranks[idx])
            r = rows[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=r["id"],
                    source=r["source"],
                    chunk_index=r["chunk_index"],
                    content=r["content"],
                    bm25_score=round(bm25_scores[idx], 4),
                    tfidf_score=round(tfidf_scores[idx], 4),
                    rrf_score=round(rrf, 5),
                )
            )

        results.sort(key=lambda x: x.rrf_score, reverse=True)
        return results[:top_k]


def load_deepseek_key(project_root: Path) -> Optional[str]:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"].strip()
    for p in [project_root / ".env", Path.home() / ".hermes" / ".env"]:
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("DEEPSEEK_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return None


def generate_grounded_answer(
    query: str,
    retrieved: List[RetrievedChunk],
    api_key: Optional[str],
    model: str = DEFAULT_MODEL,
) -> Dict:
    """Call DeepSeek with strict citation grounding on retrieved chunks."""
    if not retrieved:
        return {
            "answer": "知识库中未检索到与该问题相关的内容。请先在左侧添加或上传相关笔记后再提问。",
            "latency_sec": 0.0,
            "total_tokens": 0,
            "model": "local-fallback",
        }
    if not api_key:
        return {
            "answer": "未检测到 `DEEPSEEK_API_KEY`，当前仅展示本地混合检索命中的原文片段（可在 `.env` 中配置 Key 开启大模型问答）。",
            "latency_sec": 0.0,
            "total_tokens": 0,
            "model": "retrieval-only",
        }

    context_blocks = []
    for i, ch in enumerate(retrieved, start=1):
        context_blocks.append(f"[{i}] (Source: {ch.source}, chunk #{ch.chunk_index})\n{ch.content}")
    context_text = "\n\n---\n\n".join(context_blocks)

    messages = [
        {
            "role": "system",
            "content": (
                "You are MiniRAG, a precise local knowledge-base study assistant. "
                "Answer the user's question strictly using the provided retrieved context snippets. "
                "Cite your sources inline using bracketed numbers like [1], [2]. "
                "If the retrieved snippets do not contain enough information, explicitly say so without hallucinating. "
                "Reply in the same language as the user's question (Chinese or English) and keep the explanation clear and structured."
            ),
        },
        {
            "role": "user",
            "content": f"Retrieved Context:\n{context_text}\n\nQuestion: {query}",
        },
    ]

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 900,
    }).encode("utf-8")

    req = urllib.request.Request(
        DEEPSEEK_API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        latency = round(time.perf_counter() - t0, 3)
        return {
            "answer": body["choices"][0]["message"]["content"],
            "latency_sec": latency,
            "total_tokens": body.get("usage", {}).get("total_tokens", 0),
            "model": body.get("model", model),
        }
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as e:
        return {
            "answer": f"调用大模型接口失败（但本地混合检索已完成，请查看下方引用片段）：{e}",
            "latency_sec": round(time.perf_counter() - t0, 3),
            "total_tokens": 0,
            "model": "error",
        }
