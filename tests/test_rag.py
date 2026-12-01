#!/usr/bin/env python3
"""Unit tests for MiniRAG pure-Python Hybrid RAG Engine."""

import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag_engine import MiniRAGEngine, chunk_text, tokenize


class TestMiniRAG(unittest.TestCase):
    def test_bilingual_tokenize(self):
        toks = tokenize("DeepSeek CoT 思维链 97.5%")
        self.assertIn("deepseek", toks)
        self.assertIn("cot", toks)
        self.assertIn("思维", toks)
        self.assertIn("维链", toks)

    def test_chunk_text_overlap(self):
        text = "A" * 300 + "\n\n" + "B" * 300
        chunks = chunk_text(text, chunk_size=350, overlap=50)
        self.assertGreaterEqual(len(chunks), 2)

    def test_hybrid_retrieval_and_crud(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eng = MiniRAGEngine(db_path=root / "idx.db", docs_dir=root / "docs")
            eng.index_document("sorting.md", "归并排序是稳定排序，时间复杂度 O(n log n)，空间复杂度 O(n)。")
            eng.index_document("rag.md", "RRF 倒数排名融合公式为 1 / (k + rank)，通常 k 取 60。")

            res1 = eng.retrieve("归并排序 空间复杂度", top_k=2)
            self.assertTrue(len(res1) >= 1)
            self.assertEqual(res1[0].source, "sorting.md")

            res2 = eng.retrieve("RRF 公式 k=60", top_k=2)
            self.assertEqual(res2[0].source, "rag.md")
            self.assertGreater(res2[0].rrf_score, 0)

            self.assertTrue(eng.delete_document("sorting.md"))
            docs = eng.list_documents()
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["source"], "rag.md")


if __name__ == "__main__":
    unittest.main()
