#!/usr/bin/env python3
"""MiniRAG HTTP Server — Zero-dependency pure-Python local RAG studio."""

import argparse
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from rag_engine import MiniRAGEngine, generate_grounded_answer, load_deepseek_key

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
DB_PATH = ROOT / "data" / "rag_index.db"
STATIC_DIR = ROOT / "static"

engine = MiniRAGEngine(db_path=DB_PATH, docs_dir=DOCS_DIR)
API_KEY = load_deepseek_key(ROOT)


class MiniRAGHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: dict, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(body.decode("utf-8"))

    def log_message(self, format: str, *args) -> None:
        # Keep console output concise
        print(f"[MiniRAG] {self.address_string()} - {format % args}", flush=True)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/docs":
            docs = engine.list_documents()
            self._send_json({
                "documents": docs,
                "total_files": len(docs),
                "total_chunks": sum(d["chunks"] for d in docs),
                "llm_ready": bool(API_KEY),
            })
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            data = self._read_json()
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return

        if parsed.path == "/api/query":
            question = (data.get("question") or "").strip()
            top_k = max(1, min(10, int(data.get("top_k", 4))))
            if not question:
                self._send_json({"error": "Question is required"}, status=400)
                return
            retrieved = engine.retrieve(question, top_k=top_k)
            gen = generate_grounded_answer(question, retrieved, API_KEY)
            self._send_json({
                "question": question,
                "answer": gen["answer"],
                "latency_sec": gen["latency_sec"],
                "total_tokens": gen["total_tokens"],
                "model": gen["model"],
                "sources": [asdict(c) for c in retrieved],
            })
            return

        if parsed.path == "/api/upload":
            filename = (data.get("filename") or "").strip()
            content = (data.get("content") or "").strip()
            if not filename or not content:
                self._send_json({"error": "filename and content are required"}, status=400)
                return
            n_chunks = engine.index_document(filename, content)
            self._send_json({"ok": True, "filename": filename, "chunks": n_chunks})
            return

        if parsed.path == "/api/delete":
            filename = (data.get("filename") or "").strip()
            if not filename:
                self._send_json({"error": "filename is required"}, status=400)
                return
            deleted = engine.delete_document(filename)
            self._send_json({"ok": deleted, "filename": filename})
            return

        if parsed.path == "/api/rebuild":
            stats = engine.rebuild_index()
            self._send_json({"ok": True, **stats})
            return

        self._send_json({"error": "Not found"}, status=404)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MiniRAG local Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    stats = engine.rebuild_index()
    print(f"[MiniRAG] Indexed {stats['files']} files ({stats['chunks']} chunks) from {DOCS_DIR}", flush=True)
    print(f"[MiniRAG] LLM API Key detected: {'YES' if API_KEY else 'NO (retrieval-only mode)'}", flush=True)
    print(f"[MiniRAG] Server running at http://{args.host}:{args.port}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), MiniRAGHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[MiniRAG] Shutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
