from __future__ import annotations

import tempfile
import unittest
import pymupdf
from fastapi.testclient import TestClient

from backend import main as backend_main
from rag.chunker import chunk_documents
from rag.loader import UnsupportedFileTypeError, load_document
from rag.pipeline import RAGPipeline
from rag.vectorstore import ChromaVectorStore, SearchMatch


class FakeEmbedder:
    """Deterministic local embedder for testing without calling OpenAI."""

    def _vectorize(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            float(lowered.count("python") + lowered.count("fastapi")),
            float(lowered.count("chroma") + lowered.count("vector")),
            float(lowered.count("pdf") + lowered.count("csv")),
            1.0,
        ]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vectorize(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vectorize(query)


class FakeLLMClient:
    """Deterministic LLM stub that echoes retrieved context."""

    def generate_answer(self, question: str, matches: list[SearchMatch]) -> str:
        sources = ", ".join(str(m.metadata.get("source")) for m in matches)
        return f"Answer for '{question}' using [{sources}]: {matches[0].text[:80]}"


class TestRAGPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = ChromaVectorStore(
            persist_dir=self.temp_dir.name,
            collection_name="test_collection",
        )
        self.pipeline = RAGPipeline(
            vector_store=self.store,
            embedder=FakeEmbedder(),
            llm_client=FakeLLMClient(),
            chunk_size=120,
            chunk_overlap=20,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_pdf_bytes(self, text: str) -> bytes:
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), text)
        pdf_bytes = doc.tobytes()
        doc.close()
        return pdf_bytes

    def test_loaders_pdf_txt_md_csv_and_unsupported(self) -> None:
        pdf_bytes = self._make_pdf_bytes("Chroma vector database stores PDF embeddings.")
        pdf_docs = load_document(pdf_bytes, "sample.pdf")
        self.assertEqual(len(pdf_docs), 1)
        self.assertIn("Chroma", pdf_docs[0].text)

        md_docs = load_document(b"# Heading\nFastAPI and Python guide.", "guide.md")
        self.assertEqual(md_docs[0].metadata["file_type"], "md")

        csv_docs = load_document(b"name,role\nAlice,Engineer\nBob,Designer", "team.csv")
        self.assertIn("Row 1: name: Alice | role: Engineer", csv_docs[0].text)

        with self.assertRaises(UnsupportedFileTypeError):
            load_document(b"binary", "archive.zip")

    def test_chunking_preserves_metadata_and_bounds(self) -> None:
        long_text = " ".join(["FastAPI"] * 60)
        docs = load_document(long_text.encode("utf-8"), "long.txt")
        chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=20)
        self.assertGreater(len(chunks), 1)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.metadata["source"], "long.txt")
            self.assertEqual(chunk.metadata["chunk_index"], idx)

    def test_end_to_end_index_query_list_delete(self) -> None:
        pdf_bytes = self._make_pdf_bytes("Chroma is a vector database for RAG embeddings.")
        idx_res = self.pipeline.index_document(pdf_bytes, "chroma.pdf")
        self.assertEqual(idx_res.chunks_indexed, 1)

        txt_bytes = b"Python and FastAPI power the backend web API."
        self.pipeline.index_document(txt_bytes, "api.txt")

        docs = self.store.list_documents()
        self.assertEqual(len(docs), 2)

        q_res = self.pipeline.query("What is Chroma vector database?", top_k=2)
        self.assertEqual(len(q_res.matches), 2)
        self.assertEqual(q_res.matches[0].metadata["source"], "chroma.pdf")
        self.assertIn("Answer for", q_res.answer)

        deleted = self.store.delete_document("chroma.pdf")
        self.assertEqual(deleted, 1)
        self.assertEqual(len(self.store.list_documents()), 1)

    def test_fastapi_endpoints(self) -> None:
        original_pipeline = backend_main.pipeline
        backend_main.pipeline = self.pipeline
        try:
            client = TestClient(backend_main.app)

            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json(), {"status": "ok"})

            upload = client.post(
                "/upload",
                files={"file": ("notes.md", b"# RAG\nChroma vector store with Python.", "text/markdown")},
            )
            self.assertEqual(upload.status_code, 200)
            self.assertEqual(upload.json()["filename"], "notes.md")

            bad_upload = client.post(
                "/upload",
                files={"file": ("bad.exe", b"123", "application/octet-stream")},
            )
            self.assertEqual(bad_upload.status_code, 400)

            query = client.post("/query", json={"question": "What is in notes?", "top_k": 3})
            self.assertEqual(query.status_code, 200)
            self.assertEqual(len(query.json()["matches"]), 1)

            listed = client.get("/documents")
            self.assertEqual(len(listed.json()["documents"]), 1)

            deleted = client.delete("/documents/notes.md")
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(deleted.json()["deleted_chunks"], 1)
        finally:
            backend_main.pipeline = original_pipeline


if __name__ == "__main__":
    unittest.main()
