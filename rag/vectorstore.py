from __future__ import annotations

from dataclasses import dataclass
import uuid
import chromadb

from rag.chunker import TextChunk
from rag.config import settings


@dataclass
class SearchMatch:
    """A retrieved chunk from the vector database."""

    text: str
    metadata: dict[str, str | int]
    distance: float


class ChromaVectorStore:
    """Persistent ChromaDB vector store for document chunks."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.collection_name = collection_name or settings.chroma_collection_name
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        doc_id: str | None = None,
    ) -> str:
        """Store text chunks and their embeddings in ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            raise ValueError("Cannot add empty chunk list")

        assigned_doc_id = doc_id or str(uuid.uuid4())
        self.collection.add(
            ids=[f"{assigned_doc_id}_{idx}" for idx in range(len(chunks))],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[{**chunk.metadata, "doc_id": assigned_doc_id} for chunk in chunks],
        )
        return assigned_doc_id

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchMatch]:
        """Return top-k most similar chunks for the given query embedding."""
        count = self.collection.count()
        if count == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        return [
            SearchMatch(text=text, metadata=meta or {}, distance=float(dist))
            for text, meta, dist in zip(docs, metas, dists)
        ]

    def list_documents(self) -> list[dict[str, str | int]]:
        """Summarize indexed documents by source filename and chunk count."""
        metadatas = self.collection.get(include=["metadatas"]).get("metadatas") or []
        summary: dict[str, dict[str, str | int]] = {}
        for meta in metadatas:
            if not meta:
                continue
            source = str(meta.get("source", "unknown"))
            entry = summary.setdefault(
                source,
                {"source": source, "file_type": str(meta.get("file_type", "unknown")), "chunks": 0},
            )
            entry["chunks"] = int(entry["chunks"]) + 1
        return sorted(summary.values(), key=lambda item: str(item["source"]))

    def delete_document(self, source: str) -> int:
        """Delete all chunks belonging to a given source filename."""
        ids = self.collection.get(where={"source": source}, include=[]).get("ids") or []
        if not ids:
            return 0
        self.collection.delete(ids=ids)
        return len(ids)
