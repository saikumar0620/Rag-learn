from dataclasses import dataclass
import uuid
import chromadb

from rag import config
from rag.chunker import TextChunk


@dataclass
class SearchMatch:
    text: str
    metadata: dict
    distance: float


class ChromaVectorStore:
    """Stores document embeddings in a local ChromaDB database and searches them."""

    def __init__(self, persist_dir=None, collection_name=None):
        self.persist_dir = persist_dir or config.CHROMA_PERSIST_DIR
        self.collection_name = collection_name or config.CHROMA_COLLECTION_NAME

        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]], doc_id=None) -> str:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            raise ValueError("Cannot save an empty list of chunks")

        assigned_doc_id = doc_id or str(uuid.uuid4())
        ids = []
        texts = []
        metadatas = []

        for index, chunk in enumerate(chunks):
            ids.append(f"{assigned_doc_id}_{index}")
            texts.append(chunk.text)
            meta = dict(chunk.metadata)
            meta["doc_id"] = assigned_doc_id
            metadatas.append(meta)

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return assigned_doc_id

    def similarity_search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchMatch]:
        total_chunks = self.collection.count()
        if total_chunks == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_chunks),
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        matches = []
        for text, meta, dist in zip(docs, metas, dists):
            matches.append(
                SearchMatch(
                    text=text,
                    metadata=meta or {},
                    distance=float(dist),
                )
            )
        return matches

    def list_documents(self) -> list[dict]:
        data = self.collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []

        summary = {}
        for meta in metadatas:
            if not meta:
                continue
            source = str(meta.get("source", "unknown"))
            if source not in summary:
                summary[source] = {
                    "source": source,
                    "file_type": str(meta.get("file_type", "unknown")),
                    "chunks": 0,
                }
            summary[source]["chunks"] += 1

        return sorted(summary.values(), key=lambda item: item["source"])

    def delete_document(self, source: str) -> int:
        existing = self.collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self.collection.delete(ids=ids)
        return len(ids)
