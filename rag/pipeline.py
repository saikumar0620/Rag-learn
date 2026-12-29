from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from rag.chunker import chunk_documents
from rag.config import create_openai_client, settings
from rag.embedder import OpenAIEmbedder
from rag.loader import load_document
from rag.vectorstore import ChromaVectorStore, SearchMatch


class EmbedderProtocol(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...


class LLMClientProtocol(Protocol):
    def generate_answer(self, question: str, matches: list[SearchMatch]) -> str: ...


class OpenAILLMClient:
    """Generates grounded answers using OpenAI chat completions."""

    SYSTEM_PROMPT = (
        "You are a helpful assistant answering questions strictly using the provided context. "
        "If the context does not contain enough information to answer, say so clearly. "
        "Cite source numbers like [1], [2] when referencing facts."
    )

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.client = create_openai_client(api_key)
        self.model = model or settings.openai_chat_model

    def generate_answer(self, question: str, matches: list[SearchMatch]) -> str:
        context_text = "\n\n---\n\n".join(
            f"[{idx}] (Source: {m.metadata.get('source', 'unknown')}, Page: {m.metadata.get('page', '?')})\n{m.text}"
            for idx, m in enumerate(matches, start=1)
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}"},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""


@dataclass
class IndexResult:
    doc_id: str
    filename: str
    chunks_indexed: int


@dataclass
class QueryResult:
    answer: str
    matches: list[SearchMatch]


class RAGPipeline:
    """End-to-end RAG pipeline: Indexing and Retrieval + Generation."""

    def __init__(
        self,
        vector_store: ChromaVectorStore | None = None,
        embedder: EmbedderProtocol | None = None,
        llm_client: LLMClientProtocol | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.vector_store = vector_store or ChromaVectorStore()
        self._embedder = embedder
        self._llm_client = llm_client
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    @property
    def embedder(self) -> EmbedderProtocol:
        if self._embedder is None:
            self._embedder = OpenAIEmbedder()
        return self._embedder

    @property
    def llm_client(self) -> LLMClientProtocol:
        if self._llm_client is None:
            self._llm_client = OpenAILLMClient()
        return self._llm_client

    def index_document(self, raw_bytes: bytes, filename: str) -> IndexResult:
        """Load, split, embed, and store a document in ChromaDB."""
        loaded_docs = load_document(raw_bytes, filename)
        if not loaded_docs:
            raise ValueError(f"No extractable text found in '{filename}'.")

        chunks = chunk_documents(
            loaded_docs,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"No text chunks generated from '{filename}'.")

        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        doc_id = self.vector_store.add_chunks(chunks, embeddings)
        return IndexResult(doc_id=doc_id, filename=filename, chunks_indexed=len(chunks))

    def query(self, question: str, top_k: int | None = None) -> QueryResult:
        """Embed query, retrieve top-k chunks, and generate an answer via LLM."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        query_embedding = self.embedder.embed_query(cleaned_question)
        matches = self.vector_store.similarity_search(query_embedding, top_k=top_k or settings.top_k)
        if not matches:
            return QueryResult(
                answer="No documents are indexed yet. Please upload a document first.",
                matches=[],
            )

        answer = self.llm_client.generate_answer(cleaned_question, matches)
        return QueryResult(answer=answer, matches=matches)
