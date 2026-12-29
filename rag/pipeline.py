from dataclasses import dataclass
import requests

from rag import config
from rag.chunker import chunk_documents
from rag.embedder import GeminiEmbedder
from rag.loader import load_document
from rag.vectorstore import ChromaVectorStore, SearchMatch

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiLLMClient:
    """Sends the user's question and retrieved chunks to Google Gemini to write an answer."""

    def __init__(self, api_key=None, model=None):
        self.api_key = config.get_gemini_api_key(api_key)
        self.model = model or config.GEMINI_CHAT_MODEL

    def generate_answer(self, question: str, matches: list[SearchMatch]) -> str:
        context_blocks = []
        for i, match in enumerate(matches, start=1):
            source = match.metadata.get("source", "unknown")
            page = match.metadata.get("page", "?")
            context_blocks.append(f"[{i}] (Source: {source}, Page: {page})\n{match.text}")

        context_text = "\n\n---\n\n".join(context_blocks)

        system_prompt = (
            "You are a helpful assistant answering questions strictly using the provided context. "
            "If the context does not contain enough information to answer, say so clearly. "
            "Cite source numbers like [1], [2] when referencing facts."
        )
        user_prompt = f"Context:\n{context_text}\n\nQuestion: {question}"

        url = f"{GEMINI_API_BASE}/models/{self.model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }

        response = requests.post(
            url,
            params={"key": self.api_key},
            json=payload,
            timeout=60,
        )
        if not response.ok:
            raise RuntimeError(f"Gemini generation error ({response.status_code}): {response.text}")

        data = response.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts)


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
    """Connects all steps of the RAG flow: Indexing and Retrieval + Generation."""

    def __init__(
        self,
        vector_store=None,
        embedder=None,
        llm_client=None,
        chunk_size=None,
        chunk_overlap=None,
    ):
        self.vector_store = vector_store or ChromaVectorStore()
        self.embedder = embedder
        self.llm_client = llm_client
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP

    def _get_embedder(self):
        if self.embedder is None:
            self.embedder = GeminiEmbedder()
        return self.embedder

    def _get_llm_client(self):
        if self.llm_client is None:
            self.llm_client = GeminiLLMClient()
        return self.llm_client

    def index_document(self, raw_bytes: bytes, filename: str) -> IndexResult:
        # Step 1: Load text from the uploaded file
        loaded_docs = load_document(raw_bytes, filename)
        if not loaded_docs:
            raise ValueError(f"No readable text found in '{filename}'.")

        # Step 2: Split the text into smaller overlapping chunks
        chunks = chunk_documents(
            loaded_docs,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"No text chunks were created from '{filename}'.")

        # Step 3: Turn each chunk into an embedding vector
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = self._get_embedder().embed_texts(chunk_texts)

        # Step 4: Save chunks and embeddings into ChromaDB
        doc_id = self.vector_store.add_chunks(chunks, embeddings)
        return IndexResult(doc_id=doc_id, filename=filename, chunks_indexed=len(chunks))

    def query(self, question: str, top_k=None) -> QueryResult:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        # Step 1: Embed the user's question
        query_embedding = self._get_embedder().embed_query(cleaned_question)

        # Step 2: Find the top-k most similar chunks in ChromaDB
        k = top_k or config.TOP_K
        matches = self.vector_store.similarity_search(query_embedding, top_k=k)
        if not matches:
            return QueryResult(
                answer="No documents are indexed yet. Please upload a document first.",
                matches=[],
            )

        # Step 3: Ask the LLM to answer using those retrieved chunks
        answer = self._get_llm_client().generate_answer(cleaned_question, matches)
        return QueryResult(answer=answer, matches=matches)
