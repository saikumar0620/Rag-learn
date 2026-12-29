# RAG System (ChromaDB + OpenAI + FastAPI + Streamlit)

End-to-end Retrieval-Augmented Generation (RAG) system matching the two-stage architecture:

1. **Indexing**: Upload `PDF`, `TXT`, `Markdown (.md)`, or `CSV` -> Document Loader -> Recursive Text Splitter -> OpenAI Embeddings -> ChromaDB Vector Store.
2. **Retrieval & Generation**: User Query -> OpenAI Query Embedding -> ChromaDB Similarity Search (Top-K) -> OpenAI LLM -> Grounded Answer with source citations.

## Project Structure

- `rag/config.py` — Environment-based configuration
- `rag/loader.py` — PDF (PyMuPDF), TXT, MD, and CSV loaders
- `rag/chunker.py` — Recursive text splitter with configurable overlap
- `rag/embedder.py` — Batched OpenAI embeddings client
- `rag/vectorstore.py` — Persistent ChromaDB wrapper
- `rag/pipeline.py` — End-to-end indexing and retrieval/generation orchestration
- `backend/main.py` — FastAPI REST API (`/health`, `/upload`, `/query`, `/documents`)
- `frontend/app.py` — Streamlit UI for uploading documents and chatting
- `tests/test_rag.py` — Unit and API tests

## Setup

1. Add your OpenAI API key to `.env` (see `.env.example`):
   ```bash
   cp .env.example .env
   # Edit .env and set OPENAI_API_KEY=sk-...
   ```

2. Run the FastAPI backend:
   ```bash
   .venv/bin/uvicorn backend.main:app --reload --port 8000
   ```

3. In another terminal, run the Streamlit frontend:
   ```bash
   .venv/bin/streamlit run frontend/app.py
   ```
