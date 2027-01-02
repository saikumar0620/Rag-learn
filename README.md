# RAG System (ChromaDB + Gemini + FastAPI + Streamlit)

End-to-end Retrieval-Augmented Generation (RAG) system matching the two-stage architecture:

1. **Indexing**: Upload `PDF`, `TXT`, `Markdown (.md)`, or `CSV` -> Document Loader -> Recursive Text Splitter -> Gemini Embeddings -> ChromaDB Vector Store.
2. **Retrieval & Generation**: User Query -> Gemini Query Embedding -> ChromaDB Similarity Search (Top-K) -> Gemini LLM -> Grounded Answer with source citations.

## Project Structure

- `rag/config.py` — Environment-based configuration
- `rag/loader.py` — PDF (PyMuPDF), TXT, MD, and CSV loaders
- `rag/chunker.py` — Recursive text splitter with configurable overlap
- `rag/embedder.py` — Batched Gemini embeddings client
- `rag/vectorstore.py` — Persistent ChromaDB wrapper
- `rag/pipeline.py` — End-to-end indexing and retrieval/generation orchestration
- `backend/main.py` — FastAPI REST API (`/health`, `/upload`, `/query`, `/documents`)
- `frontend/app.py` — Streamlit UI for uploading documents and chatting
- `tests/test_rag.py` — Unit and API tests

## Setup

1. Add your Gemini API key to `.env` (see `.env.example`):
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=...
   ```

2. Run the app (short commands via `Makefile`):
   - Streamlit only (standalone mode):
     ```bash
     make ui
     ```
   - Both FastAPI backend + Streamlit frontend in one terminal:
     ```bash
     make run
     ```
   - FastAPI backend only:
     ```bash
     make api
     ```
   - Run tests:
     ```bash
     make test
     ```
