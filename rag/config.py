from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    chroma_persist_dir: str = os.getenv(
        "CHROMA_PERSIST_DIR",
        str(Path(__file__).resolve().parent.parent / "chroma_db"),
    )
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    top_k: int = int(os.getenv("TOP_K", "5"))


settings = Settings()


def create_openai_client(api_key: str | None = None) -> OpenAI:
    """Return an authenticated OpenAI client or raise a clear configuration error."""
    key = api_key or settings.openai_api_key
    if not key:
        raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file or environment.")
    return OpenAI(api_key=key)
