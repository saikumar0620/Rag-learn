from __future__ import annotations

from rag.config import create_openai_client, settings


class OpenAIEmbedder:
    """Wrapper around OpenAI embeddings API with batching support."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.client = create_openai_client(api_key)
        self.model = model or settings.openai_embedding_model
        self.batch_size = batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of strings."""
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            embeddings.extend(item.embedding for item in response.data)
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a single search query."""
        return self.embed_texts([query])[0]
