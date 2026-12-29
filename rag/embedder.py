import requests
from rag import config

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiEmbedder:
    """Converts text chunks and user queries into vector embeddings using Google Gemini."""

    def __init__(self, api_key=None, model=None, batch_size=50):
        self.api_key = config.get_gemini_api_key(api_key)
        self.model = model or config.GEMINI_EMBEDDING_MODEL
        self.batch_size = batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings = []
        url = f"{GEMINI_API_BASE}/models/{self.model}:batchEmbedContents"

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            payload = {
                "requests": [
                    {
                        "model": f"models/{self.model}",
                        "content": {"parts": [{"text": text}]},
                    }
                    for text in batch
                ]
            }
            response = requests.post(
                url,
                params={"key": self.api_key},
                json=payload,
                timeout=60,
            )
            if not response.ok:
                raise RuntimeError(f"Gemini embedding error ({response.status_code}): {response.text}")

            data = response.json()
            for item in data.get("embeddings", []):
                all_embeddings.append(item["values"])

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]
