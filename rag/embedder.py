import time
import requests
from rag import config

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiEmbedder:
    """Converts text chunks and user queries into vector embeddings using Google Gemini."""

    def __init__(self, api_key=None, model=None, batch_size=10, max_retries=8):
        self.api_key = config.get_gemini_api_key(api_key)
        self.model = model or config.GEMINI_EMBEDDING_MODEL
        self.batch_size = batch_size
        self.max_retries = max_retries

    def _get_retry_delay(self, response, attempt: int) -> float:
        # Check if Gemini told us how many seconds to wait (e.g. "retryDelay": "5s")
        delay_seconds = 10.0
        try:
            for detail in response.json().get("error", {}).get("details", []):
                delay = detail.get("retryDelay", "")
                if isinstance(delay, str) and delay.endswith("s"):
                    delay_seconds = float(delay[:-1]) + 2.0
                    break
        except Exception:
            pass

        # If a short retry wasn't enough, wait a full 62s for the 1-minute quota window to reset
        if attempt >= 1:
            return max(delay_seconds, 62.0)
        return max(delay_seconds, 10.0)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings = []
        url = f"{GEMINI_API_BASE}/models/{self.model}:batchEmbedContents"

        for i in range(0, len(texts), self.batch_size):
            if i > 0:
                # Pace requests slightly to avoid bursting the 30k tokens/min Free Tier limit
                time.sleep(1.5)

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

            for attempt in range(self.max_retries + 1):
                response = requests.post(
                    url,
                    params={"key": self.api_key},
                    json=payload,
                    timeout=60,
                )
                if response.status_code == 429 and attempt < self.max_retries:
                    wait_seconds = self._get_retry_delay(response, attempt)
                    time.sleep(wait_seconds)
                    continue
                if not response.ok:
                    raise RuntimeError(
                        f"Gemini embedding error ({response.status_code}): {response.text}"
                    )

                data = response.json()
                for item in data.get("embeddings", []):
                    all_embeddings.append(item["values"])
                break

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]
