# Embeds text via Ollama's /api/embeddings endpoint.
# Run directly for a smoke test: `python embeddings.py "hello world"`
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

import config

RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 1.5
MAX_WORKERS = 8


def _embed_one(text: str) -> list[float]:
    url = f"{config.OLLAMA_BASE_URL}/api/embeddings"
    payload = {"model": config.OLLAMA_EMBED_MODEL, "prompt": text}

    last_error = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            resp = requests.post(url, json=payload, timeout=60)
            resp.raise_for_status()
            # Ollama's JSON can serialize a component as a bare int (e.g. 0
            # instead of 0.0) when it happens to be a round number; vector
            # stores expect floats, so coerce every component explicitly.
            return [float(v) for v in resp.json()["embedding"]]
        except requests.RequestException as exc:
            last_error = exc
            if attempt < RETRY_ATTEMPTS:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)

    raise RuntimeError(
        f"Could not reach Ollama at {config.OLLAMA_BASE_URL} after "
        f"{RETRY_ATTEMPTS} attempts — is `ollama serve` running on the "
        f"host and is '{config.OLLAMA_EMBED_MODEL}' pulled? "
        f"(ollama pull {config.OLLAMA_EMBED_MODEL})"
    ) from last_error


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings. Ollama's /api/embeddings endpoint only
    accepts one prompt per call, so this fans out across a small thread
    pool — sequential calls made a 1200-page PDF (~3,300 chunks) take
    8+ minutes, past the UI's request timeout."""
    if not texts:
        return []
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(texts))) as pool:
        return list(pool.map(_embed_one, texts))


if __name__ == "__main__":
    sample = sys.argv[1] if len(sys.argv) > 1 else "hello world"
    vectors = embed_texts([sample])
    print(f"Embedded {len(sample)} chars -> vector of length {len(vectors[0])}")
