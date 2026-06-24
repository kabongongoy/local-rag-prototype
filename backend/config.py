# Central place for env-var driven settings. Nothing here should be
# hardcoded elsewhere — import from this module instead.
import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:8b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# Chroma's embedded PersistentClient writes straight to this local folder —
# no separate database container or network hop. It's under data/, which is
# volume-mounted, so it survives container rebuilds/restarts.
CHROMA_PATH = os.getenv("CHROMA_PATH", "data/chroma")
INDEX_NAME = os.getenv("INDEX_NAME", "proprietary-data")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "4"))

# Informational only — Chroma infers dimension from the first embeddings
# added to a collection, so this isn't required for correctness. Used as a
# sanity check after embedding to catch a misconfigured model early.
EMBED_DIMENSIONS = {
    "nomic-embed-text": 768,
    "all-minilm": 384,
}


def get_embed_dimension() -> int:
    dim = EMBED_DIMENSIONS.get(OLLAMA_EMBED_MODEL)
    if dim is None:
        print(
            f"[config] WARNING: no known dimension for embedding model "
            f"'{OLLAMA_EMBED_MODEL}'. Add it to EMBED_DIMENSIONS in "
            f"backend/config.py to enable the sanity check."
        )
        return None
    return dim
