# Chunks + embeds local files and upserts them into a local Chroma
# collection (data persists on disk under config.CHROMA_PATH).
#
# CLI usage:
#   python ingest.py --path ./data --index proprietary-data
#
# Also imported by app.py so the /ingest API endpoint can reuse the same
# load -> chunk -> embed -> upsert pipeline for a single uploaded file.
import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone

import posthog

# chromadb's bundled telemetry client calls posthog.capture() with an
# old-SDK positional signature; the installed posthog version's capture()
# no longer matches it, so it raises and gets logged as a noisy "failed to
# send telemetry" warning every startup. anonymized_telemetry=False (set
# below) doesn't stop the call attempt due to that version mismatch, so
# this hard no-ops it instead — belt-and-suspenders for "nothing leaves
# the machine," and it silences the warning regardless of library drift.
posthog.capture = lambda *args, **kwargs: None
posthog.disabled = True

import chromadb
from pypdf import PdfReader
from docx import Document

import config
from embeddings import embed_texts

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

# Tracks which files (by content hash) have already been embedded, so
# re-uploading the same file doesn't redo the (slow) embedding work. Lives
# under data/, which is volume-mounted, so it survives container rebuilds.
MANIFEST_PATH = "data/ingested_manifest.json"

_client = None


def get_chroma_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        os.makedirs(config.CHROMA_PATH, exist_ok=True)
        # anonymized_telemetry=False — this project's whole point is that no
        # data leaves the machine; that includes anonymous usage pings.
        _client = chromadb.PersistentClient(
            path=config.CHROMA_PATH,
            settings=chromadb.config.Settings(anonymized_telemetry=False),
        )
    return _client


def get_collection(index_name: str | None = None):
    """Return a ready-to-use Chroma collection, creating it first if needed."""
    index_name = index_name or config.INDEX_NAME
    client = get_chroma_client()
    return client.get_or_create_collection(name=index_name, metadata={"hnsw:space": "cosine"})


def _file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_manifest() -> dict:
    if not os.path.exists(MANIFEST_PATH):
        return {}
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_manifest(manifest: dict) -> None:
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def _vectors_still_present(collection, safe_source: str) -> bool:
    """Manifest says this file was ingested, but the collection may have
    been wiped (e.g. data/chroma deleted by hand). Confirm at least the
    first chunk is still there before trusting the manifest."""
    try:
        result = collection.get(ids=[f"{safe_source}::0"])
        return bool(result.get("ids"))
    except Exception:
        return False


def list_ingested(index_name: str | None = None) -> list[dict]:
    """Documents already embedded for this index, for display in the UI."""
    index_name = index_name or config.INDEX_NAME
    entries = _load_manifest().get(index_name, {})
    return sorted(
        (
            {"filename": info["filename"], "chunks": info["chunks"], "ingested_at": info["ingested_at"]}
            for info in entries.values()
        ),
        key=lambda e: e["ingested_at"],
        reverse=True,
    )


def delete_document(filename: str, index_name: str | None = None) -> bool:
    """Remove a document's vectors (if any) and its manifest entry. Returns
    True if anything was found and removed."""
    index_name = index_name or config.INDEX_NAME
    manifest = _load_manifest()
    index_entries = manifest.get(index_name, {})

    matching_hashes = [h for h, info in index_entries.items() if info["filename"] == filename]
    if not matching_hashes:
        return False

    collection = get_collection(index_name)
    collection.delete(where={"source": filename})

    for h in matching_hashes:
        del index_entries[h]
    _save_manifest(manifest)

    print(f"[ingest] Deleted {filename} ({len(matching_hashes)} manifest entr{'y' if len(matching_hashes) == 1 else 'ies'})")
    return True


def load_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()

    if ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    if ext == ".pdf":
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if ext == ".docx":
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)

    raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Simple character-based chunker with overlap. Splits on whitespace
    boundaries where possible to avoid cutting words in half."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return [c for c in chunks if c]


def ingest_file(
    path: str,
    index_name: str | None = None,
    source_name: str | None = None,
    force: bool = False,
) -> dict:
    """Load, chunk, embed, and upsert a single file. Returns
    {"chunks": int, "skipped": bool}.

    source_name overrides the filename recorded in metadata — used by the
    /ingest API endpoint, which saves uploads under a temp path first.
    Skips re-embedding if this exact file content was already ingested for
    this index, unless force=True."""
    index_name = index_name or config.INDEX_NAME
    source = source_name or os.path.basename(path)
    safe_source = re.sub(r"[^a-zA-Z0-9_.-]", "_", source)
    file_hash = _file_hash(path)

    manifest = _load_manifest()
    index_entries = manifest.setdefault(index_name, {})
    cached = index_entries.get(file_hash)

    if cached and not force:
        collection = get_collection(index_name)
        if _vectors_still_present(collection, re.sub(r"[^a-zA-Z0-9_.-]", "_", cached["filename"])):
            print(
                f"[ingest] Skipping {source} — already ingested as "
                f"'{cached['filename']}' ({cached['chunks']} chunks)"
            )
            return {"chunks": cached["chunks"], "skipped": True}
        print(f"[ingest] Manifest says {source} was ingested, but vectors are gone — re-ingesting")

    text = load_file(path)
    chunks = chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if not chunks:
        print(f"[ingest] Skipping {path} — no extractable text")
        return {"chunks": 0, "skipped": False}

    vectors = embed_texts(chunks)

    expected_dim = config.get_embed_dimension()
    if expected_dim and len(vectors[0]) != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: got {len(vectors[0])}, expected "
            f"{expected_dim} for model '{config.OLLAMA_EMBED_MODEL}'."
        )

    ids = [f"{safe_source}::{i}" for i in range(len(chunks))]
    metadatas = [{"source": source, "chunk_id": i} for i in range(len(chunks))]

    collection = get_collection(index_name)
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        end = i + batch_size
        collection.upsert(
            ids=ids[i:end],
            embeddings=vectors[i:end],
            documents=chunks[i:end],
            metadatas=metadatas[i:end],
        )

    index_entries[file_hash] = {
        "filename": source,
        "chunks": len(ids),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_manifest(manifest)

    print(f"[ingest] Upserted {len(ids)} chunks from {source}")
    return {"chunks": len(ids), "skipped": False}


def _iter_files(path: str):
    if os.path.isfile(path):
        yield path
        return
    for root, _dirs, files in os.walk(path):
        for name in files:
            if os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS:
                yield os.path.join(root, name)


def main():
    parser = argparse.ArgumentParser(description="Ingest local files into the local Chroma collection")
    parser.add_argument("--path", required=True, help="File or directory to ingest")
    parser.add_argument("--index", default=config.INDEX_NAME, help="Chroma collection name")
    parser.add_argument(
        "--force", action="store_true", help="Re-embed even if already ingested"
    )
    args = parser.parse_args()

    total_files = 0
    total_chunks = 0
    skipped_files = 0
    for file_path in _iter_files(args.path):
        result = ingest_file(file_path, args.index, force=args.force)
        total_chunks += result["chunks"]
        skipped_files += int(result["skipped"])
        total_files += 1

    print(
        f"[ingest] Done — {total_files} file(s), {total_chunks} chunk(s) total "
        f"({skipped_files} file(s) skipped, already ingested)"
    )


if __name__ == "__main__":
    main()
