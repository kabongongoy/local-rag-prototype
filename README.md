# Local RAG Prototype

A self-contained Retrieval-Augmented Generation demo: upload a document,
it's chunked + embedded + stored in a local vector DB, then ask questions
and get answers grounded in that document — with citations, and **no data
leaving the machine**.

Stack: **Ollama** (chat + embeddings) running on the host, **Chroma**
(vector DB, embedded in the backend process — no separate container),
**FastAPI** backend, **Streamlit** front end. Defaults: chat model
`llama3.1:8b`, embed model `nomic-embed-text`.

## Run order

```bash
# 0. Confirm Ollama models exist on the host
ollama list
ollama pull llama3.1:8b        # if missing
ollama pull nomic-embed-text   # if missing — required for embeddings

# 1. Configure
cp .env.example .env   # edit if you want different models/ports

# 2. Start the stack
docker compose up --build
#    backend  -> http://localhost:8000 (docs at /docs)
#    frontend -> http://localhost:8501

# 3. (Optional) bulk-ingest sample data from the CLI instead of the UI
docker compose exec backend python ingest.py --path ./data --index proprietary-data

# 4. Open http://localhost:8501, upload a doc (or skip if you used step 3),
#    then ask a question.
```

Or use `./start.sh`, which does step 2 and waits for the backend to report
healthy.

`GET http://localhost:8000/health` checks Ollama + Chroma connectivity if
something seems broken.

## Managing documents

The sidebar lists every document already embedded — they're all searched
automatically on every question, no need to "select" one. Re-uploading a
file you've already ingested is skipped by default (instant, no
re-embedding) by comparing a content hash against `data/ingested_manifest.json`.
Check "Re-embed even if already ingested" in the sidebar (or pass `--force`
to `ingest.py`) to force a re-run, e.g. after changing `CHUNK_SIZE`.

Click the 🗑 next to a document in the sidebar to remove it — this deletes
its vectors from Chroma and its manifest entry. Same thing via the API:
`DELETE /documents/{filename}`.

## API summary

| Endpoint | Purpose |
|---|---|
| `POST /ingest` (multipart `file`, optional `force`) | Chunk, embed, and store one file |
| `GET /documents` | List embedded documents (filename, chunk count, timestamp) |
| `DELETE /documents/{filename}` | Remove a document's vectors + manifest entry |
| `POST /query` (`{question, top_k}`) | Retrieve + answer, grounded with citations |
| `GET /health` | Ollama + Chroma connectivity check |

Interactive API docs (Swagger UI) are at `http://localhost:8000/docs`.

## Assumptions

- Ollama runs on the **host**, not in a container (toggle via the commented
  `ollama` service in `docker-compose.yml` if you'd rather containerize it).
- Chunking is a simple character-based splitter with overlap (no
  semantic/sentence-aware splitting).
- Ollama's `/api/embeddings` can emit a bare `int` for a round-valued
  embedding component (e.g. `0` instead of `0.0`) — `embeddings.py` casts
  every component to `float` to avoid downstream type errors.
- **Migrated from Pinecone Local to Chroma (2026-06-24).** Pinecone Local
  turned out to store its entire index in memory with zero disk
  persistence (confirmed empirically — a plain `docker restart` wiped
  13,000+ already-ingested vectors). Chroma's embedded `PersistentClient`
  writes straight to `data/chroma` on disk, so the index now actually
  survives container restarts/rebuilds. The `ingested_manifest.json`
  self-heal check (re-embeds automatically if vectors are missing) is kept
  as a safety net regardless.

## Not production-ready

- No auth on the API or front end — anyone who can reach port 8000/8501
  can ingest or query.
- Chroma here runs as a single embedded process inside the backend
  container — fine for one user/demo, but it doesn't support multiple
  backend replicas talking to the same data the way a real client-server
  vector DB would.
- No streaming responses, rate limiting, or concurrent-ingestion locking.
- Minimal error handling — a malformed PDF/DOCX will raise rather than
  degrade gracefully.
- Single-tenant, single-collection — no per-user namespaces or access control.
