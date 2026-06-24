# CLAUDE.md — Local RAG Prototype (Ollama + Pinecone + LLM)

## Project goal

Build a **local, self-contained RAG (Retrieval-Augmented Generation) prototype** that an AI engineer can run on their own machine and demo to business stakeholders. The demo's purpose is to show how a company's **proprietary data** can be embedded, stored in a vector database, and queried through a locally-running LLM — with **no data leaving the machine**.

When complete, a non-technical user should be able to:
1. Drag/drop or upload a document through a web front end.
2. Have it automatically chunked, embedded, and stored in a vector DB.
3. Ask natural-language questions and get answers grounded in those documents (with source citations).

## Role & expectations for Claude

You are acting as a senior AI/ML engineer pairing with me. When working in this repo:
- Prefer **simple, runnable, well-commented code** over cleverness — this is a prototype meant to be read and explained to a business audience.
- Everything must run **locally** via Docker Compose. No cloud APIs, no external keys required.
- Default to the stack defined below unless I explicitly ask to change it.
- Whenever you scaffold something, also tell me the exact command(s) to run it.
- Call out any assumptions and anything that would NOT be production-ready.

## Tech stack (use these unless told otherwise)

| Layer | Choice | Notes |
|---|---|---|
| LLM inference | **Ollama** | I already have models pulled locally (e.g. `llama3`, `mistral`). Reuse the existing Ollama install/models. |
| Embeddings | **Ollama embedding model** (`nomic-embed-text`) | Keeps everything local. Fall back to `sentence-transformers/all-MiniLM-L6-v2` only if I ask. |
| Vector store | **Pinecone Local** (the official `pinecone-local` Docker image) | Runs as a container; no Pinecone cloud account needed. |
| Orchestration | **Docker Compose** | One `docker-compose.yml` wires together Ollama, Pinecone Local, the API, and the front end. |
| Backend / RAG logic | **Python (FastAPI)** | Exposes `/ingest` and `/query` endpoints. |
| Front end | **Streamlit** (default) or a small React page if I ask | Upload a doc + chat-style query box. |
| Embedding/ingestion scripts | **Python** | Standalone CLI scripts AND importable functions used by the API. |

> Important Ollama detail: when the API/scripts run **inside Docker** and need to reach Ollama running on the **host machine**, use `http://host.docker.internal:11434` (Mac/Windows) or the host gateway IP on Linux. Make this configurable via an env var `OLLAMA_BASE_URL`.

## Target repository layout

```
rag-prototype/
├── docker-compose.yml
├── .env.example
├── README.md
├── ollama/
│   └── README.md            # how to confirm models are pulled (`ollama list`)
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── config.py            # reads env vars (OLLAMA_BASE_URL, PINECONE_HOST, model names, etc.)
│   ├── embeddings.py        # functions to embed text via Ollama
│   ├── ingest.py            # CLI: chunk + embed local files -> Pinecone
│   ├── rag.py               # retrieve from Pinecone + build prompt + call Ollama
│   └── app.py               # FastAPI: /ingest and /query endpoints
├── frontend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── streamlit_app.py     # upload docs + query UI
└── data/                    # sample/proprietary documents (gitignored)
```

## Required deliverables (build these)

### 1. `docker-compose.yml`
Defines services:
- `pinecone` — `ghcr.io/pinecone-io/pinecone-local:latest`, exposed on a fixed port (e.g. `5080`), with `PORT` and index settings configured.
- `backend` — built from `backend/Dockerfile`, depends on `pinecone`, env wired for `OLLAMA_BASE_URL` and `PINECONE_HOST`.
- `frontend` — Streamlit app talking to the backend.
- Ollama runs on the **host** (not containerized by default, since models are already pulled there). Document the `host.docker.internal` wiring. Optionally provide a commented-out `ollama` service block for users who'd rather containerize it.

### 2. `backend/embeddings.py`
- Function `embed_texts(texts: list[str]) -> list[list[float]]` calling the Ollama embeddings endpoint (`/api/embeddings`) with `nomic-embed-text`.
- Handle batching and basic retries.

### 3. `backend/ingest.py` (Python script to embed local data into Pinecone)
- CLI usage: `python ingest.py --path ./data --index proprietary-data`
- Loads files (`.txt`, `.md`, `.pdf`, `.docx`), chunks them (configurable size/overlap), embeds each chunk, and upserts into the Pinecone Local index with metadata (`source`, `chunk_id`, `text`).
- Creates the index if it doesn't exist (correct dimension for the chosen embedding model — `nomic-embed-text` = 768).

### 4. `backend/rag.py`
- `query(question: str, top_k: int) -> {answer, sources}`: embed the question, query Pinecone for top-k chunks, build a grounded prompt, call the chat LLM via Ollama (`/api/chat`), return the answer plus the source chunks used.

### 5. `backend/app.py` (FastAPI)
- `POST /ingest` — accepts an uploaded file, runs the ingest pipeline.
- `POST /query` — accepts `{question, top_k}`, returns `{answer, sources}`.
- `GET /health` — checks Ollama + Pinecone connectivity.

### 6. `frontend/streamlit_app.py`
- Sidebar: upload a document → calls `/ingest`, shows progress/confirmation.
- Main panel: text box for a question → calls `/query` → displays the answer and the cited source chunks.

### 7. `.env.example` and `README.md`
- `.env.example` with: `OLLAMA_BASE_URL`, `OLLAMA_CHAT_MODEL`, `OLLAMA_EMBED_MODEL`, `PINECONE_HOST`, `PINECONE_API_KEY` (pinecone-local accepts a dummy key), `INDEX_NAME`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`.
- `README.md` with the full run order (below).

## Run order (the "happy path" to document and verify)

```bash
# 0. Confirm Ollama models exist on the host
ollama list          # expect your chat model + nomic-embed-text
ollama pull nomic-embed-text   # if the embed model is missing

# 1. Configure
cp .env.example .env  # edit if needed

# 2. Start the stack
docker compose up --build

# 3. (Optional) bulk-ingest sample data from CLI
docker compose exec backend python ingest.py --path ./data --index proprietary-data

# 4. Open the front end
#    Streamlit at http://localhost:8501
#    Upload a doc, then ask a question.
```

## Conventions & guardrails

- **Local-only / privacy:** never introduce a hosted API or telemetry. This is the core selling point for the business demo — proprietary data stays on the machine.
- **Config via env vars**, never hardcode hosts, ports, or model names.
- Keep embedding **dimension** consistent between `ingest.py` and the index creation; if I switch embedding models, update the dimension everywhere and warn me.
- Add concise docstrings and a short comment block at the top of each script explaining what it does and how to run it — these files double as demo talking points.
- When something fails, prefer clear error messages that name the likely cause (e.g. "Can't reach Ollama at $OLLAMA_BASE_URL — is `ollama serve` running on the host?").

## Open questions for me (ask before assuming)

- Which exact Ollama **chat model** should be the default? (e.g. `llama3`, `mistral`)
- **Streamlit** front end (fast) or a **React** page (more polished for the business demo)?
- Do you want Ollama **containerized** in compose, or kept on the host (default)?
