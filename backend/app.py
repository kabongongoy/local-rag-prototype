# FastAPI app exposing /ingest, /query, and /health.
# Run directly with: uvicorn app:app --host 0.0.0.0 --port 8000
import os
import shutil
import tempfile

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

import config
import rag
from ingest import SUPPORTED_EXTENSIONS, delete_document, get_chroma_client, ingest_file, list_ingested

app = FastAPI(title="Local RAG Prototype")


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None


@app.post("/ingest")
def ingest_endpoint(file: UploadFile = File(...), force: bool = Form(False)):
    # Plain `def`, not `async def` — FastAPI then runs this in a worker
    # thread instead of the event loop. Large documents take minutes to
    # embed; without this, that blocks /health and /query for everyone.
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = ingest_file(tmp_path, source_name=file.filename, force=force)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        os.remove(tmp_path)

    return {
        "filename": file.filename,
        "chunks_ingested": result["chunks"],
        "skipped": result["skipped"],
    }


@app.get("/documents")
def documents_endpoint():
    return list_ingested()


@app.delete("/documents/{filename}")
def delete_document_endpoint(filename: str):
    if not delete_document(filename):
        raise HTTPException(status_code=404, detail=f"'{filename}' is not in the knowledge base")
    return {"filename": filename, "deleted": True}


@app.post("/query")
def query_endpoint(req: QueryRequest):
    # Same reasoning as /ingest — the Ollama chat call is a blocking
    # `requests` call and can take many seconds.
    try:
        return rag.query(req.question, req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/health")
async def health():
    status = {"ollama": "ok", "chroma": "ok"}

    try:
        resp = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
    except Exception as exc:
        status["ollama"] = f"error: {exc}"

    try:
        get_chroma_client().heartbeat()
    except Exception as exc:
        status["chroma"] = f"error: {exc}"

    return status
