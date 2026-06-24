#!/usr/bin/env bash
# Starts the local RAG prototype (backend w/ embedded Chroma + frontend).
# Ollama must already be running on the host with the required models
# pulled (see ollama/README.md) — this script does not manage Ollama.
set -e

cd "$(dirname "${BASH_SOURCE[0]}")"

if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "WARNING: Ollama doesn't seem to be reachable at http://localhost:11434"
    echo "Start it (or run 'ollama serve') before continuing, or the backend's"
    echo "/health check below will report ollama errors."
fi

docker compose up -d

echo "Waiting for backend to become healthy..."
for _ in $(seq 1 60); do
    if curl -sf http://localhost:8000/health >/dev/null 2>&1; then
        break
    fi
    sleep 2
done

echo
echo "Health check:"
curl -s http://localhost:8000/health
echo
echo
echo "Frontend -> http://localhost:8501"
echo "Backend  -> http://localhost:8000/docs"
echo
echo "Chroma persists to data/chroma, so previously ingested documents"
echo "should already be queryable — check GET /documents to confirm."
