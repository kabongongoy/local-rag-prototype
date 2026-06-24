# Ollama (host machine)

This prototype reuses your existing Ollama install on the **host** — it is
not containerized by default. Before starting the stack:

```bash
# Confirm Ollama is running and see what's already pulled
ollama list

# Pull the chat model used by default (see backend/config.py / .env)
ollama pull llama3.1:8b

# Pull the embedding model (required — used for chunk + query embeddings)
ollama pull nomic-embed-text
```

Make sure `ollama serve` is running (it normally runs automatically as a
background service after install). The backend reaches it via
`OLLAMA_BASE_URL`, which defaults to `http://host.docker.internal:11434` so
containers can reach the host.

If you'd rather run Ollama inside Docker, see the commented-out `ollama`
service block in `docker-compose.yml`.
