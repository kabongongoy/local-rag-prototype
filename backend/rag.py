# Retrieves relevant chunks from Chroma and asks the Ollama chat model to
# answer the question grounded in that context.
import requests

import config
from embeddings import embed_texts
from ingest import get_collection

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions using ONLY the "
    "provided context. If the context does not contain the answer, say "
    "you don't know — do not make anything up. Cite sources by filename "
    "when relevant. Answer in well-explained prose paragraphs by default. "
    "Only use bullet points when the content is genuinely a list (e.g. "
    "steps, multiple distinct items) — do not default to bullets for "
    "explanations that read better as sentences."
)


def _build_prompt(question: str, matches: list[dict]) -> str:
    context_blocks = [f"[Source: {m['source']}]\n{m['text']}" for m in matches]
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no matching context found)"
    return f"Context:\n{context}\n\nQuestion: {question}"


def query(question: str, top_k: int | None = None) -> dict:
    top_k = top_k or config.TOP_K

    question_vector = embed_texts([question])[0]

    collection = get_collection()
    results = collection.query(query_embeddings=[question_vector], n_results=top_k)

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    matches = [
        {
            "source": meta["source"],
            "chunk_id": meta["chunk_id"],
            "text": doc,
            # Cosine distance -> similarity, so higher is still "more relevant".
            "score": 1 - dist,
        }
        for doc, meta, dist in zip(documents, metadatas, distances)
    ]

    prompt = _build_prompt(question, matches)

    resp = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/chat",
        json={
            "model": config.OLLAMA_CHAT_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        },
        timeout=120,
    )
    resp.raise_for_status()
    answer = resp.json()["message"]["content"]

    return {"answer": answer, "sources": matches}
