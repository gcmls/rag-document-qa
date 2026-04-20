"""
chain.py
Build a RAG prompt from retrieved chunks and call the Claude API.
Returns the answer text plus the source documents cited.
"""
from __future__ import annotations

from dataclasses import dataclass

import anthropic

from src.config import ANTHROPIC_API_KEY, LLM_MODEL, MAX_TOKENS, SYSTEM_PROMPT
from src.retriever import RetrievedChunk, retrieve


@dataclass
class RAGResponse:
    answer: str
    sources: list[str]          # unique source filenames
    chunks_used: int


def _build_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[{i}] Source: {chunk.source}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)


def answer(query: str, top_k: int | None = None) -> RAGResponse:
    """
    Full RAG pipeline:
      1. Retrieve top-k chunks
      2. Build prompt
      3. Call Claude
      4. Return structured response
    """
    kwargs = {"top_k": top_k} if top_k is not None else {}
    chunks = retrieve(query, **kwargs)

    context = _build_context(chunks)
    user_message = (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer based only on the context above. "
        "Cite sources using their [number] tag."
    )

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    message = client.messages.create(
        model=LLM_MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    answer_text = message.content[0].text
    sources = list(dict.fromkeys(c.source for c in chunks))  # preserve order, dedupe

    return RAGResponse(
        answer=answer_text,
        sources=sources,
        chunks_used=len(chunks),
    )
