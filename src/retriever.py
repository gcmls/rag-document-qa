"""
retriever.py
Embed a user query and return the top-k most relevant chunks from ChromaDB.
"""
from __future__ import annotations

from dataclasses import dataclass

from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL, TOP_K
from src.ingestion import get_collection


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    distance: float


def retrieve(query: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
    """
    Embed the query and return the top-k closest chunks.
    Raises RuntimeError if the vector store is empty.
    """
    collection = get_collection()
    if collection.count() == 0:
        raise RuntimeError(
            "Vector store is empty. Run `python ingest.py <docs_folder>` first."
        )

    model = SentenceTransformer(EMBEDDING_MODEL)
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[RetrievedChunk] = []
    for text, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(
            RetrievedChunk(
                text=text,
                source=meta["source"],
                chunk_index=meta["chunk_index"],
                distance=dist,
            )
        )
    return chunks
