"""
ingestion.py
Load documents → chunk → embed → store in ChromaDB.
Supports PDF and plain text files.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_text(path: Path) -> str:
    """Extract raw text from a PDF or .txt file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".txt":
        return path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use .pdf or .txt")


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping character-level chunks."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def _doc_id(path: Path, chunk_index: int) -> str:
    """Stable, unique ID for a chunk (filename + chunk number)."""
    base = hashlib.md5(path.name.encode()).hexdigest()[:8]
    return f"{base}_{chunk_index}"


# ── public API ────────────────────────────────────────────────────────────────

def get_collection() -> chromadb.Collection:
    """Return (or create) the persistent ChromaDB collection."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(COLLECTION_NAME)


def ingest_documents(doc_paths: list[Path]) -> int:
    """
    Ingest a list of documents into ChromaDB.
    Returns the total number of chunks added.
    """
    model = SentenceTransformer(EMBEDDING_MODEL)
    collection = get_collection()

    total_chunks = 0
    for path in doc_paths:
        log.info("Ingesting %s …", path.name)
        text = _load_text(path)
        chunks = _chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        if not chunks:
            log.warning("No text extracted from %s — skipping", path.name)
            continue

        embeddings = model.encode(chunks, show_progress_bar=False).tolist()
        ids = [_doc_id(path, i) for i in range(len(chunks))]
        metadatas = [{"source": path.name, "chunk_index": i} for i in range(len(chunks))]

        # Upsert so re-running is idempotent
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        log.info("  → %d chunks stored", len(chunks))
        total_chunks += len(chunks)

    log.info("Done. Total chunks in store: %d", collection.count())
    return total_chunks
