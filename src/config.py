import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Anthropic
ANTHROPIC_API_KEY: str = os.environ["ANTHROPIC_API_KEY"]
LLM_MODEL: str = "claude-haiku-4-5-20251001"  # fast + cheap for portfolio use
MAX_TOKENS: int = 1024

# Embeddings  (local, free — no API key needed)
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"  # sentence-transformers

# ChromaDB
CHROMA_DIR: Path = Path("chroma_db")
COLLECTION_NAME: str = "documents"

# Chunking
CHUNK_SIZE: int = 800  # characters
CHUNK_OVERLAP: int = 80

# Retrieval
TOP_K: int = 8  # chunks returned per query

# Prompt
SYSTEM_PROMPT: str = """You are a helpful assistant that answers questions strictly based \
on the provided context excerpts. If the answer is not in the context, say so clearly \
rather than making something up. Always cite which source document your answer comes from."""
