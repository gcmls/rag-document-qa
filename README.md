# RAG Document Q&A

Ask natural language questions about your own PDF and text documents. Answers are grounded strictly in your uploaded content — no hallucination, with cited sources.

Built as a portfolio project demonstrating end-to-end RAG engineering: document ingestion, vector storage, semantic retrieval, and LLM-powered generation.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple)
![Anthropic](https://img.shields.io/badge/LLM-Claude_Haiku-orange)

---

## Architecture

```
Documents (PDF / TXT)
        │
        ▼
   [ Chunker ]  ──── splits text into overlapping 800-char chunks
        │
        ▼
   [ Embedder ]  ─── sentence-transformers/all-MiniLM-L6-v2 (local, free)
        │
        ▼
   [ ChromaDB ]  ─── persistent vector store on disk
        │
        │  ◄── User query (embedded with same model)
        ▼
   [ Retriever ]  ── cosine similarity search → top-8 chunks
        │
        ▼
   [ Claude API ]  ─ haiku-3.5, grounded prompt with cited sources
        │
        ▼
   [ Streamlit UI ]  answer + source citations
```

## Stack

| Component | Tool | Reason |
|-----------|------|--------|
| LLM | Claude Haiku (Anthropic) | Fast, cheap, high quality |
| Embeddings | all-MiniLM-L6-v2 | Local, free, strong performance |
| Vector store | ChromaDB | Simple setup, persistent, no cloud needed |
| UI | Streamlit | Fast to demo, clean for interviews |
| Packaging | Docker | Reproducible, production-credible |

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/guilherme-simoes/rag-document-qa.git
cd rag-document-qa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and add your Anthropic API key
# Get one at: https://console.anthropic.com
```

### 3. Ingest your documents

```bash
# Ingest an entire folder
python ingest.py docs/

# Or ingest a single file
python ingest.py path/to/report.pdf
```

### 4. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) and start asking questions.

---

## Docker

```bash
docker build -t rag-qa .
docker run -p 8501:8501 \
  -e ANTHROPIC_API_KEY=your-key \
  -v $(pwd)/chroma_db:/app/chroma_db \
  rag-qa
```

---

## Project structure

```
rag-document-qa/
├── src/
│   ├── config.py        # all settings (model, chunk size, top-k, etc.)
│   ├── ingestion.py     # load → chunk → embed → store
│   ├── retriever.py     # query embedding + vector search
│   └── chain.py         # prompt building + Claude API call
├── app.py               # Streamlit UI
├── ingest.py            # CLI: python ingest.py docs/
├── requirements.txt
├── Dockerfile
└── .env.example
```

## Configuration

All tunable settings are in `src/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `LLM_MODEL` | `claude-haiku-4-5-20251001` | Claude model to use |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `CHUNK_SIZE` | 800 | Characters per chunk |
| `CHUNK_OVERLAP` | 80 | Overlap between consecutive chunks |
| `TOP_K` | 8 | Number of chunks retrieved per query |

---

## Design decisions

**Why local embeddings?** Using `sentence-transformers` locally means zero embedding API cost, no latency overhead, and no data leaving your machine during ingestion. The `all-MiniLM-L6-v2` model is compact (80MB) and strong for semantic similarity tasks.

**Why ChromaDB?** For a portfolio project it gives a persistent, queryable vector store with zero infrastructure. In production this would swap to Pinecone or pgvector depending on scale requirements.

**Why Claude Haiku?** Fastest and cheapest Claude model — for Q&A over short retrieved chunks it's indistinguishable from larger models, and API costs stay negligible during development.

**Idempotent ingestion:** Re-running `ingest.py` on the same files is safe — chunks are upserted by a deterministic ID (`md5(filename)_chunkindex`), so no duplicates accumulate.

---

## Author

Guilherme Simões · [LinkedIn](https://linkedin.com/in/guicmls) · [guicmls@gmail.com](mailto:guicmls@gmail.com)
