"""
ingest.py  –  CLI entrypoint.
Usage:  python ingest.py docs/
        python ingest.py path/to/file.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

from src.ingestion import ingest_documents


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <folder_or_file> [...]")
        sys.exit(1)

    paths: list[Path] = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            paths.extend(f for f in p.rglob("*") if f.suffix.lower() in {".pdf", ".txt"})
        elif p.is_file():
            paths.append(p)
        else:
            print(f"Warning: {arg} not found — skipping")

    if not paths:
        print("No .pdf or .txt files found.")
        sys.exit(1)

    print(f"Found {len(paths)} file(s) to ingest.")
    ingest_documents(paths)


if __name__ == "__main__":
    main()
