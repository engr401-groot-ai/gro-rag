#!/usr/bin/env python3
"""
Embed chunks with sentence-transformers and build a FAISS IndexFlatIP (cosine via unit-norm vectors).

Inputs :
  - data/index/chunks.jsonl
Outputs:
  - data/index/chunks.faiss  (FAISS index)
  - data/index/meta.jsonl    (metadata aligned to vectors order)
"""
from __future__ import annotations

import os
import faiss
import numpy as np
import orjson
from typing import List, Dict, Any

from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from rich.console import Console

console = Console()

CHUNKS_PATH = os.path.join("data", "index", "chunks.jsonl")
INDEX_PATH = os.path.join("data", "index", "chunks.faiss")
META_PATH = os.path.join("data", "index", "meta.jsonl")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 256


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                rows.append(orjson.loads(line))
    return rows


def write_meta(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "wb") as f:
        for r in rows:
            f.write(orjson.dumps(r))
            f.write(b"\n")


def main():
    if not os.path.exists(CHUNKS_PATH):
        console.print(f"[red]Missing {CHUNKS_PATH}. Run src/ingest.py first.[/red]")
        raise SystemExit(1)

    rows = read_jsonl(CHUNKS_PATH)
    texts = [r["text"] for r in rows]

    console.print(f"Loaded [bold]{len(texts)}[/bold] chunks.")
    console.print("Loading model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    embs = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding"):
        batch = texts[i : i + BATCH_SIZE]
        v = model.encode(batch, batch_size=64, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
        # Normalize defensively
        norms = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        v = (v / norms).astype("float32")
        embs.append(v)

    X = np.vstack(embs)
    d = X.shape[1]
    console.print(f"Vector matrix shape: {X.shape}")

    index = faiss.IndexFlatIP(d)  # cosine with unit vectors
    index.add(X)
    faiss.write_index(index, INDEX_PATH)
    write_meta(META_PATH, rows)

    console.print(f"[green]Saved index -> {INDEX_PATH} and meta -> {META_PATH}[/green]")


if __name__ == "__main__":
    main()
