#!/usr/bin/env python3
from __future__ import annotations
import os, re
from typing import List, Dict, Any
import faiss, numpy as np, orjson, typer
from rich.console import Console
from rich.table import Table
from sentence_transformers import SentenceTransformer

app = typer.Typer(add_completion=False)
console = Console()

INDEX_PATH = os.path.join("data","index","chunks.faiss")
META_PATH  = os.path.join("data","index","meta.jsonl")
LAST_QUERY_PATH = os.path.join("data","index","last_query.jsonl")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

alias_pattern = re.compile(
    r"(" + "|".join([
        r"\bUH\b",
        r"University of Hawai[ʻ']?i(?: at Mānoa| at Hilo)?",
        r"UH (?:System|Mānoa|Manoa|Hilo|West O[ʻ']?ahu)",
        r"UH West O[ʻ']?ahu",
        r"Board of Regents",
        r"(?:Hawai[ʻ']?i|Kapi[ʻ']?olani|Leeward|Honolulu|Windward|Kaua[ʻ']?i) Community College",
        r"Maui College",
        r"University of Hawaii(?: at Manoa| at Hilo)?",
    ]) + r")",
    flags=re.IGNORECASE,
)

kw_terms = [
    r"\bUH\b", r"University of Hawai[ʻ']?i", r"M[āa]noa", r"Hilo", r"West O[ʻ']?ahu",
    r"Board of Regents", r"community college", r"budget", r"appropriation",
    r"tuition", r"research funding",
]
kw_regex = re.compile("|".join(kw_terms), re.IGNORECASE)

def read_meta(path: str) -> List[Dict[str, Any]]:
    rows=[]
    with open(path,"rb") as f:
        for line in f:
            if line.strip(): rows.append(orjson.loads(line))
    return rows

def alias_prefilter(text: str) -> List[str]:
    matches = [m.group(0) for m in alias_pattern.finditer(text or "")]
    if matches and any("Board of Regents" in m for m in matches):
        if not re.search(r"\bUH\b|University of Hawai", text, re.IGNORECASE):
            matches = [m for m in matches if "Board of Regents" not in m]
    return matches

@app.command()
def main(
    query: str = typer.Option(..., "--query","-q"),
    k: int = typer.Option(10, "--k","-k"),
    candidates: int = typer.Option(200, "--candidates","-c", help="Number of FAISS candidates to re-rank"),
):
    if not (os.path.exists(INDEX_PATH) and os.path.exists(META_PATH)):
        console.print("[red]Missing index/meta. Run src/ingest.py then src/build_index.py[/red]")
        raise typer.Exit(code=1)

    console.print(f"Loading FAISS index: {INDEX_PATH}")
    index = faiss.read_index(INDEX_PATH)
    meta  = read_meta(META_PATH)
    model = SentenceTransformer(MODEL_NAME)

    q = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    n = min(max(k, 1)*0 + candidates, index.ntotal)  # fetch candidates (at least <= ntotal)
    D, I = index.search(q, int(n))

    cand=[]
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0 or idx >= len(meta): continue
        m   = meta[idx]
        txt = m.get("text","")
        aliases = alias_prefilter(txt)
        kw_hits = len(kw_regex.findall(txt))
        final   = float(score) + (0.20 if aliases else 0.0) + 0.03*min(kw_hits,10)
        cand.append({"final":final,"base":float(score),"idx":idx,"aliases":aliases,"kw":int(kw_hits)})

    cand.sort(key=lambda r: -r["final"])
    top = cand[:k]

    table = Table(title=f"Top {len(top)} results for: {query}")
    table.add_column("#", justify="right")
    table.add_column("Score", justify="right")  # base cosine score
    table.add_column("Hearing", overflow="fold")
    table.add_column("Start(s)", justify="right")
    table.add_column("End(s)", justify="right")
    table.add_column("Alias?", justify="center")
    table.add_column("Snippet", overflow="fold", max_width=80)

    os.makedirs(os.path.dirname(LAST_QUERY_PATH), exist_ok=True)
    with open(LAST_QUERY_PATH,"wb") as outf:
        for rank, r in enumerate(top, start=1):
            m   = meta[r["idx"]]
            txt = m.get("text","")
            snippet = (txt[:160]+"…") if len(txt)>160 else txt
            alias_hit = bool(r["aliases"])
            table.add_row(
                str(rank), f"{r['base']:.3f}",
                str(m.get("hearing_id","")),
                str(m.get("chunk_start_sec","")),
                str(m.get("chunk_end_sec","")),
                "✅" if alias_hit else "—",
                snippet,
            )
            row = {
                "query": query, "rank": rank,
                "score": r["base"], "rerank_final": r["final"],
                "hearing_id": m.get("hearing_id"),
                "chunk_start_sec": m.get("chunk_start_sec"),
                "chunk_end_sec": m.get("chunk_end_sec"),
                "snippet": snippet,
                "alias_matches": r["aliases"], "alias_hit": alias_hit,
                "kw_hits": r["kw"], "text_len": len(txt),
            }
            outf.write(orjson.dumps(row)); outf.write(b"\n")

    console.print(table)
    console.print(f"[green]Saved last results -> {LAST_QUERY_PATH}[/green]")

if __name__ == "__main__":
    app()
