#!/usr/bin/env python3
"""
Build ~90s chunks (~20% overlap) from hearing transcript segments.

Accepts segment timing in either:
  - {"start_sec": int/float, "end_sec": int/float, "text": "..."}
  - {"start": float, "end": float, "text": "..."}

Input : data/transcripts/*.json
Output: data/index/chunks.jsonl
Record: {"hearing_id","chunk_start_sec","chunk_end_sec","text"}

Window: 90s, step: 72s (20% overlap). Include any segment overlapping the window.
"""
from __future__ import annotations

import glob
import os
from typing import List, Dict, Any

import orjson
from rich.console import Console
from rich.progress import track

console = Console()

WINDOW_SECS = 90
STEP_SECS = int(WINDOW_SECS * 0.8)  # 72


def seg_bounds(seg: Dict[str, Any]) -> tuple[int, int]:
    """Return integer second bounds for a segment regardless of schema."""
    s = seg.get("start_sec", seg.get("start", 0))
    e = seg.get("end_sec", seg.get("end", 0))
    try:
        s = int(round(float(s)))
        e = int(round(float(e)))
    except Exception:
        s, e = 0, 0
    return s, e


def load_transcript(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return orjson.loads(f.read())


def segments_to_chunks(hearing_id: str, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not segments:
        return []

    # Normalize segments -> ints, and keep only those with text
    norm: List[Dict[str, Any]] = []
    for seg in segments:
        s0, s1 = seg_bounds(seg)
        txt = (seg.get("text") or "").strip()
        if txt and s1 > s0:
            norm.append({"start_sec": s0, "end_sec": s1, "text": txt})

    if not norm:
        return []

    norm.sort(key=lambda s: (s["start_sec"], s["end_sec"]))
    duration = int(norm[-1]["end_sec"])

    chunks: List[Dict[str, Any]] = []
    start = 0
    while start <= duration:
        end = min(start + WINDOW_SECS, duration)
        texts: List[str] = []
        for seg in norm:
            s0, s1 = seg["start_sec"], seg["end_sec"]
            if s1 < start:
                continue
            if s0 > end:
                break
            if max(s0, start) < min(s1, end):  # overlap
                txt = seg["text"]
                if txt:
                    texts.append(txt)

        text_concat = " ".join(texts).strip()
        if text_concat:
            chunks.append(
                {
                    "hearing_id": hearing_id,
                    "chunk_start_sec": int(start),
                    "chunk_end_sec": int(end),
                    "text": text_concat,
                }
            )

        if start == duration:
            break
        start = start + STEP_SECS
        if start > duration:
            break

    return chunks


def main():
    input_paths = sorted(glob.glob(os.path.join("data", "transcripts", "*.json")))
    os.makedirs(os.path.join("data", "index"), exist_ok=True)
    out_path = os.path.join("data", "index", "chunks.jsonl")

    if not input_paths:
        console.print("[yellow]No transcripts found in data/transcripts/*.json[/yellow]")

    total_chunks = 0
    with open(out_path, "wb") as out:
        for p in track(input_paths, description="Chunking transcripts"):
            obj = load_transcript(p)
            hearing_id = obj.get("hearing_id") or os.path.splitext(os.path.basename(p))[0]
            segments = obj.get("segments") or []
            chunks = segments_to_chunks(hearing_id, segments)
            total_chunks += len(chunks)
            for ch in chunks:
                out.write(orjson.dumps(ch))
                out.write(b"\n")

    console.print(f"[green]Wrote {total_chunks} chunks -> {out_path}[/green]")


if __name__ == "__main__":
    main()
