#!/usr/bin/env python3
"""
Optional extractor over top-5 hits from data/index/last_query.jsonl.

- If alias prefilter already matched: do deterministic regex span extraction (no LLM).
- Else if OPENAI_API_KEY is set: call OpenAI with temperature=0 and strict JSON JSON-only.
- Else: skip with a clear log.

Output: data/index/extractions.jsonl (one JSON per processed chunk)
"""
from __future__ import annotations

import os
import re
from typing import List, Dict, Any, Optional

import orjson
from pydantic import BaseModel, Field, ValidationError, ConfigDict
from rich.console import Console

console = Console()

LAST_QUERY_PATH = os.path.join("data", "index", "last_query.jsonl")
META_PATH = os.path.join("data", "index", "meta.jsonl")
EXTRACTIONS_PATH = os.path.join("data", "index", "extractions.jsonl")

ALIASES = [
    "University of Hawaiʻi",
    "University of Hawaii",
    "UH",
    "UH System",
    "UH Mānoa",
    "UH Manoa",
    "University of Hawaiʻi at Mānoa",
    "UH Hilo",
    "University of Hawaiʻi at Hilo",
    "UH West Oʻahu",
    "UH West Oahu",
    "Board of Regents",
    "Hawaiʻi Community College",
    "Kapiʻolani Community College",
    "Leeward Community College",
    "Honolulu Community College",
    "Windward Community College",
    "Kauaʻi Community College",
    "Maui College",
]

CANON_MAP = {
    "University of Hawaiʻi at Mānoa": "UH Mānoa",
    "UH Mānoa": "UH Mānoa",
    "UH Manoa": "UH Mānoa",
    "University of Hawaiʻi": "UH System",
    "University of Hawaii": "UH System",
    "UH System": "UH System",
    "UH": "UH System",
    "UH Hilo": "UH Hilo",
    "University of Hawaiʻi at Hilo": "UH Hilo",
    "UH West Oʻahu": "UH West Oʻahu",
    "UH West Oahu": "UH West Oʻahu",
    "Board of Regents": "UH Board of Regents",
    "Hawaiʻi Community College": "Hawaiʻi Community College",
    "Kapiʻolani Community College": "Kapiʻolani Community College",
    "Leeward Community College": "Leeward Community College",
    "Honolulu Community College": "Honolulu Community College",
    "Windward Community College": "Windward Community College",
    "Kauaʻi Community College": "Kauaʻi Community College",
    "Maui College": "UH Maui College",
}

alias_regex = re.compile(
    r"|".join([re.escape(a).replace("O\\ʻ", "O[ʻ']") for a in ALIASES]), re.IGNORECASE
)

class Mention(BaseModel):
    span: str
    unit: str

class Extraction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    hearing_id: str
    chunk_start_sec: int
    chunk_end_sec: int
    mentions: List[Mention] = Field(default_factory=list)

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                rows.append(orjson.loads(line))
    return rows

def load_full_text(hearing_id: str, start_sec: int, end_sec: int) -> Optional[str]:
    if not os.path.exists(META_PATH):
        return None
    with open(META_PATH, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            obj = orjson.loads(line)
            if (
                obj.get("hearing_id") == hearing_id
                and obj.get("chunk_start_sec") == start_sec
                and obj.get("chunk_end_sec") == end_sec
            ):
                return obj.get("text")
    return None

def deterministic_spans(text: str) -> List[Mention]:
    out: List[Mention] = []
    if not text:
        return out
    for m in alias_regex.finditer(text):
        span = m.group(0)
        if re.fullmatch("Board of Regents", span, flags=re.IGNORECASE):
            if not re.search(r"\bUH\b|University of Hawai", text, flags=re.IGNORECASE):
                continue
        canon = CANON_MAP.get(span, CANON_MAP.get(span.title(), "UH System"))
        out.append(Mention(span=span, unit=canon))
    # dedupe
    uniq = {}
    for a in out:
        uniq[(a.span.lower(), a.unit)] = a
    return list(uniq.values())

def openai_extract(text: str) -> List[Mention]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        console.print("[yellow]No OPENAI_API_KEY; skipping LLM extraction for this chunk[/yellow]")
        return []
    try:
        import openai
        openai.api_key = api_key
        system = (
            "Extract direct mentions of the University of Hawai‘i system and its campuses. "
            "Return ONLY JSON with a 'mentions' array; no prose."
        )
        user = (
            "Text:\n"
            f"{text}\n\n"
            "Return JSON like:\n"
            "{ \"mentions\": [ {\"span\": \"...\", \"unit\": \"...\"} ] }\n"
            "Use canonical units: 'UH System', 'UH Mānoa', 'UH Hilo', 'UH West Oʻahu', 'UH Board of Regents', "
            "specific UH community colleges, etc. Only extract explicit mentions."
        )
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        content = resp["choices"][0]["message"]["content"]
        data = orjson.loads(content)
        out: List[Mention] = []
        for m in data.get("mentions", []):
            span = str(m.get("span", "")).strip()
            unit = str(m.get("unit", "")).strip()
            if span and unit:
                out.append(Mention(span=span, unit=unit))
        return out
    except Exception as e:
        console.print(f"[yellow]OpenAI extract failed: {e}[/yellow]")
        return []

def main():
    hits = read_jsonl(LAST_QUERY_PATH)
    if not hits:
        console.print("[red]No last_query.jsonl found. Run src/search.py first.[/red]")
        return
    top5 = [h for h in hits if isinstance(h.get("rank"), int) and h["rank"] <= 5]

    os.makedirs(os.path.dirname(EXTRACTIONS_PATH), exist_ok=True)
    wrote = 0
    with open(EXTRACTIONS_PATH, "ab") as out:
        for h in top5:
            hearing_id = h["hearing_id"]
            s = int(h["chunk_start_sec"])
            e = int(h["chunk_end_sec"])
            text = load_full_text(hearing_id, s, e) or h.get("snippet", "")

            if h.get("alias_hit"):
                mentions = deterministic_spans(text)
            else:
                mentions = openai_extract(text)

            try:
                rec = Extraction(
                    hearing_id=hearing_id,
                    chunk_start_sec=s,
                    chunk_end_sec=e,
                    mentions=mentions or [],
                )
            except ValidationError as ve:
                console.print(f"[yellow]Validation failed, skipping {hearing_id}:{s}-{e}: {ve}[/yellow]")
                continue

            out.write(orjson.dumps(rec.model_dump()))
            out.write(b"\n")
            wrote += 1

    console.print(f"[green]Wrote {wrote} extraction rows -> {EXTRACTIONS_PATH}[/green]")

if __name__ == "__main__":
    main()
