"""Structure-aware chunking: one chunk per numbered clause ("## n. Heading").

Each chunk keeps doc metadata (front matter) so we can cite precisely and
filter by access level at retrieval time. Optionally prepends a short
contextual header (doc title / supplier) so clause text like "payable within
30 days" is retrievable by supplier name.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)
CLAUSE = re.compile(r"^## (\d+)\. (.+)$", re.M)
TITLE = re.compile(r"^# (.+)$", re.M)


@dataclass
class Chunk:
    chunk_id: str          # "<doc_id>#<clause>"
    doc_id: str
    clause: str
    heading: str
    text: str              # text used for indexing
    raw: str               # clause body only (for citation display)
    meta: dict = field(default_factory=dict)


def parse_front_matter(md: str) -> tuple[dict, str]:
    m = FRONT.match(md)
    if not m:
        return {}, md
    meta = {}
    for line in m.group(1).splitlines():
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    return meta, md[m.end():]


def chunk_document(md: str, context_header: bool = True) -> list[Chunk]:
    meta, body = parse_front_matter(md)
    title_m = TITLE.search(body)
    title = title_m.group(1) if title_m else meta.get("title", "")
    marks = list(CLAUSE.finditer(body))
    chunks = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        clause_body = body[m.end():end].strip()
        heading = m.group(2).strip()
        header = ""
        if context_header:
            parts = [title]
            if meta.get("supplier_name"):
                parts.append(f"Supplier: {meta['supplier_name']} ({meta.get('supplier_id', '')})")
            parts.append(f"Doc: {meta.get('doc_id', '')}")
            header = " | ".join(p for p in parts if p) + "\n"
        chunks.append(Chunk(
            chunk_id=f"{meta.get('doc_id')}#{m.group(1)}", doc_id=meta.get("doc_id", ""),
            clause=m.group(1), heading=heading,
            text=f"{header}{m.group(1)}. {heading}\n{clause_body}", raw=clause_body, meta=meta))
    return chunks


def load_corpus(data_dir: str | Path = "data", context_header: bool = True) -> list[Chunk]:
    data_dir = Path(data_dir)
    out: list[Chunk] = []
    for sub in ("contracts", "policies"):
        for p in sorted((data_dir / sub).glob("*.md")):
            out.extend(chunk_document(p.read_text(), context_header))
    return out
