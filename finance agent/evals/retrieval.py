"""Compare retrieval configurations on data/eval/retrieval_eval.jsonl.

Configs: bm25, dense, hybrid (RRF), hybrid+rerank. Each is run with and
without the contextual chunk header (ablation).

Metrics (in-scope questions, gold = "<doc>#<clause>"):
  Recall@1/3/5   gold chunk appears in top-k
  DocHit@5       right document in top-5 (even if wrong clause)
  MRR@10, nDCG@10 (single relevant item)
Out-of-scope questions are reported separately (top-1 score) to inform a
"not found" threshold.

Usage:
  python -m evals.retrieval                 # all configs (needs sentence-transformers)
  python -m evals.retrieval --only bm25     # no model download needed
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from finance_agent.rag.chunking import load_corpus
from finance_agent.rag.retrievers import BM25, Dense, Reranker, allowed_indices, rrf

K_CAND = 30  # candidates per retriever before fusion / re-rank


def metrics(ranked_ids: list[str], gold: str, gold_doc: str) -> dict:
    rank = ranked_ids.index(gold) + 1 if gold in ranked_ids else None
    return {
        "r1": float(rank == 1), "r3": float(bool(rank and rank <= 3)), "r5": float(bool(rank and rank <= 5)),
        "doc5": float(any(r.startswith(gold_doc + "#") for r in ranked_ids[:5])),
        "mrr": 1.0 / rank if rank and rank <= 10 else 0.0,
        "ndcg": 1.0 / math.log2(rank + 1) if rank and rank <= 10 else 0.0,
    }


def run(config: str, chunks, idx, q: str, allowed):
    if config == "bm25":
        return idx["bm25"].search(q, 10, allowed)
    if config == "dense":
        return idx["dense"].search(q, 10, allowed)
    fused = rrf([idx["bm25"].search(q, K_CAND, allowed), idx["dense"].search(q, K_CAND, allowed)], k=K_CAND)
    if config == "hybrid":
        return fused[:10]
    if config == "hybrid+rerank":
        return idx["rerank"].rerank(q, fused, 10)
    raise ValueError(config)


def evaluate(data_dir: str, configs: list[str], context_header: bool, role: str):
    chunks = load_corpus(data_dir, context_header)
    allowed = allowed_indices(chunks, role)
    idx = {"bm25": BM25(chunks)}
    if any(c != "bm25" for c in configs):
        idx["dense"] = Dense(chunks)
    if "hybrid+rerank" in configs:
        idx["rerank"] = Reranker(chunks)

    qs = [json.loads(l) for l in Path(data_dir, "eval", "retrieval_eval.jsonl").read_text().splitlines()]
    rows, failures = [], []
    for cfg in configs:
        agg, oos, t0, n = {}, [], time.perf_counter(), 0
        for q in qs:
            res = run(cfg, chunks, idx, q["question"], allowed)
            ids = [chunks[i].chunk_id for i, _ in res]
            if not q["gold_doc"]:
                oos.append(res[0][1] if res else 0.0)
                continue
            gold = f"{q['gold_doc']}#{q['gold_clause']}"
            m = metrics(ids, gold, q["gold_doc"])
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
            if not m["r1"]:
                failures.append({"config": cfg, "header": context_header, "id": q["id"],
                                 "question": q["question"], "gold": gold, "top3": ids[:3]})
        ms = (time.perf_counter() - t0) / len(qs) * 1000
        rows.append({"config": cfg, "context_header": context_header, "n": n,
                     **{k: round(v / n, 3) for k, v in agg.items()},
                     "oos_top1_score": [round(s, 3) for s in oos], "ms_per_query": round(ms, 1)})
    return rows, failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--only", nargs="*", default=["bm25", "dense", "hybrid", "hybrid+rerank"])
    ap.add_argument("--role", default="admin", help="access role used for filtering (admin = see all)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    all_rows, all_fail = [], []
    for header in (False, True):
        rows, fails = evaluate(a.data, a.only, header, a.role)
        all_rows += rows
        all_fail += fails

    Path(a.out).mkdir(exist_ok=True)
    Path(a.out, "retrieval_results.json").write_text(json.dumps(all_rows, indent=2))
    Path(a.out, "retrieval_failures.jsonl").write_text("\n".join(json.dumps(f) for f in all_fail))

    hdr = "| config | ctx header | R@1 | R@3 | R@5 | DocHit@5 | MRR@10 | nDCG@10 | ms/q |"
    lines = [hdr, "|" + "---|" * 9]
    for r in all_rows:
        lines.append(f"| {r['config']} | {'yes' if r['context_header'] else 'no'} | {r['r1']:.3f} | {r['r3']:.3f} | "
                     f"{r['r5']:.3f} | {r['doc5']:.3f} | {r['mrr']:.3f} | {r['ndcg']:.3f} | {r['ms_per_query']} |")
    table = "\n".join(lines)
    Path(a.out, "retrieval_results.md").write_text(table + "\n")
    print(table)
    print(f"\nfailures (top-1 miss) written to {a.out}/retrieval_failures.jsonl ({len(all_fail)} rows)")


if __name__ == "__main__":
    main()
