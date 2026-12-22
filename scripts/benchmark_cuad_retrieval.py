"""Retrieval benchmark on real contracts (CUAD).

For each sampled contract and clause question, retrieval runs over that
contract's own chunks (the "ask this document" setting), and a hit means a
retrieved chunk contains the lawyer-labelled clause text
(src/evaluation/cuad.py: chunk_contains_evidence). Only questions whose
clause is present are scored here; scripts/evaluate_cuad_generation.py
scores the absent ones (refusals).

Usage:
    python -m scripts.benchmark_cuad_retrieval                 # 100 contracts, 1,000 questions
    python -m scripts.benchmark_cuad_retrieval --contracts 20  # quick run

Writes docs/benchmarks/cuad_retrieval.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.evaluation.cuad import chunk_contains_evidence, chunk_contract, download_cuad, load_cuad
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse_bm25 import BM25Retriever
from src.retrieval.vectorstore.faiss_store import FaissVectorStore
from src.retrieval.vectorstore.schemas import VectorRecord

CACHE_DIR = Path("data/benchmarks")
OUT_DIR = Path("docs/benchmarks")
POOL = 30


def _records(chunks, vectors) -> list[VectorRecord]:
    return [
        VectorRecord(
            id=c.chunk_id,
            vector=(vectors[i].tolist() if vectors is not None else [0.0]),
            metadata={"text": c.text, "doc_id": c.doc_id, "page_numbers": c.page_numbers},
        )
        for i, c in enumerate(chunks)
    ]


def _first_hit_rank(ranked_texts: list[str], gold: list[str]) -> int | None:
    for rank, text in enumerate(ranked_texts, start=1):
        if chunk_contains_evidence(text, gold):
            return rank
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--contracts", type=int, default=100)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    contracts, questions = load_cuad(download_cuad(CACHE_DIR), args.contracts)
    answerable = [q for q in questions if q.answerable]
    print(f"{len(contracts)} contracts, {len(questions)} questions, {len(answerable)} answerable")

    chunks_by_contract = {c.contract_id: chunk_contract(c) for c in contracts}
    all_chunks = [ch for c in contracts for ch in chunks_by_contract[c.contract_id]]
    print(f"{len(all_chunks)} chunks")

    from src.embeddings.fastembed_backend import FastEmbedEmbedding
    from src.embeddings.tfidf_backend import TfidfEmbedding

    model = FastEmbedEmbedding()
    cache = CACHE_DIR / f"cuad{args.contracts}_bge-small_chunk_vectors.npy"
    if cache.exists():
        all_vectors = np.load(cache)
    else:
        start = time.monotonic()
        all_vectors = model.embed([c.text for c in all_chunks])
        np.save(cache, all_vectors)
        print(f"embedded chunks in {time.monotonic() - start:.0f}s")
    vector_of = {c.chunk_id: all_vectors[i] for i, c in enumerate(all_chunks)}

    reranker = None
    if not args.no_rerank:
        from src.reranking.fastembed_cross_encoder import FastEmbedCrossEncoderReranker

        reranker = FastEmbedCrossEncoderReranker()

    ranks: dict[str, list[int | None]] = defaultdict(list)
    per_category: dict[str, dict[str, list[int | None]]] = defaultdict(lambda: defaultdict(list))
    latencies: dict[str, list[float]] = defaultdict(list)
    tmp = Path(tempfile.mkdtemp())

    for contract in contracts:
        chunks = chunks_by_contract[contract.contract_id]
        qs = [q for q in answerable if q.contract_id == contract.contract_id]
        if not qs:
            continue
        vectors = np.stack([vector_of[c.chunk_id] for c in chunks])
        records = _records(chunks, vectors)
        store = FaissVectorStore(
            persist_dir=tmp / contract.contract_id, dimensions=vectors.shape[1]
        )
        store.upsert(records)
        dense = DenseRetriever(model, store)
        bm25 = BM25Retriever(_records(chunks, None))
        hybrid = HybridRetriever(dense, bm25)

        texts = [c.text for c in chunks]
        tfidf = TfidfEmbedding(svd_dimensions=min(64, max(1, len(texts) - 1))).fit(texts)
        tfidf_store = FaissVectorStore(
            persist_dir=tmp / f"tfidf-{contract.contract_id}", dimensions=tfidf.dimensions
        )
        tfidf_store.upsert(_records(chunks, tfidf.embed(texts)))
        tfidf_ret = DenseRetriever(tfidf, tfidf_store)

        systems = {
            "tfidf_svd64": lambda q, r=tfidf_ret: r.retrieve(q, top_k=10),
            "bm25": lambda q, r=bm25: r.retrieve(q, top_k=10),
            "dense_bge_small": lambda q, r=dense: r.retrieve(q, top_k=10),
            "hybrid": lambda q, r=hybrid: r.retrieve(q, top_k=10),
        }
        if reranker is not None:
            systems["hybrid_rerank"] = lambda q, r=hybrid: reranker.rerank(
                q, r.retrieve(q, top_k=POOL), top_k=10
            )

        for q in qs:
            for name, run in systems.items():
                start = time.monotonic()
                retrieved = run(q.question)
                latencies[name].append((time.monotonic() - start) * 1000)
                rank = _first_hit_rank([c.text for c in retrieved], q.gold_spans)
                ranks[name].append(rank)
                per_category[name][q.category].append(rank)

    def summarize(rs: list[int | None]) -> dict[str, float]:
        n = len(rs)
        return {
            "recall@1": sum(r is not None and r <= 1 for r in rs) / n,
            "recall@3": sum(r is not None and r <= 3 for r in rs) / n,
            "recall@5": sum(r is not None and r <= 5 for r in rs) / n,
            "mrr@10": sum(1 / r for r in rs if r is not None) / n,
            "questions": n,
        }

    results = {}
    for name, rs in ranks.items():
        results[name] = summarize(rs) | {"median_latency_ms": statistics.median(latencies[name])}
        r = results[name]
        print(
            f"  {name:<16} R@1={r['recall@1']:.3f} R@3={r['recall@3']:.3f} "
            f"R@5={r['recall@5']:.3f} MRR@10={r['mrr@10']:.3f} "
            f"median={r['median_latency_ms']:.0f}ms"
        )
    categories = {
        name: {cat: summarize(rs)["recall@5"] for cat, rs in cats.items()}
        for name, cats in per_category.items()
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": "CUAD v1 (CC BY 4.0)",
        "contracts": len(contracts),
        "answerable_questions": len(answerable),
        "chunks": len(all_chunks),
        "setting": "retrieval within each contract's own chunks",
        "hit": "a retrieved chunk contains >= 10 contiguous words of a lawyer-labelled span",
    }
    (OUT_DIR / "cuad_retrieval.json").write_text(
        json.dumps({"meta": meta, "results": results, "recall@5_by_category": categories}, indent=2)
    )

    labels = {
        "tfidf_svd64": "TF-IDF + SVD (previous default)",
        "bm25": "BM25",
        "dense_bge_small": "Dense: bge-small-en-v1.5",
        "hybrid": "**Hybrid: dense + BM25 (default)**",
        "hybrid_rerank": f"Hybrid + cross-encoder rerank (top {POOL})",
    }
    lines = [
        "# Retrieval benchmark: CUAD contracts",
        "",
        f"{len(contracts)} real commercial contracts (CUAD v1, CC BY 4.0), "
        f"{len(answerable)} clause "
        "questions whose clause is present, retrieval within each contract "
        f"({len(all_chunks):,} chunks in total). A hit is a retrieved chunk containing at least 10 "
        "contiguous words of the lawyer-labelled clause. Generated by "
        "`python -m scripts.benchmark_cuad_retrieval`.",
        "",
        "| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR@10 | Median latency |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {labels[name]} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | {r['recall@5']:.3f} "
            f"| {r['mrr@10']:.3f} | {r['median_latency_ms']:.0f} ms |"
        )
    lines += ["", "Recall@5 by clause type:", ""]
    names = list(results)
    lines.append("| Clause | " + " | ".join(labels[n].strip("*") for n in names) + " |")
    lines.append("|---" * (len(names) + 1) + "|")
    for cat in categories[names[0]]:
        cells = " | ".join(f"{categories[n][cat]:.2f}" for n in names)
        n_q = len(per_category[names[0]][cat])
        lines.append(f"| {cat} ({n_q}) | {cells} |")
    (OUT_DIR / "cuad_retrieval.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_DIR}/cuad_retrieval.json and .md")


if __name__ == "__main__":
    main()
