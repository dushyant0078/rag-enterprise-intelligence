"""Retrieval benchmark on a public BEIR dataset (default: SciFact).

Runs this project's *own* retrieval components -- FaissVectorStore,
DenseRetriever, BM25Retriever, HybridRetriever, and the cross-encoder
reranker -- on a standard dataset with human relevance labels, so the
numbers are comparable with published BEIR results rather than measured on
a hand-made toy corpus.

Configurations compared:
  1. tfidf_svd64       -- the previous default embedding (TF-IDF + SVD to 64 dims)
  2. bm25              -- lexical BM25
  3. dense_bge_small   -- BAAI/bge-small-en-v1.5 via FastEmbed (ONNX)
  4. hybrid            -- dense + BM25 (min-max fusion, 0.6 / 0.4)
  5. hybrid_lexical    -- hybrid top-30 reranked by the lexical-overlap reranker
  6. hybrid_rerank     -- hybrid top-30 reranked by a MiniLM cross-encoder

Usage:
    python -m scripts.benchmark_retrieval_beir                # SciFact, all configs
    python -m scripts.benchmark_retrieval_beir --max-queries 50   # quick smoke run

Needs network access to huggingface.co (dataset + model download, cached
after the first run). Writes docs/benchmarks/<dataset>_retrieval.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.embeddings.base import EmbeddingModel
from src.evaluation.ir_metrics import mean_metrics
from src.retrieval.base import BaseRetriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse_bm25 import BM25Retriever
from src.retrieval.vectorstore.faiss_store import FaissVectorStore
from src.retrieval.vectorstore.schemas import VectorRecord

CACHE_DIR = Path("data/benchmarks")
OUT_DIR = Path("docs/benchmarks")
K = 10
RERANK_POOL = 30


def load_beir(dataset: str) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Returns (corpus {doc_id: text}, queries {qid: text}, qrels {qid: {doc_id: grade}})."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    def fetch(repo: str, filename: str) -> str:
        return hf_hub_download(repo, filename, repo_type="dataset", cache_dir=str(CACHE_DIR))

    corpus_df = pd.read_parquet(fetch(f"BeIR/{dataset}", "corpus/corpus-00000-of-00001.parquet"))
    queries_df = pd.read_parquet(fetch(f"BeIR/{dataset}", "queries/queries-00000-of-00001.parquet"))
    qrels_df = pd.read_csv(fetch(f"BeIR/{dataset}-qrels", "test.tsv"), sep="\t", dtype=str)

    corpus = {
        str(doc_id): f"{title}. {text}" if title else str(text)
        for doc_id, title, text in zip(
            corpus_df["_id"], corpus_df["title"], corpus_df["text"], strict=True
        )
    }
    queries = {
        str(qid): str(text) for qid, text in zip(queries_df["_id"], queries_df["text"], strict=True)
    }
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for r in qrels_df.itertuples():
        qrels[str(r[1])][str(r[2])] = int(r[3])
    return corpus, queries, dict(qrels)


def build_records(corpus: dict[str, str], vectors: np.ndarray | None) -> list[VectorRecord]:
    ids = list(corpus)
    return [
        VectorRecord(
            id=doc_id,
            vector=vectors[i].tolist() if vectors is not None else [0.0],
            metadata={"text": corpus[doc_id], "doc_id": doc_id},
        )
        for i, doc_id in enumerate(ids)
    ]


def dense_retriever(
    model: EmbeddingModel, corpus: dict[str, str], tag: str
) -> tuple[DenseRetriever, list[VectorRecord]]:
    cache = CACHE_DIR / f"{tag}_doc_vectors.npy"
    if cache.exists() and "tfidf" not in tag:
        vectors = np.load(cache)
    else:
        start = time.monotonic()
        vectors = model.embed(list(corpus.values()))
        print(f"  embedded {len(corpus)} docs with {tag} in {time.monotonic() - start:.0f}s")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
    records = build_records(corpus, vectors)
    store = FaissVectorStore(persist_dir=CACHE_DIR / f"faiss_{tag}", dimensions=vectors.shape[1])
    store.upsert(records)
    return DenseRetriever(embedding_model=model, vector_store=store), records


def run(
    name: str,
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    retrieve,
) -> dict:
    runs, latencies = {}, []
    for qid in qrels:
        start = time.monotonic()
        ranked = retrieve(queries[qid])
        latencies.append((time.monotonic() - start) * 1000)
        # BEIR convention (ignore_identical_ids): a document with the query's own id is
        # never a valid hit. Matters for ArguAna, whose queries are also corpus documents.
        runs[qid] = [doc_id for doc_id in ranked if doc_id != qid][:K]
    result = mean_metrics(runs, qrels, k=K)
    result["median_latency_ms"] = statistics.median(latencies)
    result["p95_latency_ms"] = float(np.percentile(latencies, 95))
    print(
        f"  {name:<18} nDCG@10={result['ndcg@10']:.4f}  Recall@10={result['recall@10']:.4f}  "
        f"MRR@10={result['mrr@10']:.4f}  median={result['median_latency_ms']:.1f}ms"
    )
    return result


def ids(retriever: BaseRetriever, k: int):
    # k + 1 so dropping a self-match (see run()) still leaves k results
    return lambda q: [c.doc_id for c in retriever.retrieve(q, top_k=k + 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--reranker-model", default="Xenova/ms-marco-MiniLM-L-6-v2")
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="skip the reranker rows (the cross-encoder costs ~2.7 s/query on 2 CPU cores)",
    )
    args = parser.parse_args()

    print(f"Loading BEIR/{args.dataset} ...")
    corpus, queries, qrels = load_beir(args.dataset)
    if args.max_queries:
        qrels = dict(list(qrels.items())[: args.max_queries])
    print(f"  {len(corpus)} documents, {len(qrels)} labeled test queries")

    results: dict[str, dict] = {}

    from src.embeddings.tfidf_backend import TfidfEmbedding

    tfidf = TfidfEmbedding(svd_dimensions=64).fit(list(corpus.values()))
    tfidf_ret, _ = dense_retriever(tfidf, corpus, f"{args.dataset}_tfidf_svd64")
    results["tfidf_svd64"] = run("tfidf_svd64", queries, qrels, ids(tfidf_ret, K))

    bm25 = BM25Retriever(build_records(corpus, None))
    results["bm25"] = run("bm25", queries, qrels, ids(bm25, K))

    from src.embeddings.fastembed_backend import FastEmbedEmbedding

    model = FastEmbedEmbedding(args.embedding_model)
    # Cache key includes the dataset: vectors are per corpus.
    tag = f"{args.dataset}_dense_" + args.embedding_model.split("/")[-1]
    dense, _ = dense_retriever(model, corpus, tag)
    results["dense_bge_small"] = run("dense_bge_small", queries, qrels, ids(dense, K))

    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=bm25)
    results["hybrid"] = run("hybrid", queries, qrels, ids(hybrid, K))

    if not args.no_rerank:
        from src.reranking.lexical_overlap import LexicalOverlapReranker

        lexical = LexicalOverlapReranker()

        def hybrid_lexical(q: str) -> list[str]:
            pool = hybrid.retrieve(q, top_k=RERANK_POOL)
            return [c.doc_id for c in lexical.rerank(q, pool, top_k=K + 1)]

        results["hybrid_lexical"] = run("hybrid_lexical", queries, qrels, hybrid_lexical)

        from src.reranking.fastembed_cross_encoder import FastEmbedCrossEncoderReranker

        reranker = FastEmbedCrossEncoderReranker(args.reranker_model)

        def hybrid_rerank(q: str) -> list[str]:
            pool = hybrid.retrieve(q, top_k=RERANK_POOL)
            return [c.doc_id for c in reranker.rerank(q, pool, top_k=K + 1)]

        results["hybrid_rerank"] = run("hybrid_rerank", queries, qrels, hybrid_rerank)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": f"BEIR/{args.dataset}",
        "documents": len(corpus),
        "queries": len(qrels),
        "embedding_model": args.embedding_model,
        "reranker_model": args.reranker_model,
        "rerank_pool": None if args.no_rerank else RERANK_POOL,
        "hardware": "CPU only",
    }
    (OUT_DIR / f"{args.dataset}_retrieval.json").write_text(
        json.dumps({"meta": meta, "results": results}, indent=2)
    )

    labels = {
        "tfidf_svd64": "TF-IDF + SVD-64 (previous default)",
        "bm25": "BM25",
        "dense_bge_small": "Dense: bge-small-en-v1.5",
        "hybrid": "Hybrid: dense + BM25",
        "hybrid_lexical": f"Hybrid + lexical-overlap rerank (top {RERANK_POOL})",
        "hybrid_rerank": f"Hybrid + cross-encoder rerank (top {RERANK_POOL})",
    }
    lines = [
        f"# Retrieval benchmark: BEIR/{args.dataset}",
        "",
        f"{len(corpus):,} documents, {len(qrels)} labeled test queries, CPU only. "
        "Generated by `python -m scripts.benchmark_retrieval_beir`.",
        "",
        "| Configuration | nDCG@10 | Recall@10 | MRR@10 | Median latency |",
        "|---|---|---|---|---|",
    ]
    for key, r in results.items():
        lines.append(
            f"| {labels[key]} | {r['ndcg@10']:.3f} | {r['recall@10']:.3f} | "
            f"{r['mrr@10']:.3f} | {r['median_latency_ms']:.0f} ms |"
        )
    (OUT_DIR / f"{args.dataset}_retrieval.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_DIR}/{args.dataset}_retrieval.json and .md")


if __name__ == "__main__":
    main()
