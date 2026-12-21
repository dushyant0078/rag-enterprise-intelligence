"""Standard (TREC / BEIR-convention) ranking metrics over exact doc ids.

retrieval_metrics.py scores this project's small sample corpus, where ground
truth is written as domain *prefixes*, so its nDCG normalizes by the hits it
finds. That is fine for that corpus but not comparable with published
numbers. These functions use the textbook definitions (exact-id relevance,
ideal DCG over min(|relevant|, k) items), so results on BEIR datasets line up
with the BEIR leaderboard. Cross-checked against pytrec_eval in
tests/evaluation/test_ir_metrics.py.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def ndcg_at_k(ranked_ids: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    """Graded nDCG@k with linear gain (rel / log2(rank + 1)), as in pytrec_eval."""
    if not qrels:
        return 0.0
    dcg = sum(
        qrels.get(doc_id, 0) / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked_ids[:k], start=1)
    )
    ideal = sorted((g for g in qrels.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_ids: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    relevant = {d for d, g in qrels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked_ids[:k])) / len(relevant)


def mrr_at_k(ranked_ids: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def mean_metrics(
    runs: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, int]], k: int = 10
) -> dict[str, float]:
    """Average each metric over every query that has qrels."""
    qids = [q for q in qrels if q in runs]
    if not qids:
        return {f"ndcg@{k}": 0.0, f"recall@{k}": 0.0, f"mrr@{k}": 0.0, "queries": 0}
    n = len(qids)
    return {
        f"ndcg@{k}": sum(ndcg_at_k(runs[q], qrels[q], k) for q in qids) / n,
        f"recall@{k}": sum(recall_at_k(runs[q], qrels[q], k) for q in qids) / n,
        f"mrr@{k}": sum(mrr_at_k(runs[q], qrels[q], k) for q in qids) / n,
        "queries": n,
    }
