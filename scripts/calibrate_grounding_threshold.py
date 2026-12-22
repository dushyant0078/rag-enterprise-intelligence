"""Calibrate the citation-confidence threshold for cross-encoder scores.

ResponseValidator rejects an answer whose cited chunks score below a
threshold. 0.7 was chosen for the small sample corpus, where relevant chunks
score ~0.9-1.0. On real contracts, the MS MARCO cross-encoder (trained on web
search, not legal text) gives relevant clauses much lower probabilities
(median ~0.25; "Governing Law" clauses ~0.02), so 0.7 would refuse about
two-thirds of answerable questions.

This script picks the threshold from data, on CUAD contracts that are **not**
used by the evaluation (scripts/evaluate_cuad_generation.py samples only
from the first half of the seeded contract order; calibration uses the
second half):

* answerable question → score = best cross-encoder probability among the
  retrieved top-5 chunks that contain the labelled clause (0 if none does):
  the evidence the LLM could cite;
* clause absent → score = best probability among the retrieved top-5 chunks:
  the most tempting thing to cite.

The threshold maximizes Youden's J (TPR - FPR) for telling them apart. The
result goes to docs/benchmarks/grounding_calibration.{json,md}, and the value
is used as DEFAULT_CROSS_ENCODER_THRESHOLD in src/runtime.py.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from src.evaluation.cuad import chunk_contains_evidence, chunk_contract, download_cuad, load_cuad

CACHE_DIR = Path("data/benchmarks")
OUT_DIR = Path("docs/benchmarks")
N_CONTRACTS = 100
CALIBRATION = slice(50, 100)  # evaluation uses contracts [0, 50)


def collect_scores() -> tuple[list[float], list[float], dict[str, list[float]]]:
    from src.embeddings.fastembed_backend import FastEmbedEmbedding
    from src.memory.pipeline_factory import IndexBundle, build_retriever
    from src.reranking.fastembed_cross_encoder import FastEmbedCrossEncoderReranker
    from src.retrieval.vectorstore.faiss_store import FaissVectorStore
    from src.retrieval.vectorstore.schemas import VectorRecord

    contracts, questions = load_cuad(download_cuad(CACHE_DIR), N_CONTRACTS)
    embedding = FastEmbedEmbedding()
    reranker = FastEmbedCrossEncoderReranker()
    tmp = Path(tempfile.mkdtemp())
    positives, negatives = [], []
    by_category: dict[str, list[float]] = {}
    for contract in contracts[CALIBRATION]:
        chunks = chunk_contract(contract)
        vectors = embedding.embed([c.text for c in chunks])
        records = [
            VectorRecord(
                id=c.chunk_id,
                vector=vectors[i].tolist(),
                metadata={"text": c.text, "doc_id": c.doc_id, "page_numbers": c.page_numbers},
            )
            for i, c in enumerate(chunks)
        ]
        store = FaissVectorStore(persist_dir=tmp / contract.contract_id, dimensions=384)
        store.upsert(records)
        retriever = build_retriever(IndexBundle(store, embedding, records), mode="hybrid")
        for q in (q for q in questions if q.contract_id == contract.contract_id):
            top = reranker.rerank(q.question, retriever.retrieve(q.question, top_k=5))
            if q.answerable:
                scores = [c.score for c in top if chunk_contains_evidence(c.text, q.gold_spans)]
                positives.append(max(scores, default=0.0))
                by_category.setdefault(q.category, []).append(positives[-1])
            else:
                negatives.append(max((c.score for c in top), default=0.0))
    return positives, negatives, by_category


def youden(positives: list[float], negatives: list[float]) -> tuple[float, float, float, float]:
    """(threshold, tpr, fpr, auc) at the threshold maximizing TPR - FPR."""
    candidates = sorted(set(positives + negatives))
    best = (1.0, 0.0, 0.0)
    for t in candidates:
        tpr = sum(p >= t for p in positives) / len(positives)
        fpr = sum(n >= t for n in negatives) / len(negatives)
        if tpr - fpr > best[1] - best[2]:
            best = (t, tpr, fpr)
    auc = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives) / (
        len(positives) * len(negatives)
    )
    return best[0], best[1], best[2], auc


def main() -> None:
    positives, negatives, by_category = collect_scores()
    threshold, tpr, fpr, auc = youden(positives, negatives)

    def at(t: float) -> tuple[float, float]:
        return (
            sum(p >= t for p in positives) / len(positives),
            sum(n >= t for n in negatives) / len(negatives),
        )

    tpr_07, fpr_07 = at(0.7)
    result = {
        "calibration_contracts": "CUAD seeded order, contracts 50-99 (evaluation uses 0-49)",
        "answerable_questions": len(positives),
        "absent_questions": len(negatives),
        "auc": auc,
        "youden_threshold": threshold,
        "tpr_at_threshold": tpr,
        "fpr_at_threshold": fpr,
        "tpr_at_0.7": tpr_07,
        "fpr_at_0.7": fpr_07,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "grounding_calibration.json").write_text(json.dumps(result, indent=2))
    rows = [(t, *at(t)) for t in (0.7, 0.3, 0.1, 0.05, round(threshold, 4), 0.01)]
    lines = [
        "# Grounding threshold calibration (CUAD)",
        "",
        "Cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2` probabilities on "
        f"{len(positives)} questions "
        f"whose clause is present and {len(negatives)} whose clause is absent, from 50 CUAD "
        "contracts **not used in the evaluation**. Generated by "
        "`python -m scripts.calibrate_grounding_threshold`.",
        "",
        f"ROC AUC for separating the two groups: **{auc:.3f}**. Youden-optimal threshold: "
        f"**{threshold:.4f}** (TPR {tpr:.0%}, FPR {fpr:.0%}).",
        "",
        "| Threshold | Present: evidence passes | Absent: best chunk passes |",
        "|---|---|---|",
    ]
    for t, a, b in sorted(set(rows), reverse=True):
        lines.append(f"| {t:g} | {a:.0%} | {b:.0%} |")
    lines += ["", "Median evidence score by clause type:", ""]
    for cat, scores in sorted(by_category.items()):
        s = sorted(scores)
        lines.append(f"- {cat}: {s[len(s) // 2]:.3f} (n={len(s)})")
    (OUT_DIR / "grounding_calibration.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
