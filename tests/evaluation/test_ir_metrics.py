from __future__ import annotations

import math

import pytest

from src.evaluation.ir_metrics import mean_metrics, mrr_at_k, ndcg_at_k, recall_at_k


def test_ndcg_perfect_and_zero() -> None:
    qrels = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "x"], qrels, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], qrels, 10) == 0.0


def test_ndcg_hand_computed() -> None:
    # relevant {a, b}; ranking x, a, y, b
    # DCG = 1/log2(3) + 1/log2(5); IDCG = 1 + 1/log2(3)
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "a", "y", "b"], {"a": 1, "b": 1}, 10) == pytest.approx(expected)


def test_ndcg_ideal_uses_all_relevant_not_just_found() -> None:
    """Missing relevant docs must lower nDCG -- the standard definition."""
    assert ndcg_at_k(["a"], {"a": 1, "b": 1, "c": 1}, 10) < 1.0


def test_ndcg_respects_cutoff() -> None:
    assert ndcg_at_k(["x", "y", "a"], {"a": 1}, k=2) == 0.0


def test_recall_and_mrr() -> None:
    qrels = {"a": 1, "b": 1, "c": 1, "d": 0}
    ranking = ["d", "a", "x", "b"]
    assert recall_at_k(ranking, qrels, 10) == pytest.approx(2 / 3)
    assert mrr_at_k(ranking, qrels, 10) == pytest.approx(0.5)  # "d" has grade 0
    assert mrr_at_k(ranking, qrels, k=1) == 0.0


def test_mean_metrics_averages_over_labelled_queries() -> None:
    runs = {"q1": ["a"], "q2": ["x"], "q_unlabelled": ["a"]}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    result = mean_metrics(runs, qrels, k=10)
    assert result["queries"] == 2
    assert result["ndcg@10"] == pytest.approx(0.5)
    assert result["recall@10"] == pytest.approx(0.5)


def test_matches_pytrec_eval_when_available() -> None:
    pytrec_eval = pytest.importorskip("pytrec_eval")
    qrels = {"q1": {"a": 1, "b": 2, "c": 1}, "q2": {"z": 1}}
    runs = {"q1": ["x", "b", "a", "y"], "q2": ["y", "z"]}
    run_scores = {q: {d: float(len(r) - i) for i, d in enumerate(r)} for q, r in runs.items()}
    reference = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"}).evaluate(run_scores)
    for q in qrels:
        assert ndcg_at_k(runs[q], qrels[q], 10) == pytest.approx(reference[q]["ndcg_cut_10"])
