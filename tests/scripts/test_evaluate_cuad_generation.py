"""scripts/evaluate_cuad_generation.py with fake LLMs (no network)."""

from __future__ import annotations

import json

import pytest

from scripts import evaluate_cuad_generation as ev
from src.evaluation.cuad import CuadContract, CuadQuestion
from src.llm.base import BaseLLM
from src.llm.schemas import LLMResponse


class _JudgeLLM(BaseLLM):
    model_name = "judge"

    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, messages, *, temperature=0.1, max_tokens=1024) -> LLMResponse:
        return LLMResponse(content=self.reply, model="judge")


def _q(answerable: bool = True) -> CuadQuestion:
    return CuadQuestion(
        qid="c1__governing-law",
        contract_id="c1",
        category="Governing Law",
        question="Which law governs this contract?",
        gold_spans=(
            ["This Agreement shall be governed by the laws of the State of Delaware."]
            if answerable
            else []
        ),
    )


def _record(**overrides) -> dict:
    base = {
        "qid": "x",
        "category": "Governing Law",
        "answerable": True,
        "answer": "Delaware law.",
        "llm_refused": False,
        "citation_valid": True,
        "confidence": 0.5,
        "fabricated_citations": 0,
        "evidence_in_context": True,
        "citation_hit": True,
        "model": ev.GENERATOR,
        "verdict": None,
    }
    return base | overrides


def test_select_sample_is_seeded_and_balanced() -> None:
    qs = [
        CuadQuestion(f"q{i}", "c", "Governing Law", "?", ["x"] if i % 3 else []) for i in range(60)
    ]
    first = ev.select_sample(qs, 10, 8)
    assert [q.qid for q in first] == [q.qid for q in ev.select_sample(qs, 10, 8)]
    assert sum(q.answerable for q in first) == 10
    assert sum(not q.answerable for q in first) == 8


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ('{"verdict": "correct", "reason": "matches"}', "correct"),
        ('Sure: {"verdict": "partially_correct", "reason": "misses term"}', "partially_correct"),
        ("no json here", "unparseable"),
        ('{"verdict": "maybe"}', "unparseable"),
    ],
)
def test_judge_parsing(reply: str, verdict: str) -> None:
    out = ev.judge_record(_JudgeLLM(reply), _record(), _q())
    assert out["verdict"] == verdict
    assert out["judge_model"] == ev.JUDGE


def test_correctness_rules() -> None:
    # clause present: any refusal is wrong; otherwise the judge decides
    assert ev.is_correct(_record(llm_refused=True)) is False
    assert ev.is_correct(_record(citation_valid=False)) is False
    assert ev.is_correct(_record(verdict=None)) is None
    assert ev.is_correct(_record(verdict="correct")) is True
    assert ev.is_correct(_record(verdict="partially_correct")) is False
    assert ev.is_correct(_record(verdict="partially_correct"), lenient=True) is True
    # clause absent: refusing is right; an answer needs the judge to confirm "no such clause"
    assert ev.is_correct(_record(answerable=False, llm_refused=True)) is True
    assert ev.is_correct(_record(answerable=False, verdict="incorrect")) is False


def test_threshold_is_applied_after_the_fact_from_stored_confidence() -> None:
    present = _record(confidence=0.05, verdict="correct")
    absent = _record(answerable=False, confidence=0.05, verdict="incorrect")
    assert ev.is_correct(present, threshold=0.0) is True
    assert ev.is_correct(present, threshold=0.7) is False  # validator would have refused
    assert ev.is_correct(absent, threshold=0.0) is False  # hallucinated clause shown
    assert ev.is_correct(absent, threshold=0.7) is True  # ...but blocked at 0.7
    assert ev.needs_judge(_record(confidence=0.0)) is True  # graded even below threshold
    assert ev.needs_judge(_record(llm_refused=True)) is False


def test_wilson_interval() -> None:
    p, lo, hi = ev.wilson(40, 50)
    assert p == pytest.approx(0.8)
    assert lo < 0.8 < hi
    assert ev.wilson(0, 0) == (0.0, 0.0, 0.0)


def test_report_counts_fallbacks_and_fabrications() -> None:
    records = [
        _record(qid="a", verdict="correct"),
        _record(qid="b", llm_refused=True, evidence_in_context=False),
        _record(qid="c", answerable=False, llm_refused=True, citation_hit=False),
        _record(qid="d", model="fallback:deterministic", fabricated_citations=1, verdict="correct"),
    ]
    report = ev.build_report(records, total_planned=10)
    assert "**4 of 10**" in report
    assert "Fabricated citations (citing a passage that was never retrieved): **1**" in report
    assert "Answers not produced by the generator model: **1**" in report
    assert "(deployed)" in report


def test_answer_question_end_to_end_with_offline_models(monkeypatch, tmp_path) -> None:
    """Runs the real per-contract pipeline (chunking, hybrid retrieval, validator)
    with the offline TF-IDF embedding, lexical reranker and extractive LLM."""
    from src.embeddings.tfidf_backend import TfidfEmbedding
    from src.llm.deterministic_test_llm import DeterministicTestLLM
    from src.reranking.lexical_overlap import LexicalOverlapReranker

    text = (
        "MASTER SUPPLY AGREEMENT. The parties agree as follows. "
        + "Section 1. Supply. Supplier shall deliver products monthly to the buyer. " * 20
        + "Section 12. Governing Law. This Agreement shall be governed by the laws of the State "
        "of Delaware. "
        + "Section 13. Notices. Notices shall be sent in writing to the addresses above. " * 20
    )
    contract = CuadContract("c1", "Master Supply Agreement", text)

    class _OfflinePipelines(ev.ContractPipelines):
        def __init__(self, llm) -> None:
            self.llm = llm
            self.embedding = TfidfEmbedding(svd_dimensions=None).fit([text])
            self.reranker = LexicalOverlapReranker()
            self._tmp = tmp_path
            self._cache = {}

    record = ev.answer_question(_OfflinePipelines(DeterministicTestLLM()), contract, _q())
    assert record["evidence_in_context"] is True
    assert set(record) >= {"llm_refused", "citation_valid", "confidence", "citation_hit"}
    json.dumps(record)  # must be serializable for the records file
