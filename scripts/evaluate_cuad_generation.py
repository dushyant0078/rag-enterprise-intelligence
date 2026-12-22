"""End-to-end answer evaluation on real contracts (CUAD), resumable within
free-tier LLM quotas.

A fixed, seeded sample of CUAD clause questions (default 80 whose clause is
present + 70 whose clause is absent), drawn only from contracts that were
not used to calibrate the grounding threshold, runs through the full pipeline:
hybrid retrieval over that contract, cross-encoder grounding scores, the
LLM, and the citation validator. Each answer is then scored three ways:

1. Automatically, against the lawyer-labelled clause text:
   - evidence_in_context: did retrieval put the clause in front of the LLM?
   - citation_hit: does a citation point at a chunk containing the clause?
   - refused / grounded / fabricated citations
   The citation validator runs with threshold 0 and the raw LLM answer and
   citation confidences are stored, so the effect of any grounding threshold
   (including the calibrated default) is computed afterwards without spending
   more LLM calls.
2. By an LLM judge (a different model from the generator), which compares
   the answer with the labelled clause text: correct / partially_correct /
   incorrect. For questions whose clause is absent, an answer that says the
   contract has no such clause counts as correct, like a refusal does.
3. Rolled up with 95% Wilson confidence intervals.

Groq's free plan allows ~100 requests/day per model, so a run spends at most
--gen-budget generator calls and --judge-budget judge calls, appends every
finished record to docs/benchmarks/cuad_generation_records.jsonl and exits.
The next run (the workflow runs daily) resumes where this one stopped. The
report is rebuilt from all records after every run.

Usage:
    GROQ_API_KEY=... python -m scripts.evaluate_cuad_generation
    python -m scripts.evaluate_cuad_generation --report-only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from src.evaluation.cuad import (
    CuadContract,
    CuadQuestion,
    chunk_contains_evidence,
    chunk_contract,
    download_cuad,
    load_cuad,
)
from src.prompting.guardrails import INSUFFICIENT_EVIDENCE_PHRASE
from src.runtime import DEFAULT_CROSS_ENCODER_THRESHOLD

SWEEP = (0.0, 0.01, DEFAULT_CROSS_ENCODER_THRESHOLD, 0.3, 0.7)

CACHE_DIR = Path("data/benchmarks")
OUT_DIR = Path("docs/benchmarks")
RECORDS = OUT_DIR / "cuad_generation_records.jsonl"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GENERATOR = "openai/gpt-oss-120b"
JUDGE = "openai/gpt-oss-20b"

JUDGE_PROMPT = """You are grading an answer produced by a contract question-answering system.

Question about one contract: {question}

What lawyers labelled in this contract for this question:
{gold}

System's answer:
{answer}

Grade the answer's substance against the lawyers' labels. Ignore citation formatting.
- "correct": states what the labelled text says on the point asked (or, if the labels say
  there is no such clause, says the contract has no such provision / does not address it).
- "partially_correct": right in part, but misses or garbles something material.
- "incorrect": contradicts the labels, describes a clause that is not there, or answers
  something else.

Reply with only a JSON object: {{"verdict": "correct" | "partially_correct" | "incorrect",
"reason": "<one short sentence>"}}"""


# --------------------------------------------------------------------------- sample


def select_sample(
    questions: list[CuadQuestion], n_answerable: int, n_unanswerable: int, seed: int = 7
) -> list[CuadQuestion]:
    rng = random.Random(seed)
    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    sample = answerable[:n_answerable] + unanswerable[:n_unanswerable]
    rng.shuffle(sample)  # interleave, so a partial run covers both kinds
    return sample


# --------------------------------------------------------------------------- pipeline


class ContractPipelines:
    """One RAG pipeline per contract (built on first use), all sharing the
    embedding model, reranker and rate-limited LLM."""

    def __init__(self, llm) -> None:
        from src.embeddings.fastembed_backend import FastEmbedEmbedding
        from src.reranking.fastembed_cross_encoder import FastEmbedCrossEncoderReranker

        self.llm = llm
        self.embedding = FastEmbedEmbedding()
        self.reranker = FastEmbedCrossEncoderReranker()
        self._tmp = Path(tempfile.mkdtemp())
        self._cache: dict[str, object] = {}

    def get(self, contract: CuadContract):
        if contract.contract_id in self._cache:
            return self._cache[contract.contract_id]
        from src.citations.response_validator import ResponseValidator
        from src.memory.pipeline_factory import IndexBundle, build_retriever
        from src.memory.rag_pipeline import ConversationalRAGPipeline
        from src.prompting.registry import get_template
        from src.retrieval.vectorstore.faiss_store import FaissVectorStore
        from src.retrieval.vectorstore.schemas import VectorRecord
        from src.runtime import funnel_sizes

        chunks = chunk_contract(contract)
        vectors = self.embedding.embed([c.text for c in chunks])
        records = [
            VectorRecord(
                id=c.chunk_id,
                vector=vectors[i].tolist(),
                metadata={"text": c.text, "doc_id": c.doc_id, "page_numbers": c.page_numbers},
            )
            for i, c in enumerate(chunks)
        ]
        store = FaissVectorStore(
            persist_dir=self._tmp / contract.contract_id, dimensions=self.embedding.dimensions
        )
        store.upsert(records)
        retrieval_k, rerank_k = funnel_sizes(self.reranker)
        pipeline = ConversationalRAGPipeline(
            retriever=build_retriever(IndexBundle(store, self.embedding, records), mode="hybrid"),
            llm=self.llm,
            prompt_template=get_template("qa"),
            reranker=self.reranker,
            # Threshold 0: keep every validly cited answer, so any threshold can be
            # applied afterwards from the stored confidences (see answered_at).
            response_validator=ResponseValidator(min_confidence=0.0),
            retrieval_top_k=retrieval_k,
            rerank_top_k=rerank_k,
        )
        self._cache[contract.contract_id] = pipeline
        return pipeline


def answer_question(pipelines: ContractPipelines, contract: CuadContract, q: CuadQuestion) -> dict:
    pipeline = pipelines.get(contract)
    session = pipeline.start_session(user_id="cuad-eval")  # type: ignore[attr-defined]
    result = pipeline.ask(session, q.question)  # type: ignore[attr-defined]
    raw = result.original_answer_text
    llm_refused = _normalize(INSUFFICIENT_EVIDENCE_PHRASE) in _normalize(raw)
    resolved = [c for c in result.citations if not c.is_fabricated]
    by_id = {c.chunk_id: c for c in result.retrieved_passages}
    cited_texts = [by_id[c.chunk_id].text for c in result.citations if c.chunk_id in by_id]
    return {
        "qid": q.qid,
        "contract_id": q.contract_id,
        "category": q.category,
        "question": q.question,
        "answerable": q.answerable,
        "answer": raw,
        "llm_refused": llm_refused,
        "citation_valid": bool(resolved) and not result.fabricated_citations,
        "confidence": result.confidence_score,
        "fabricated_citations": len(result.fabricated_citations),
        "evidence_in_context": q.answerable
        and any(chunk_contains_evidence(c.text, q.gold_spans) for c in result.retrieved_passages),
        "citation_hit": q.answerable
        and any(chunk_contains_evidence(t, q.gold_spans) for t in cited_texts),
        "model": result.metadata.get("model"),
        "latency_ms": result.metadata.get("stage_latencies_ms", {}).get("total_ms"),
        "verdict": None,
        "judge_reason": None,
    }


# --------------------------------------------------------------------------- judge


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).strip().lower()


def answered_at(record: dict, threshold: float) -> bool:
    """Would the deployed validator show this answer at `threshold`? (Mirrors
    ResponseValidator: valid citations and mean citation confidence >= threshold.)
    Otherwise the user sees the insufficient-evidence refusal."""
    return (
        not record["llm_refused"] and record["citation_valid"] and record["confidence"] >= threshold
    )


def needs_judge(record: dict) -> bool:
    return record["verdict"] is None and answered_at(record, 0.0)


def judge_record(judge_llm, record: dict, q: CuadQuestion) -> dict:
    gold = (
        "\n---\n".join(span[:1200] for span in q.gold_spans[:3])
        if q.answerable
        else "(no such clause: the lawyers found nothing on this point in the contract)"
    )
    prompt = JUDGE_PROMPT.format(question=q.question, gold=gold, answer=record["answer"][:2000])
    response = judge_llm.generate([{"role": "user", "content": prompt}], max_tokens=600)
    match = re.search(r"\{.*\}", response.content, re.DOTALL)
    verdict, reason = "unparseable", response.content[:200]
    if match:
        try:
            parsed = json.loads(match.group(0))
            if parsed.get("verdict") in ("correct", "partially_correct", "incorrect"):
                verdict, reason = parsed["verdict"], str(parsed.get("reason", ""))[:300]
        except json.JSONDecodeError:
            pass
    return record | {"verdict": verdict, "judge_reason": reason, "judge_model": JUDGE}


# --------------------------------------------------------------------------- report


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def is_correct(
    r: dict, lenient: bool = False, threshold: float = DEFAULT_CROSS_ENCODER_THRESHOLD
) -> bool | None:
    """None = not decidable yet (waiting for the judge)."""
    ok = {"correct", "partially_correct"} if lenient else {"correct"}
    if not answered_at(r, threshold):  # the user sees a refusal
        return not r["answerable"]
    return None if r["verdict"] is None else r["verdict"] in ok


def refused(r: dict, threshold: float = DEFAULT_CROSS_ENCODER_THRESHOLD) -> bool:
    return not answered_at(r, threshold)


def build_report(records: list[dict], total_planned: int) -> str:
    def rate(rows, pred) -> str:
        decided = [pred(r) for r in rows]
        decided = [d for d in decided if d is not None]
        if not decided:
            return "–"
        p, lo, hi = wilson(sum(decided), len(decided))
        return f"{p:.0%} ({lo:.0%}–{hi:.0%}, n={len(decided)})"

    t_star = DEFAULT_CROSS_ENCODER_THRESHOLD
    ans = [r for r in records if r["answerable"]]
    una = [r for r in records if not r["answerable"]]
    answered = [r for r in ans if not refused(r)]
    judged = sum(not needs_judge(r) for r in records)
    lines = [
        "# Generation evaluation: CUAD contracts",
        "",
        f"Progress: **{len(records)} of {total_planned}** questions answered, "
        f"{judged} fully scored. "
        "Groq's free plan allows ~100 requests/day per model, so the "
        "`Evaluate on CUAD contracts` workflow runs daily and resumes where it stopped.",
        "",
        f"Generator `{GENERATOR}` (Groq), judge `{JUDGE}` (Groq, a different model). "
        "Hybrid retrieval and cross-encoder grounding run over each contract's own chunks. "
        "Percentages show 95% Wilson confidence intervals. Generated by "
        "`python -m scripts.evaluate_cuad_generation`.",
        "",
        f"Headline numbers use the deployed grounding threshold ({t_star}, calibrated on "
        "held-out contracts: [grounding_calibration.md](grounding_calibration.md)). The "
        "threshold sweep below shows the same answers at other thresholds.",
        "",
        "## Clause present in the contract",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Correct answer (judge: correct) | {rate(ans, is_correct)} |",
        f"| Correct or partially correct | {rate(ans, lambda r: is_correct(r, True))} |",
        f"| Refused although the clause is present | {rate(ans, refused)} |",
        f"| ...of which the LLM itself declined | {rate(ans, lambda r: r['llm_refused'])} |",
        f"| Retrieval put the clause in the LLM's context | "
        f"{rate(ans, lambda r: r['evidence_in_context'])} |",
        f"| Answered, and a citation points at the clause | "
        f"{rate(answered, lambda r: r['citation_hit'])} |",
        "",
        "## Clause absent from the contract",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Refused or said there is no such clause | {rate(una, is_correct)} |",
        f"| Described a clause that is not there | "
        f"{rate(una, lambda r: None if is_correct(r) is None else not is_correct(r))} |",
        "",
        "## Threshold sweep (same answers, different grounding thresholds)",
        "",
        "| Threshold | Present: correct | Absent: correctly refused or denied |",
        "|---|---|---|",
        *[
            f"| {t:g}{' (deployed)' if t == t_star else ''} | "
            f"{rate(ans, lambda r, t=t: is_correct(r, threshold=t))} | "
            f"{rate(una, lambda r, t=t: is_correct(r, threshold=t))} |"
            for t in SWEEP
        ],
        "",
        "## Integrity",
        "",
        f"- Fabricated citations (citing a passage that was never retrieved): "
        f"**{sum(r['fabricated_citations'] for r in records)}** across {len(records)} answers",
        f"- Answers not produced by the generator model: "
        f"**{sum(r['model'] != GENERATOR for r in records)}**",
        "",
        "## By clause type (judge: correct; clause present / clause absent)",
        "",
        "| Clause | Present: correct | Absent: correct |",
        "|---|---|---|",
    ]
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    for cat in sorted(by_cat):
        rows = by_cat[cat]
        a = [r for r in rows if r["answerable"]]
        u = [r for r in rows if not r["answerable"]]

        def frac(rs) -> str:
            decided = [is_correct(r) for r in rs]
            decided = [d for d in decided if d is not None]
            return f"{sum(decided)}/{len(decided)}" if decided else "–"

        lines.append(f"| {cat} | {frac(a)} | {frac(u)} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main


def load_records() -> dict[str, dict]:
    if not RECORDS.exists():
        return {}
    return {
        (r := json.loads(line))["qid"]: r
        for line in RECORDS.read_text().splitlines()
        if line.strip()
    }


def save_records(records: dict[str, dict], order: list[str]) -> None:
    RECORDS.parent.mkdir(parents=True, exist_ok=True)
    RECORDS.write_text("".join(json.dumps(records[qid]) + "\n" for qid in order if qid in records))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--answerable", type=int, default=80)
    parser.add_argument("--unanswerable", type=int, default=70)
    parser.add_argument("--gen-budget", type=int, default=80, help="generator calls this run")
    parser.add_argument("--judge-budget", type=int, default=90, help="judge calls this run")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    contracts, questions = load_cuad(download_cuad(CACHE_DIR), 100)
    # Contracts 50-99 calibrate the grounding threshold
    # (scripts/calibrate_grounding_threshold.py); evaluate only on the other half.
    eval_ids = {c.contract_id for c in contracts[:50]}
    contract_by_id = {c.contract_id: c for c in contracts}
    questions = [q for q in questions if q.contract_id in eval_ids]
    sample = select_sample(questions, args.answerable, args.unanswerable)
    question_by_id = {q.qid: q for q in sample}
    order = [q.qid for q in sample]
    records = load_records()

    if not args.report_only:
        from src.llm.openai_compatible_llm import OpenAICompatibleLLM
        from src.llm.rate_limited import QuotaExhausted, RateLimitedLLM

        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise SystemExit("GROQ_API_KEY is not set")

        def groq(model: str, budget: int) -> RateLimitedLLM:
            inner = OpenAICompatibleLLM(
                model=model,
                base_url=GROQ_BASE_URL,
                api_key=key,
                extra_body={"reasoning_effort": "low"},
            )
            # Stay under the free plan's 200k tokens/day with headroom for the live demo.
            return RateLimitedLLM(inner, max_requests=budget, max_tokens_total=170_000)

        generator = groq(GENERATOR, args.gen_budget)
        judge = groq(JUDGE, args.judge_budget)

        # Judge pending answers first (cheap), then generate new ones.
        try:
            for qid in order:
                if qid in records and needs_judge(records[qid]):
                    records[qid] = judge_record(judge, records[qid], question_by_id[qid])
                    save_records(records, order)
        except QuotaExhausted as exc:
            print(f"Judge stopped for this run: {exc}")

        pipelines = None
        try:
            for qid in order:
                if qid in records:
                    continue
                q = question_by_id[qid]
                pipelines = pipelines or ContractPipelines(generator)
                record = answer_question(pipelines, contract_by_id[q.contract_id], q)
                records[qid] = record
                save_records(records, order)
                if needs_judge(record):
                    try:
                        records[qid] = judge_record(judge, record, q)
                        save_records(records, order)
                    except QuotaExhausted:
                        pass  # judged in a later run
                print(
                    f"[{len(records)}/{len(order)}] {qid}: "
                    f"llm_refused={record['llm_refused']} "
                    f"citation_valid={record['citation_valid']} "
                    f"conf={record['confidence']:.3f}"
                )
        except QuotaExhausted as exc:
            print(f"Generation stopped for this run: {exc}")

    ordered = [records[qid] for qid in order if qid in records]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cuad_generation.md").write_text(build_report(ordered, len(order)))
    print(f"{len(ordered)}/{len(order)} answered; report in {OUT_DIR}/cuad_generation.md")


if __name__ == "__main__":
    main()
