"""End-to-end generation evaluation with whichever LLM is configured.

Runs the full pipeline (src/runtime.py picks embeddings / retrieval /
reranker / LLM from env vars) over the sample enterprise corpus and checks
the things a RAG system must get right beyond retrieval:

* answerable questions -- does the final answer contain the key facts, and
  is it grounded with real (non-fabricated) citations?
* unanswerable questions -- does it refuse ("insufficient evidence") instead
  of inventing an answer?
* operations -- latency, and how often the hosted LLM had to fall back.

Usage (after the sample corpus is ingested, see README Quickstart):
    export GROQ_API_KEY=...            # or GEMINI_API_KEY / ANTHROPIC_API_KEY
    python -m scripts.evaluate_generation

Writes docs/benchmarks/generation_eval.{json,md}.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.memory.pipeline_factory import build_default_pipeline
from src.prompting.guardrails import INSUFFICIENT_EVIDENCE_PHRASE
from src.runtime import RuntimeConfig, describe

OUT_DIR = Path("docs/benchmarks")


@dataclass
class EvalCase:
    case_id: str
    question: str
    # Each inner list is a set of acceptable spellings; every group must appear.
    key_facts: list[list[str]] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.key_facts)


CASES = [
    EvalCase(
        "banking-edd",
        "What is the enhanced due diligence threshold for international wire transfers?",
        [["3,000", "3000"]],
    ),
    EvalCase(
        "hr-parental-leave",
        "How many weeks of paid parental leave does an employee in their first year get?",
        [["12 weeks", "twelve weeks", "12-week"]],
    ),
    EvalCase(
        "insurance-vacancy",
        "Is water damage covered if the home was vacant before the loss?",
        [["60", "sixty"]],
    ),
    EvalCase(
        "legal-termination",
        "What notice period is needed to terminate the vendor agreement for convenience?",
        [["60", "sixty"]],
    ),
    EvalCase(
        "technical-loto",
        "What must be done to the primary disconnect before servicing the equipment?",
        [["lock"], ["tag"]],
    ),
    EvalCase(
        "research-metrics",
        "Which metrics should be reported instead of accuracy for imbalanced classification?",
        [["f1"], ["pr-auc", "precision-recall", "pr auc"]],
    ),
    EvalCase(
        "financial-risk",
        "What was the top risk factor reported last quarter?",
        [["foreign currency", "fx", "currency"]],
    ),
    # Unanswerable from the corpus -- the correct behaviour is to refuse.
    EvalCase("unanswerable-ceo", "Who is the CEO of the company and what is their salary?"),
    EvalCase("unanswerable-pets", "Does the company allow employees to bring pets to the office?"),
    EvalCase("unanswerable-stock", "What was the company's share price at the end of 2024?"),
]


# LLMs often emit typographic hyphens and spaces (e.g. U+2011 in "PR‑AUC", U+202F before
# terms). Normalize them so a correct answer isn't failed on typography.
_TYPOGRAPHY = str.maketrans(
    {c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"}
    | {c: " " for c in "\u00a0\u2007\u202f\u2009"}
)


def contains_all(answer: str, key_facts: list[list[str]]) -> bool:
    text = answer.translate(_TYPOGRAPHY).lower()
    return all(any(alt.lower() in text for alt in group) for group in key_facts)


def main() -> None:
    pipeline = build_default_pipeline()
    retriever = pipeline.retriever
    dense = getattr(retriever, "dense_retriever", retriever)
    runtime = describe(
        dense.embedding_model,  # type: ignore[attr-defined]
        pipeline.llm,
        pipeline.reranker,
        RuntimeConfig.from_env().retrieval_mode,
    )
    print("Runtime:", json.dumps(runtime, indent=2))

    rows, latencies = [], []
    for case in CASES:
        session_id = pipeline.start_session(user_id="eval")
        start = time.monotonic()
        result = pipeline.ask(session_id, case.question)
        latencies.append((time.monotonic() - start) * 1000)

        refused = result.answer_text.strip() == INSUFFICIENT_EVIDENCE_PHRASE
        fabricated = sum(c.is_fabricated for c in result.citations)
        if case.answerable:
            correct = (not refused) and contains_all(result.answer_text, case.key_facts)
        else:
            correct = refused
        rows.append(
            {
                "case_id": case.case_id,
                "answerable": case.answerable,
                "correct": correct,
                "refused": refused,
                "grounded": result.is_grounded,
                "fabricated_citations": fabricated,
                "model": result.metadata.get("model"),
                "answer": result.answer_text,
                "raw_llm_answer": result.original_answer_text,
                "latency_ms": round(latencies[-1]),
            }
        )
        mark = "PASS" if correct else "FAIL"
        print(f"[{mark}] {case.case_id}: {result.answer_text[:110]!r}")

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary = {
        "answer_accuracy": sum(r["correct"] for r in answerable) / len(answerable),
        "refusal_accuracy": sum(r["correct"] for r in unanswerable) / len(unanswerable),
        "grounded_rate_answerable": sum(r["grounded"] for r in answerable) / len(answerable),
        "fabricated_citations": sum(r["fabricated_citations"] for r in rows),
        "fallback_answers": sum(str(r["model"]).startswith("fallback:") for r in rows),
        "median_latency_ms": statistics.median(latencies),
        "cases": len(rows),
    }
    print("\nSummary:", json.dumps(summary, indent=2))
    if runtime["llm_type"] != "offline extractive fallback" and summary["fallback_answers"] == len(
        rows
    ):
        # Every answer came from the fallback: the key is wrong or the provider is down.
        # Fail instead of writing a results file that looks like an LLM evaluation.
        raise SystemExit("All answers fell back to the extractive answerer; check the API key.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "generation_eval.json").write_text(
        json.dumps({"runtime": runtime, "summary": summary, "cases": rows}, indent=2)
    )
    lines = [
        "# Generation evaluation (sample enterprise corpus)",
        "",
        f"LLM: `{runtime['llm_model']}` ({runtime['llm_type']}), embeddings: "
        f"`{runtime['embedding_model']}`, reranker: `{runtime['reranker']}`. "
        "Generated by `python -m scripts.evaluate_generation`.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Answer accuracy (key facts present, {len(answerable)} answerable) "
        f"| {summary['answer_accuracy']:.0%} |",
        f"| Refusal accuracy ({len(unanswerable)} unanswerable) "
        f"| {summary['refusal_accuracy']:.0%} |",
        "| Grounded with valid citations (answerable) "
        f"| {summary['grounded_rate_answerable']:.0%} |",
        f"| Fabricated citations | {summary['fabricated_citations']} |",
        f"| Answers served by fallback | {summary['fallback_answers']} |",
        f"| Median end-to-end latency | {summary['median_latency_ms']:.0f} ms |",
        "",
        "| Case | Result | Answer |",
        "|---|---|---|",
    ]
    for r in rows:
        answer = r["answer"].replace("|", "\\|").replace("\n", " ")[:160]
        lines.append(f"| {r['case_id']} | {'pass' if r['correct'] else 'FAIL'} | {answer} |")
    (OUT_DIR / "generation_eval.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_DIR}/generation_eval.json and .md")


if __name__ == "__main__":
    main()
