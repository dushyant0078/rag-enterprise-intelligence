"""CUAD (Contract Understanding Atticus Dataset) as a RAG benchmark.

CUAD v1 (Hendrycks et al., 2021; CC BY 4.0) is 510 real commercial contracts
filed with the SEC. For 41 clause types, lawyers marked the exact spans where
each clause appears, or recorded that the contract has no such clause. That
gives this project what its earlier evaluations lacked:

* real enterprise documents (contracts), not science/medical/argument text;
* hundreds of questions with human labels, not ten hand-written ones;
* genuinely *unanswerable* questions (the clause is absent), so refusal
  behaviour is measured at scale.

CUAD's own questions are templates ("Highlight the parts (if any) of this
contract related to ..."), so each clause type used here gets a
natural-language question of the kind a user would ask. Contracts and
questions are sampled with a fixed seed, so every run sees the same set.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.chunking.registry import get_chunker
from src.parsing.schemas import PageContent, ParsedDocument

CUAD_REPO = "theatticusproject/cuad"
CUAD_FILE = "CUAD_v1/CUAD_v1.json"

# Clause types chosen for questions with a checkable answer and a healthy mix of
# present/absent labels across the corpus.
QUESTIONS: dict[str, str] = {
    "Governing Law": "Which state's or country's law governs this contract?",
    "Expiration Date": "When does this contract expire, or how long is its initial term?",
    "Renewal Term": "Does this contract renew automatically, and if so for how long?",
    "Notice Period To Terminate Renewal": (
        "How much notice must a party give to prevent the contract from renewing?"
    ),
    "Termination For Convenience": (
        "Can a party terminate this contract for convenience, without cause?"
    ),
    "Cap On Liability": "Is either party's liability capped or limited, and how?",
    "Non-Compete": "Does this contract restrict a party from competing?",
    "Audit Rights": "Does a party have the right to audit the other party's books or records?",
    "Insurance": "What insurance is a party required to maintain under this contract?",
    "Anti-Assignment": "Can a party assign this contract without the other party's consent?",
}


@dataclass
class CuadContract:
    contract_id: str
    title: str
    text: str


@dataclass
class CuadQuestion:
    qid: str
    contract_id: str
    category: str
    question: str
    gold_spans: list[str] = field(default_factory=list)  # empty = clause absent

    @property
    def answerable(self) -> bool:
        return bool(self.gold_spans)


def download_cuad(cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(CUAD_REPO, CUAD_FILE, repo_type="dataset", cache_dir=str(cache_dir))
    )


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]


def load_cuad(
    path: Path,
    n_contracts: int,
    *,
    max_chars: int = 60_000,
    seed: int = 13,
) -> tuple[list[CuadContract], list[CuadQuestion]]:
    """Sample `n_contracts` contracts (at most `max_chars` long, to bound CPU
    embedding time) and return them with one question per clause type in
    QUESTIONS."""
    data = json.loads(path.read_text())["data"]
    eligible = [d for d in data if len(d["paragraphs"][0]["context"]) <= max_chars]
    random.Random(seed).shuffle(eligible)

    contracts: list[CuadContract] = []
    questions: list[CuadQuestion] = []
    for doc in eligible[:n_contracts]:
        paragraph = doc["paragraphs"][0]
        contract_id = _slug(doc["title"])
        contracts.append(CuadContract(contract_id, doc["title"], paragraph["context"]))
        by_category = {q["id"].split("__")[-1]: q for q in paragraph["qas"]}
        for category, question in QUESTIONS.items():
            qa = by_category[category]
            spans = [] if qa["is_impossible"] else [a["text"] for a in qa["answers"]]
            questions.append(
                CuadQuestion(
                    qid=f"{contract_id}__{_slug(category)}",
                    contract_id=contract_id,
                    category=category,
                    question=question,
                    gold_spans=[s for s in spans if s.strip()],
                )
            )
    return contracts, questions


def chunk_contract(contract: CuadContract, strategy: str = "hybrid"):
    """Chunk a contract with the project's own chunker, exactly as ingestion would."""
    doc = ParsedDocument(
        source_path=f"cuad/{contract.contract_id}.txt",
        format="txt",
        pages=[PageContent(page_number=1, text=contract.text)],
        full_text=contract.text,
        page_count=1,
    )
    return get_chunker(strategy).chunk(doc, contract.contract_id)


_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def chunk_contains_evidence(chunk_text: str, gold_spans: list[str], window: int = 10) -> bool:
    """True if the chunk contains a contiguous run of `window` words from any
    gold span (or the whole span, when it is shorter than that). Chunk
    boundaries may cut a long clause, so requiring the whole clause would
    count a chunk holding most of it as a miss."""
    haystack = _norm(chunk_text)
    for span in gold_spans:
        words = _norm(span).split()
        if not words:
            continue
        if len(words) <= window:
            if " ".join(words) in haystack:
                return True
            continue
        for start in range(0, len(words) - window + 1):
            if " ".join(words[start : start + window]) in haystack:
                return True
    return False
