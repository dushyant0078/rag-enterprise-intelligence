"""Regression tests for bugs found by the real-LLM generation evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest

pymupdf = pytest.importorskip("pymupdf")


def test_hr_handbook_pdf_keeps_every_sentence(tmp_path: Path, monkeypatch) -> None:
    """insert_text() used to run lines off the page, silently dropping the
    first-year parental-leave sentence from the extracted text."""
    from scripts import generate_sample_documents as gen

    monkeypatch.setattr(gen, "OUT", tmp_path)
    gen.make_hr_pdf()
    doc = pymupdf.open(tmp_path / "hr" / "employee_handbook_excerpt.pdf")
    text = " ".join(page.get_text() for page in doc).replace("\n", " ")
    for fact in (
        "26 weeks",
        "12 weeks of paid parental leave",
        "maximum carryover of 15",
        "Appendix C",
    ):
        assert fact in " ".join(text.split()), fact


def test_eval_key_fact_matching_ignores_typographic_hyphens_and_spaces() -> None:
    from scripts.evaluate_generation import contains_all

    answer = "Report\u202fF1 score and\u202fPR\u2011AUC (precision\u2011recall AUC)."
    assert contains_all(answer, [["f1"], ["pr-auc", "precision-recall"]])
    assert not contains_all("Report accuracy.", [["f1"]])
