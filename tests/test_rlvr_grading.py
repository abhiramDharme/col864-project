"""Unit tests for boxed/single-final extraction and SymPy equivalence grading."""
from __future__ import annotations

from rlvr_audit.grading import answers_equal, extract_boxed, extract_single_final, grade_completion


def test_extracts_last_nested_boxed():
    text = r"First try \boxed{1}, actually the answer is \boxed{\frac{3}{4}}."
    assert extract_boxed(text) == r"\frac{3}{4}"


def test_unclosed_boxed_returns_none():
    assert extract_boxed(r"Therefore \boxed{\frac{1}{2}") is None


def test_symbolic_equivalence():
    assert answers_equal(r"\frac{2}{4}", "0.5")
    assert answers_equal(r"\dfrac{6}{3}", "2")
    assert not answers_equal("3", "4")


def test_single_final_no_multi_candidate_shopping():
    assert extract_single_final(r"Try 10, then \boxed{42}.") == "42"
    assert extract_single_final("Hence, the final answer is 17.") == "17"
    assert extract_single_final("Step 1: 3\nStep 2: 99.") == "99"
    assert extract_single_final("") is None


def test_grade_completion_end_to_end():
    ok, pred = grade_completion(r"We get $x = \frac{1}{2}$, so \boxed{0.5}.", r"\frac{1}{2}")
    assert ok and pred == "0.5"
