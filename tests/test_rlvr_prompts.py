"""Unit tests for prompt templates and data stratification."""
from __future__ import annotations

from rlvr_audit.data import stratified_subset
from rlvr_audit.prompts import TEMPLATES, render_prompt, stop_tokens_for


def test_all_canonical_templates_render_problem():
    problem = "Solve $2x + 3 = 11$."
    for name in TEMPLATES:
        rendered = render_prompt(problem, name)
        assert problem in rendered
        assert len(rendered) > len(problem)


def test_boxed_braces_preserved_in_qwen_templates():
    rendered = render_prompt("What is 2+2?", "qwen-boxed")
    assert r"\boxed{}" in rendered


def test_stop_tokens():
    assert "\nProblem:" in stop_tokens_for("fs4")
    assert "<|eot_id|>" in stop_tokens_for("llama")
    assert "<end_of_turn>" in stop_tokens_for("gemma")


def test_stratified_subset_preserves_level_coverage():
    rows = [{"unique_id": f"id_{lv}_{i}", "level": lv, "problem": "p", "answer": "1"} for lv in range(1, 6) for i in range(20)]
    sub = stratified_subset(rows, n=25, seed=42)
    assert len(sub) == 25
    assert {r["level"] for r in sub} == {1, 2, 3, 4, 5}
