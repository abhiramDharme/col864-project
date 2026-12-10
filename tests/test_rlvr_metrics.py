"""Unit tests for pass@k, loop/code detection, and Oaxaca-Blinder Shapley decomposition."""
from __future__ import annotations

import math

from rlvr_audit.metrics import has_code, is_loop, oaxaca_blinder_shapley, pass_at_k, score_completions


def test_pass_at_k_boundaries():
    assert pass_at_k(16, 0, 1) == 0.0
    assert pass_at_k(16, 16, 1) == 1.0
    assert math.isclose(pass_at_k(16, 4, 1), 0.25, abs_tol=1e-12)
    assert math.isclose(pass_at_k(4, 1, 2), 0.5, abs_tol=1e-12)


def test_loop_detector():
    valid = (
        "Let x^2 - 4x + 3 = (x - 1)(x - 3) = 0, so x = 1 or x = 3. "
        "Their sum is 1 + 3 = \\boxed{4}."
    )
    assert not is_loop(valid)

    span = " ".join(f"tok{i}" for i in range(22))
    assert is_loop(" ".join([span] * 7))


def test_code_detector():
    assert has_code("```python\nprint(2 + 2)\n```")
    assert has_code("import sympy as sp\nx = sp.Symbol('x')")
    assert has_code("def solve(n): return n * 2")
    assert not has_code(r"Compute $\frac{1}{2} + \frac{1}{3} = \boxed{\frac{5}{6}}$.")


def test_oaxaca_blinder_exact_additivity():
    dec = oaxaca_blinder_shapley(
        p_code_0=0.535,
        acc_code_0=0.489,
        acc_nl_0=0.308,
        p_code_1=0.643,
        acc_code_1=0.514,
        acc_nl_1=0.601,
    )
    reconstructed = dec["within_nl"] + dec["mode_shift"] + dec["within_code"]
    assert math.isclose(reconstructed, dec["delta_total"], abs_tol=1e-12)


def test_score_completions_three_buckets():
    rows = [{"unique_id": "p0", "answer": "4"}]
    texts = [[r"```python\nprint(4)\n```\n\boxed{4}", r"Thus \boxed{4}."]]
    metrics = score_completions(rows, texts, n_samples=2)
    assert metrics["pass@1"] == 1.0
    assert metrics["code_share"] == 0.5
    assert metrics["nl_noloop_share"] == 0.5
    assert metrics["loop_rate"] == 0.0
