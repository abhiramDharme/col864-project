"""Unbiased pass@k estimator (Chen et al., Codex, 2021)."""

from __future__ import annotations


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of pass@k from ``n`` samples with ``c`` correct.

    ``1 - C(n - c, k) / C(n, k)``, computed as a product so it stays accurate
    when the binomial coefficients themselves overflow float64.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k <= 0 or k > n:
        raise ValueError(f"k must be in 1..n, got k={k}, n={n}")
    if c < 0 or c > n:
        raise ValueError(f"c must be in 0..n, got c={c}, n={n}")
    if n - c < k:
        return 1.0
    fail = 1.0
    for i in range(k):
        fail *= (n - c - i) / (n - i)
    return 1.0 - fail


def pass_at_k_curve(correct_counts: list[int], n: int, ks: list[int]) -> dict[int, float]:
    """Mean unbiased pass@k over problems. Each entry is the correct-count for one problem."""
    if not correct_counts:
        raise ValueError("correct_counts is empty")
    return {k: sum(pass_at_k(n, c, k) for c in correct_counts) / len(correct_counts) for k in ks}
