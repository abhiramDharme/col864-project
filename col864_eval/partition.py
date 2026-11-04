"""Problem regimes from the proposal.

S_shared, S_edge, and S_frontier are allowed to overlap. Edge-of-competence is
defined on the base success rate, which is what the GRPO curriculum filters on.
"""

from __future__ import annotations

REFLECTION_MARKERS = (
    "Wait",
    "Let's check",
    "Let us check",
    "Alternatively",
    "mistake",
    "re-evaluate",
    "reevaluate",
)


def label_problem(c_base: int, c_rl: int, n: int, edge_low: float = 0.10, edge_high: float = 0.40) -> dict[str, bool]:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    p_base = c_base / n
    return {
        "shared": c_base > 0 and c_rl > 0,
        "edge": edge_low <= p_base <= edge_high,
        "frontier": c_base == 0 and c_rl > 0,
    }


def count_reflection_markers(text: str) -> dict[str, int]:
    lower = text.lower()
    counts = {}
    for marker in REFLECTION_MARKERS:
        counts[marker] = lower.count(marker.lower())
    counts["any"] = int(any(counts.values()))
    return counts
