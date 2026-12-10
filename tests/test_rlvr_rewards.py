"""Unit tests verifying GRPO reward definitions and exact zero-advantage invariants."""
from __future__ import annotations

import math

from rlvr_audit.rewards import make_reward_fn


def test_code_neutral_exact_zero_advantage_invariant():
    """Code rollouts must have A_i(code) == 0 identically within every mixed group."""
    rfn = make_reward_fn("boxed_codeneutral", group_size=8, seed=42)
    group = [
        "```python\nprint(42)\n```\n\\boxed{42}",
        "Let x = 2. Therefore \\boxed{4}.",
        "Still working without an answer...",
        "import sympy\nx = sympy.Symbol('x')",
        "By algebra, \\boxed{7}.",
        "def solve(): return 1",
        "No boxed output here.",
        "Incomplete derivation.",
    ]
    rewards = rfn(group)
    mean_r = sum(rewards) / len(rewards)

    # 2 of 5 non-code rollouts are boxed => group mean must equal 0.4
    assert math.isclose(mean_r, 0.4, abs_tol=1e-12)
    for code_idx in (0, 3, 5):
        assert math.isclose(rewards[code_idx] - mean_r, 0.0, abs_tol=1e-12)
    assert rewards[1] - mean_r > 0.0
    assert rewards[2] - mean_r < 0.0


def test_code_neutral_all_code_group():
    rfn = make_reward_fn("boxed_codeneutral", group_size=4, seed=0)
    rewards = rfn(["```python\nprint(1)\n```"] * 4)
    assert all(math.isclose(r, 0.5, abs_tol=1e-12) for r in rewards)


def test_boxed_nocode_penalizes_code():
    rfn = make_reward_fn("boxed_nocode", group_size=2, seed=0)
    rewards = rfn(["```python\nprint(4)\n```\n\\boxed{4}", "Answer: \\boxed{4}"])
    assert rewards == [0.0, 1.0]
