"""Unit tests verifying core RLVR deconfounding primitives and invariants.

Tests run cleanly on CPU without GPU or model downloads.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp_w1_matched_fullft as w1  # noqa: E402
import exp_w2_template_loops as w2  # noqa: E402


def test_code_neutral_exact_zero_advantage_invariant():
    """Verify A_i(code) == 0 identically for every mixed code/NL rollout group."""
    group_size = 8
    rfn = w1.make_reward_fn("boxed_codeneutral", group_size=group_size, seed=42)

    # Mixed group: 3 code rollouts (some boxed, some not) + 5 NL rollouts (2 boxed, 3 unboxed)
    group = [
        "```python\nprint(42)\n```\n\\boxed{42}",  # code
        "Let x = 2. Therefore \\boxed{4}.",        # NL boxed -> 1.0
        "Let us try again and again...",           # NL unboxed -> 0.0
        "import sympy\nx = sympy.Symbol('x')",     # code
        "By algebra, the answer is \\boxed{7}.",   # NL boxed -> 1.0
        "def solve(): return 1",                   # code
        "Still thinking without closing.",         # NL unboxed -> 0.0
        "No box here either.",                     # NL unboxed -> 0.0
    ]
    rewards = rfn(group)
    assert len(rewards) == group_size

    # Group mean MUST equal non-code mean (2 / 5 = 0.4)
    group_mean = sum(rewards) / len(rewards)
    assert math.isclose(group_mean, 0.4, abs_tol=1e-9)

    # Every code rollout MUST have exact zero advantage (R_i - R_bar == 0)
    for idx in (0, 3, 5):
        assert math.isclose(rewards[idx] - group_mean, 0.0, abs_tol=1e-12)

    # Non-code boxed vs unboxed retain strictly positive vs negative advantage
    assert rewards[1] - group_mean > 0.0
    assert rewards[2] - group_mean < 0.0


def test_code_neutral_all_code_group_zero_variance():
    """When all G rollouts use code, every rollout gets 0.5 => zero advantage."""
    rfn = w1.make_reward_fn("boxed_codeneutral", group_size=4, seed=0)
    group = ["```python\nprint(1)\n```"] * 4
    rewards = rfn(group)
    assert all(math.isclose(r, 0.5, abs_tol=1e-12) for r in rewards)


def test_loop_detector_positive_and_negative():
    """Detect >5 repeats of a 20-word span while accepting valid math prose."""
    valid_math = (
        "Let x be a positive integer. Then x^2 - 4x + 3 = (x - 1)(x - 3) = 0. "
        "So x = 1 or x = 3. Checking both roots gives the sum 1 + 3 = \\boxed{4}."
    )
    assert not w2.is_loop(valid_math)

    chunk = " ".join(f"word{i}" for i in range(22))
    looping = " ".join([chunk] * 7)
    assert w2.is_loop(looping)


def test_has_code_detector():
    """Identify Python snippets without false-triggering on pure LaTeX algebra."""
    assert w2.has_code("```python\nfor i in range(5): print(i)\n```")
    assert w2.has_code("import sympy as sp\nx = sp.Symbol('x')")
    assert w2.has_code("def f(x):\n    return x + 1")
    assert not w2.has_code("We compute $\\frac{1}{2} + \\frac{1}{3} = \\frac{5}{6}$, so \\boxed{\\frac{5}{6}}.")


def test_all_five_prompt_templates_render():
    """Ensure all 5 evaluation templates render cleanly and include the problem."""
    prob = "Find $x$ if $2x + 3 = 11$."
    for tmpl in ("none", "qwen-boxed", "qwen25-math-cot", "sober", "fs4"):
        rendered = w2.render_template(prob, tmpl)
        assert prob in rendered
        assert len(rendered) > len(prob)


def test_single_final_extractor_no_shopping():
    """Verify strict single-final extraction picks boxed first, then last conclusion line."""
    assert w2.extract_single_final("Step 1: 10. Step 2: \\boxed{42}.") == "42"
    assert w2.extract_single_final("Working through the equation, the final answer is 17.") == "17"
    assert w2.extract_single_final("Line 1: 3\nLine 2: 99.") == "99"
    assert w2.extract_single_final("") is None
