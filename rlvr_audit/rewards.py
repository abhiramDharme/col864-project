"""Reward functions for GRPO deconfounding experiments."""
from __future__ import annotations

import random
from typing import Callable

from rlvr_audit.grading import extract_boxed, grade_completion
from rlvr_audit.metrics import has_code, is_loop


def _has_nonempty_boxed(text: str) -> bool:
    bx = extract_boxed(text)
    return bx is not None and bool(bx.strip())


def make_reward_fn(reward_name: str, group_size: int = 8, seed: int = 42) -> Callable:
    """Build a TRL-compatible GRPO reward callable.

    Supported rewards:
      - gt: SymPy equivalence against gold answer on extracted \\boxed{} expression.
      - random: Independent Bernoulli(0.5) coin flip.
      - boxed_only: 1 iff completion contains a non-empty \\boxed{}.
      - boxed_nocode: 1 iff non-empty \\boxed{} and no Python code (imposes A(code) < 0).
      - noloop_eos: 1 iff non-looping termination without checking \\boxed{}.
      - boxed_codeneutral: Exact zero-advantage control; code rollouts receive the group's
        non-code mean so A_i(code) == 0 identically within every group of `group_size`.
    """
    rng = random.Random(seed + 777)

    def reward_fn(completions, answer=None, **kwargs) -> list[float]:
        texts = [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]
        golds = answer if answer is not None else kwargs.get("gold", [""] * len(texts))

        if reward_name == "gt":
            return [1.0 if grade_completion(t, str(g))[0] else 0.0 for t, g in zip(texts, golds)]
        if reward_name == "random":
            return [1.0 if rng.random() < 0.5 else 0.0 for _ in texts]
        if reward_name == "boxed_only":
            return [1.0 if _has_nonempty_boxed(t) else 0.0 for t in texts]
        if reward_name == "boxed_nocode":
            return [1.0 if (_has_nonempty_boxed(t) and not has_code(t)) else 0.0 for t in texts]
        if reward_name == "noloop_eos":
            return [1.0 if (not is_loop(t) and len(t.split()) < 750) else 0.0 for t in texts]
        if reward_name == "boxed_codeneutral":
            out = [0.0] * len(texts)
            for start in range(0, len(texts), group_size):
                grp = texts[start : start + group_size]
                nl_vals: list[float] = []
                is_c: list[bool] = []
                for t in grp:
                    cd = has_code(t)
                    is_c.append(cd)
                    if not cd:
                        nl_vals.append(1.0 if _has_nonempty_boxed(t) else 0.0)
                nl_mean = (sum(nl_vals) / len(nl_vals)) if nl_vals else 0.5
                nl_idx = 0
                for off, cd in enumerate(is_c):
                    if cd:
                        out[start + off] = nl_mean
                    else:
                        out[start + off] = nl_vals[nl_idx]
                        nl_idx += 1
            return out
        raise ValueError(f"Unknown reward_name: {reward_name!r}")

    return reward_fn
