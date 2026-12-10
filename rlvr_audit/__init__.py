"""rlvr_audit: Behavioral, distributional, and mechanistic evaluation toolkit for RLVR."""

from rlvr_audit.data import load_jsonl, load_math500, stratified_subset
from rlvr_audit.grading import answers_equal, extract_boxed, extract_single_final, grade_completion
from rlvr_audit.metrics import (
    has_code,
    is_loop,
    oaxaca_blinder_shapley,
    pass_at_k,
    score_completions,
)
from rlvr_audit.prompts import TEMPLATES, render_prompt, stop_tokens_for
from rlvr_audit.rewards import make_reward_fn

__all__ = [
    "TEMPLATES",
    "answers_equal",
    "extract_boxed",
    "extract_single_final",
    "grade_completion",
    "has_code",
    "is_loop",
    "load_jsonl",
    "load_math500",
    "make_reward_fn",
    "oaxaca_blinder_shapley",
    "pass_at_k",
    "render_prompt",
    "score_completions",
    "stop_tokens_for",
    "stratified_subset",
]
