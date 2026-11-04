"""Prompt templates.

``qwen-boxed`` is the zero-shot template Yue et al. use for base and SimpleRL-Zoo
models (LeapLabTHU/limit-of-RLVR). ``qwen25-math-cot`` is the official Qwen2.5-Math
Instruct CoT template. The base model has no chat training, so the default for
this project is ``qwen-boxed``, applied identically to both checkpoints.
"""

from __future__ import annotations

QWEN_BOXED = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n{problem}\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}."
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)

QWEN25_MATH_COT = (
    "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>user\n{problem}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

TEMPLATES = {
    "qwen-boxed": QWEN_BOXED,
    "qwen25-math-cot": QWEN25_MATH_COT,
}


def render_prompt(problem: str, template: str = "qwen-boxed") -> str:
    try:
        pattern = TEMPLATES[template]
    except KeyError as exc:
        known = ", ".join(sorted(TEMPLATES))
        raise ValueError(f"unknown template {template!r}; expected one of: {known}") from exc
    return pattern.format(problem=problem)
