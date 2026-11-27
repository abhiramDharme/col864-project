"""Prompt templates.

``qwen-boxed`` is the zero-shot template Yue et al. use for base and SimpleRL-Zoo
models (LeapLabTHU/limit-of-RLVR). ``qwen25-math-cot`` is the official Qwen2.5-Math
Instruct CoT template. The base model has no chat training, so the default for
this project is ``qwen-boxed``, applied identically to both checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path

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

# Hochlehnert et al. ("A Sober Look", bethgelab/sober-reasoning lighteval_tasks.py MATH_QUERY_TEMPLATE, verbatim).
# Their code applies the chat template without a system prompt, so Qwen2.5-Math's tokenizer prepends its
# default system prompt (Shao et al. v2, Appendix I, footnote 6). Verified against the 1.5B and 7B tokenizers.
SOBER_QUERY = (
    "Solve the following math problem efficiently and clearly.  The last line of your response should be of the "
    "following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) "
    "where ANSWER is just the final number or expression that solves the problem. Think step by step before "
    "answering.\n\n{problem}"
)
SOBER = (
    "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>user\n" + SOBER_QUERY + "<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# Raw problem text, no template (Wu et al.'s "w/o Template": default model.generate on the original question).
NONE = "{problem}"

# Second model family (prereg_gating_recipe.md, Amendment 3): OLMo-2-0425-1B base.
# The base tokenizer has no chat template and adds no BOS; OLMo-2-Instruct's template is
# "{bos}<|system|>\n...\n<|user|>\n...\n<|assistant|>\n", where the tags are plain text (5 tokens each).
# Every OLMo template starts with the BOS/document separator <|endoftext|>, as in that template.
OLMO_BOS = "<|endoftext|>"
INSTR_BOXED = "Please reason step by step, and put your final answer within \\boxed{{}}."
# Training template: OLMo's own tags, mirroring qwen-boxed (system turn + boxed instruction in the user turn).
OLMO_NATIVE = (OLMO_BOS + "<|system|>\nYou are a helpful assistant.\n<|user|>\n{problem}\n" + INSTR_BOXED
               + "\n<|assistant|>\n")
# The same words without tags (= the S+I, no-markers combination of the C3 ablation).
OLMO_RAW = OLMO_BOS + "You are a helpful assistant.\n\n{problem}\n" + INSTR_BOXED + "\n"
OLMO_NONE = OLMO_BOS + "{problem}"
OLMO_STOP = ["<|user|>", "<|system|>"]  # a new chat turn (the tags are plain text, not special tokens)

TEMPLATES = {
    "qwen-boxed": QWEN_BOXED,
    "qwen25-math-cot": QWEN25_MATH_COT,
    "sober": SOBER,
    "none": NONE,
    "olmo-native": OLMO_NATIVE,
    "olmo-raw": OLMO_RAW,
    "olmo-none": OLMO_NONE,
}

# Qwen2.5-Math evaluation repo, prompt_type "cot" ("Question: {input}\nAnswer: ", splitter "\n\n\n") with
# the first 4 of examples["math"] (data/qwen25math_fewshot_math.json, extracted verbatim from examples.py).
FEWSHOT_FILE = Path(__file__).resolve().parents[1] / "data" / "qwen25math_fewshot_math.json"
FEWSHOT_SHOTS = 4
FEWSHOT_STOP = ["\n\nQuestion:"]


def _fewshot(problem: str) -> str:
    demos = json.loads(FEWSHOT_FILE.read_text())[:FEWSHOT_SHOTS]
    demo = "\n\n\n".join("Question: " + q + "\nAnswer: " + a for q, a in demos)
    return demo + "\n\n\n" + "Question: " + problem + "\nAnswer: "


def render_prompt(problem: str, template: str = "qwen-boxed") -> str:
    if template == "qwen-fewshot4":
        return _fewshot(problem)
    if template == "olmo-fewshot4":
        return OLMO_BOS + _fewshot(problem)
    try:
        pattern = TEMPLATES[template]
    except KeyError as exc:
        known = ", ".join(sorted(TEMPLATES))
        raise ValueError(f"unknown template {template!r}; expected one of: {known}") from exc
    return pattern.format(problem=problem)
