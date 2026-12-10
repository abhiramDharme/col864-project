"""Canonical prompt templates and stop-token sets across evaluation protocols."""
from __future__ import annotations

FS4_PREFIX = (
    "Problem: Find the domain of the expression $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.\n"
    "Solution: The expressions inside each square root must be non-negative. Therefore, $x-2 \\ge 0$, so $x \\ge 2$, "
    "and $5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, so $5-x > 0$, which gives $x < 5$. "
    "Therefore, the domain of the expression is $\\boxed{[2,5)}$.\n\n"
    "Problem: If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12$, then find $\\det (\\mathbf{A} \\mathbf{B})$.\n"
    "Solution: We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}$.\n\n"
    "Problem: Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times "
    "must Terrell lift them in order to lift the same total weight?\n"
    "Solution: If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2 \\cdot 12 \\cdot 20 = 480$ pounds of weight. "
    "If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2 \\cdot 15 \\cdot n = 30n$ pounds of weight. "
    "Equating this to 480 pounds, we can solve for $n$: $30n = 480 \\Rightarrow n = \\boxed{16}$.\n\n"
    "Problem: If the system of equations $6x-4y=a$ and $6y-9x=b$ has a solution $(x, y)$ where $x$ and $y$ are both nonzero, "
    "find $\\frac{a}{b}$, assuming $b$ is nonzero.\n"
    "Solution: If we multiply the first equation by $-\\frac{3}{2}$, we obtain $6y-9x=-\\frac{3}{2}a$. "
    "Since we also know that $6y-9x=b$, we have $-\\frac{3}{2}a=b \\Rightarrow \\frac{a}{b}=\\boxed{-\\frac{2}{3}}$.\n\n"
)

TEMPLATES: dict[str, str] = {
    "none": "{problem}\n",
    "qwen-boxed": (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n{problem}\n"
        "Please reason step by step, and put your final answer within \\boxed{{}}."
        "<|im_end|>\n<|im_start|>assistant\n"
    ),
    "qwen25-math-cot": (
        "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
        "<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n"
    ),
    "sober": (
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n{problem}\n"
        "Please reason step by step, and put your final answer within \\boxed{{}}."
        "<|im_end|>\n<|im_start|>assistant\n"
    ),
    "fs4": FS4_PREFIX + "Problem: {problem}\nSolution:",
}


def render_prompt(problem: str, template: str = "qwen-boxed", tokenizer=None) -> str:
    """Render a math problem into one of the canonical templates or a tokenizer chat template."""
    if template == "chat" and tokenizer is not None:
        msg = [
            {
                "role": "user",
                "content": f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            }
        ]
        return tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    if template == "fs4":
        return f"{FS4_PREFIX}Problem: {problem}\nSolution:"
    if template not in TEMPLATES:
        known = ", ".join(sorted(TEMPLATES))
        raise ValueError(f"Unknown template {template!r}; expected one of: {known}")
    return TEMPLATES[template].format(problem=problem)


def stop_tokens_for(template_or_family: str) -> list[str]:
    """Return appropriate generation stop sequences for a template or model family."""
    if template_or_family == "fs4":
        return ["\nProblem:", "\n\nProblem:", "<|im_end|>", "<|endoftext|>"]
    if template_or_family == "llama":
        return ["<|eot_id|>", "<|end_of_text|>"]
    if template_or_family == "gemma":
        return ["<end_of_turn>", "<eos>"]
    return ["<|im_end|>", "<|endoftext|>"]
