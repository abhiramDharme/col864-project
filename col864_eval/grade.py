"""Extract a boxed answer and test symbolic equivalence against the gold answer.

The comparison converts a small LaTeX subset (fractions, roots, pi) into sympy.
It does not depend on antlr. Answers that are matrices, intervals, or prose fall
through to a normalized string compare.
"""

from __future__ import annotations

import re

_BOXED = re.compile(r"\\boxed\s*\{")
_TEXT = re.compile(r"\\text\s*\{([^{}]*)\}")
_FRAC = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
_SQRT = re.compile(r"\\sqrt\{([^{}]+)\}")
_SPACE = re.compile(r"\s+")


def extract_boxed(text: str) -> str | None:
    """Return the contents of the last ``\\boxed{...}``, respecting nested braces."""
    matches = list(_BOXED.finditer(text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def _normalize(expr: str) -> str:
    s = expr.strip().strip("$").strip()
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = _TEXT.sub(r"\1", s)
    s = s.replace("\\%", "")
    s = _SPACE.sub("", s)
    return s


def _to_sympy_source(expr: str) -> str:
    s = _normalize(expr)
    for _ in range(8):
        updated = _FRAC.sub(r"((\1)/(\2))", s)
        updated = _SQRT.sub(r"sqrt(\1)", updated)
        if updated == s:
            break
        s = updated
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\", "")
    return s


def _sympy_equal(prediction: str, gold: str, timeout_s: float = 2.0) -> bool:
    """Symbolic check with a real-time limit. A hung simplify stalled an eval at one problem."""
    import signal

    from sympy import pi, simplify, sqrt, sympify

    def _handle(signum, frame):
        raise TimeoutError("sympy grade timed out")

    previous = signal.signal(signal.SIGALRM, _handle)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        pred = sympify(_to_sympy_source(prediction), locals={"pi": pi, "sqrt": sqrt})
        gold_expr = sympify(_to_sympy_source(gold), locals={"pi": pi, "sqrt": sqrt})
        return bool(simplify(pred - gold_expr) == 0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


def answers_equal(prediction: str | None, gold: str) -> bool:
    if prediction is None:
        return False
    pred_n = _normalize(prediction)
    gold_n = _normalize(gold)
    if not pred_n or not gold_n:
        return False
    if pred_n == gold_n:
        return True
    try:
        return _sympy_equal(prediction, gold)
    except Exception:
        return False


def grade_completion(completion: str, gold: str) -> tuple[bool, str | None]:
    pred = extract_boxed(completion)
    return answers_equal(pred, gold), pred
