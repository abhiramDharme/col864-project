"""Answer extraction (strict \\boxed{} and single-final) and symbolic SymPy grading."""
from __future__ import annotations

import re
import signal

_BOXED = re.compile(r"\\boxed\s*\{")
_TEXT = re.compile(r"\\text\s*\{([^{}]*)\}")
_FRAC = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
_SQRT = re.compile(r"\\sqrt\{([^{}]+)\}")
_SPACE = re.compile(r"\s+")

_SINGLE_FINAL_RULES = (
    (600, re.compile(r"(?:final answer|the answer|answer)\s*(?:is|=|:)\s*\$?([^\n.$]{1,80})\$?", re.I)),
    (600, re.compile(r"(?:therefore|thus|hence|so),?[^\n.]{0,60}?\bis\s+\$?([^\n.$]{1,80})\$?[\.\s]*$", re.I)),
    (250, re.compile(r"\*\*([^\n*]{1,60})\*\*")),
    (250, re.compile(r"\$\$([^$]{1,80})\$\$")),
    (250, re.compile(r"\$([^$\n]{1,60})\$")),
)
_TAIL_NUMBER = re.compile(r"(-?\d+(?:/\d+|\.\d+)?)[\.\s]*$")


def extract_boxed(text: str) -> str | None:
    """Return the contents of the last \\boxed{...}, respecting nested braces."""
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


def extract_single_final(text: str) -> str | None:
    """Extract at most one final-answer candidate without multi-candidate shopping."""
    if not text:
        return None
    boxed = extract_boxed(text)
    if boxed is not None and boxed.strip():
        return boxed.strip()
    stripped = text.strip()
    if not stripped:
        return None
    for window, pat in _SINGLE_FINAL_RULES:
        matches = list(pat.finditer(stripped[-window:]))
        if matches:
            cand = matches[-1].group(1).strip().strip("$*").rstrip(".,;:)")
            if "=" in cand:
                cand = cand.split("=")[-1].strip().strip("$*").rstrip(".,;:)")
            if cand:
                return cand
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip() and not ln.strip().startswith("```")]
    if lines:
        m = _TAIL_NUMBER.search(lines[-1])
        if m:
            return m.group(1).strip()
    return None


def _normalize(expr: str) -> str:
    s = expr.strip().strip("$").strip()
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = _TEXT.sub(r"\1", s)
    s = s.replace("\\%", "")
    return _SPACE.sub("", s)


def _to_sympy_source(expr: str) -> str:
    s = _normalize(expr)
    for _ in range(8):
        updated = _FRAC.sub(r"((\1)/(\2))", s)
        updated = _SQRT.sub(r"sqrt(\1)", updated)
        if updated == s:
            break
        s = updated
    return s.replace("\\pi", "pi").replace("\\infty", "oo").replace("{", "").replace("}", "").replace("\\", "")


def _sympy_equal(prediction: str, gold: str, timeout_s: float = 2.0) -> bool:
    from sympy import pi, simplify, sqrt, sympify

    def _on_timeout(signum, frame):
        raise TimeoutError("sympy simplification timed out")

    prev = signal.signal(signal.SIGALRM, _on_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        p_expr = sympify(_to_sympy_source(prediction), locals={"pi": pi, "sqrt": sqrt})
        g_expr = sympify(_to_sympy_source(gold), locals={"pi": pi, "sqrt": sqrt})
        return bool(simplify(p_expr - g_expr) == 0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev)


def answers_equal(prediction: str | None, gold: str) -> bool:
    """Check normalized string equality, falling back to timeout-bounded SymPy equivalence."""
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
    """Extract the final \\boxed{} expression and grade it against gold."""
    pred = extract_boxed(completion)
    return answers_equal(pred, gold), pred
