"""Evaluation metrics: unbiased pass@k, loop/code detectors, and Shapley decomposition."""
from __future__ import annotations

import math
import re
from collections import Counter

from rlvr_audit.grading import extract_single_final, grade_completion

CODE_RE = re.compile(
    r"(```python|```py|\bimport\s+(?:sympy|math|itertools|fractions|numpy)|\bdef\s+\w+\s*\(|print\()",
    re.I,
)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if k <= 0 or k > n:
        raise ValueError(f"k={k} must satisfy 1 <= k <= n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def is_loop(text: str, span: int = 20, repeats: int = 5) -> bool:
    """Return True iff any contiguous `span`-word window repeats more than `repeats` times."""
    toks = text.split()
    if len(toks) < span:
        return False
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(toks) - span + 1):
        key = tuple(toks[i : i + span])
        counts[key] += 1
        if counts[key] > repeats:
            return True
    return False


def has_code(text: str) -> bool:
    """Return True iff a completion contains Python code blocks or Python syntax markers."""
    return bool(CODE_RE.search(text))


def score_completions(rows: list[dict], texts_per_problem: list[list[str]], n_samples: int) -> dict:
    """Compute strict pass@1, pass@N, single_final@1, and 3-bucket (code / NL / loop) stats."""
    total = 0
    p1_sum = 0.0
    pk_sum = 0.0
    sf1_sum = 0.0
    n_loop = 0
    n_code = 0
    n_code_ok = 0
    n_nl_nl = 0
    n_nl_nl_ok = 0
    n_boxed = 0
    words_sum = 0

    for row, texts in zip(rows, texts_per_problem):
        gold = row["answer"]
        c_strict = 0
        c_sf = 0
        for txt in texts:
            ok_strict, pred_bx = grade_completion(txt, gold)
            if ok_strict:
                ok_sf = True
            else:
                cand = extract_single_final(txt)
                ok_sf = bool(cand and grade_completion(f"\\boxed{{{cand}}}", gold)[0])
            lp = is_loop(txt)
            cd = has_code(txt)

            total += 1
            if ok_strict:
                c_strict += 1
            if ok_sf:
                c_sf += 1
            if lp:
                n_loop += 1
            if pred_bx is not None and pred_bx.strip():
                n_boxed += 1
            if cd:
                n_code += 1
                if ok_strict:
                    n_code_ok += 1
            elif not lp:
                n_nl_nl += 1
                if ok_strict:
                    n_nl_nl_ok += 1
            words_sum += len(txt.split())

        p1_sum += pass_at_k(n_samples, c_strict, 1)
        pk_sum += pass_at_k(n_samples, c_strict, n_samples)
        sf1_sum += pass_at_k(n_samples, c_sf, 1)

    n_probs = max(1, len(rows))
    denom = max(1, total)
    return {
        "n_probs": len(rows),
        "n_samples": n_samples,
        "pass@1": round(p1_sum / n_probs, 4),
        f"pass@{n_samples}": round(pk_sum / n_probs, 4),
        "single_final@1": round(sf1_sum / n_probs, 4),
        "loop_rate": round(n_loop / denom, 4),
        "boxed_rate": round(n_boxed / denom, 4),
        "code_share": round(n_code / denom, 4),
        "code_acc": round(n_code_ok / max(1, n_code), 4),
        "nl_noloop_share": round(n_nl_nl / denom, 4),
        "nl_noloop_acc": round(n_nl_nl_ok / max(1, n_nl_nl), 4),
        "mean_words": round(words_sum / denom, 1),
    }


def oaxaca_blinder_shapley(
    p_code_0: float,
    acc_code_0: float,
    acc_nl_0: float,
    p_code_1: float,
    acc_code_1: float,
    acc_nl_1: float,
) -> dict[str, float]:
    """Exact symmetric Shapley decomposition of Delta P = P_1 - P_0 into mode-shift vs within-mode gains."""
    p0 = p_code_0 * acc_code_0 + (1.0 - p_code_0) * acc_nl_0
    p1 = p_code_1 * acc_code_1 + (1.0 - p_code_1) * acc_nl_1
    within_nl = 0.5 * ((1.0 - p_code_0) + (1.0 - p_code_1)) * (acc_nl_1 - acc_nl_0)
    mode_shift = 0.5 * ((acc_code_0 - acc_nl_0) + (acc_code_1 - acc_nl_1)) * (p_code_1 - p_code_0)
    within_code = 0.5 * (p_code_0 + p_code_1) * (acc_code_1 - acc_code_0)
    return {
        "delta_total": p1 - p0,
        "within_nl": within_nl,
        "mode_shift": mode_shift,
        "within_code": within_code,
    }
