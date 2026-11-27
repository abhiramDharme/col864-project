"""Amendment 2, R4 (results/prereg_gating_recipe.md): what does the 7B random-reward update do without a template?

Descriptive. MATH-500, `none` template, 64 samples; Base vs random150, with gt150 and format150 for comparison
(and the same statistics under the training template `shaotmpl`, for reference).
Per model: pass@1 (lenient), answer rate, boxed rate, truncation rate, mean tokens, code rate, mean per-problem
answer entropy (bits, over extracted answers; unanswered samples as one category), agreement with Base's majority
answer, and the change of the per-problem majority answer relative to Base (right->wrong, wrong->right,
wrong->other wrong). Writes results/random7b_none.json.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from col864_eval.grade import answers_equal  # noqa: E402
from template_sweep import lenient_pred  # noqa: E402

R = ROOT / "results"
MODELS = ["base", "random150", "format150", "gt150"]


def norm(a: str) -> str:
    return re.sub(r"\s+|\\left|\\right|\\!|\$", "", a).replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")


def load(fn: str) -> dict:
    out = {}
    for line in (R / fn).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        S = []
        for s in r["samples"]:
            t = s.get("text", "")
            p = s.get("pred") if s.get("pred") not in (None, "") else lenient_pred(t)
            c = bool(s["correct"]) if s.get("pred") not in (None, "") else (bool(p) and answers_equal(p, r["answer"]))
            key = "<CORRECT>" if c else (norm(p) if p else "<NONE>")
            S.append(dict(c=c, key=key, ans=bool(p), boxed="\\boxed" in t, cap=s.get("finish_reason") == "length",
                          tok=s.get("n_tokens") or 0, code="```python" in t))
        out[r["unique_id"]] = S
    return out


def majority(S):
    cnt = Counter(s["key"] for s in S if s["key"] != "<NONE>")
    if not cnt:
        return "<NONE>"
    top = cnt.most_common()
    if len(top) > 1 and top[0][1] == top[1][1] and "<CORRECT>" in (top[0][0], top[1][0]):
        return "<TIE>"  # ties with the correct answer count as wrong, as in sharpen_correct.py
    return top[0][0]


def entropy(S):
    cnt = Counter(s["key"] for s in S); n = len(S)
    return -sum(v / n * math.log2(v / n) for v in cnt.values())


def stats(d: dict, base: dict) -> dict:
    ids = sorted(set(d) & set(base))
    allS = [s for u in ids for s in d[u]]
    m = lambda xs: sum(xs) / len(xs)
    bmaj = {u: majority(base[u]) for u in ids}
    maj = {u: majority(d[u]) for u in ids}
    agree = m([m([s["key"] == bmaj[u] for s in d[u]]) for u in ids])
    trans = Counter()
    for u in ids:
        br, tr = bmaj[u] == "<CORRECT>", maj[u] == "<CORRECT>"
        if br and not tr:
            trans["right->wrong"] += 1
        elif not br and tr:
            trans["wrong->right"] += 1
        elif not br and not tr and maj[u] != bmaj[u]:
            trans["wrong->other wrong"] += 1
        elif maj[u] == bmaj[u]:
            trans["unchanged"] += 1
    return dict(n=len(ids), pass1=m([s["c"] for s in allS]), answer_rate=m([s["ans"] for s in allS]),
                boxed_rate=m([s["boxed"] for s in allS]), trunc_rate=m([s["cap"] for s in allS]),
                tokens=m([s["tok"] for s in allS]), code_rate=m([s["code"] for s in allS]),
                answer_entropy_bits=m([entropy(d[u]) for u in ids]), agree_with_base_majority=agree,
                majority_right=m([maj[u] == "<CORRECT>" for u in ids]), majority_change=dict(trans))


def main() -> None:
    res = {}
    for t in ["none", "shaotmpl"]:
        files = {"base": f"base7b_{t}_500.jsonl", **{m: f"shao7b_{m}_{t}_500.jsonl" for m in MODELS[1:]}}
        data = {m: load(f) for m, f in files.items()}
        res[t] = {m: stats(data[m], data["base"]) for m in MODELS}
        print(f"\n== template {t}")
        print(f"  {'model':10s} {'pass@1':>7s} {'ans':>6s} {'boxed':>6s} {'trunc':>6s} {'tokens':>7s} {'code':>6s} "
              f"{'H(ans)':>7s} {'agree':>6s} {'maj ok':>7s}  majority change vs Base")
        for m in MODELS:
            s = res[t][m]
            print(f"  {m:10s} {s['pass1']:7.3f} {s['answer_rate']:6.3f} {s['boxed_rate']:6.3f} {s['trunc_rate']:6.3f} "
                  f"{s['tokens']:7.0f} {s['code_rate']:6.3f} {s['answer_entropy_bits']:7.3f} "
                  f"{s['agree_with_base_majority']:6.3f} {s['majority_right']:7.3f}  {s['majority_change']}")
    (R / "random7b_none.json").write_text(json.dumps(res, indent=1) + "\n")
    print("saved results/random7b_none.json")


if __name__ == "__main__":
    main()
