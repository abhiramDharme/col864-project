"""CPU-only audit, 2026-10-21. No GPU needed.

1. Near-duplicate check between the GRPO train sets and all 500 MATH-500 problems
   (the pool builder only removed exact string matches).
2. Exact McNemar tests for gained vs collapsed problems at k=64.
3. How much of the frontier/collapse split is explainable by N=64 sampling noise.
4. "Wait" concentration: are the Base counts driven by a few looping completions?

Usage: python scripts/audit_leakage.py   (run from project/)
"""
import json, re, math
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

R = Path("results")


def load(p):
    return [json.loads(l) for l in open(p)]


def norm(s):
    s = s.lower()
    s = re.sub(r"\\[a-z]+", " ", s)          # drop latex commands
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.split()


def ngrams(toks, n):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


# ---------- 1. near-duplicates ----------
m500 = load("data/math500_test.jsonl")
train = [("edge", r) for r in load(R / "edge_train.jsonl")] + [("uniform", r) for r in load(R / "uniform_train.jsonl")]
test_tok = [(t["unique_id"], norm(t["problem"]), t["problem"], str(t["answer"]).strip()) for t in m500]
test_ng = [(uid, ngrams(tk, 8)) for uid, tk, _, _ in test_tok]
eval150 = {r["unique_id"] for r in load(R / "base.jsonl")}

hits = []
for arm, r in train:
    tk = norm(r["problem"])
    ng = ngrams(tk, 8)
    for (uid, tng), (_, ttk, traw, tans) in zip(test_ng, test_tok):
        if not ng or not tng:
            continue
        jac = len(ng & tng) / len(ng | tng)
        if jac >= 0.2:
            ratio = SequenceMatcher(None, " ".join(tk), " ".join(ttk)).ratio()
            hits.append((round(jac, 3), round(ratio, 3), arm, uid, uid in eval150,
                         str(r["answer"]).strip() == tans, r["problem"][:90], traw[:90]))
hits.sort(reverse=True)
print(f"== 1. Near-duplicates (8-gram Jaccard >= 0.2): {len(hits)} pairs")
for h in hits[:40]:
    print(h)

# ---------- 2. McNemar ----------
def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)

runs = {"base": "base.jsonl", "instruct": "instruct.jsonl", "edge": "grpo.jsonl", "uniform": "grpo_uniform.jsonl"}
C = {k: {r["unique_id"]: r["n_correct"] for r in load(R / v)} for k, v in runs.items()}
print("\n== 2. Exact McNemar on solved-at-k=64 (gained, lost, p)")
for a, b in [("base", "instruct"), ("base", "edge"), ("base", "uniform"), ("uniform", "edge")]:
    g = sum(1 for u in C[a] if C[a][u] == 0 and C[b][u] > 0)
    l = sum(1 for u in C[a] if C[a][u] > 0 and C[b][u] == 0)
    print(f"{a:>8} -> {b:<8} gained={g} lost={l} p={mcnemar_exact(g, l):.3f}")

# ---------- 3. sampling noise ----------
print("\n== 3. N=64 noise")
print("P(0/64 | p=1/64) =", round((1 - 1 / 64) ** 64, 3), " P(0/64 | p=2/64) =", round((1 - 2 / 64) ** 64, 3))
print("95% upper bound on p after 0/64 (rule of three) ~", round(3 / 64, 3))
for k in runs:
    low = sorted(u for u in C[k] if C[k][u] <= 2)
    print(f"{k}: problems with c<=2 -> {len(low)}")
boundary = sorted({u for k in runs for u in C[k] if C[k][u] <= 2})
print("Union of c<=2 problems across arms (candidates for N=1024 re-sampling):", len(boundary))
json.dump(boundary, open(R / "boundary_ids.json", "w"), indent=1)

# ---------- 4. Wait concentration ----------
print("\n== 4. 'Wait' concentration")
for k, v in runs.items():
    per = [s["text"].count("Wait") for r in load(R / v) for s in r["samples"]]
    nz = sorted([x for x in per if x], reverse=True)
    tot = sum(nz)
    top10 = sum(nz[:10])
    print(f"{k}: completions with Wait={len(nz)}, total={tot}, top-10 completions hold {top10} ({(top10 / tot * 100 if tot else 0):.0f}%)")
