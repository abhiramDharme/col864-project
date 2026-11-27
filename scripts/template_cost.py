"""Amendment 2, R3 (results/prereg_gating_recipe.md): does RL recover what the template cost Base?

Split-half: Base's 64 samples per problem -> A (0-31) and B (32-63), so the cost and the gain do not share
Base's sampling noise.
1.5B: g_i = p_trained,train(i) - p^B_base,train(i);  c_i = p_base,none(i) - p^A_base,train(i)
7B:   s_i = [p_ckpt,shaot - p^B_base,shaot] - [p_ckpt,none - p^B_base,none];  c_i = p^A_base,none - p^A_base,shaot
H1: Spearman(g or s, c) > 0, bootstrap CI over problems excluding 0.
H2 (1.5B): coefficient of p_base,none in OLS g ~ p_base,none + p^A_base,train exceeds that of p_base,fs4 in the
same regression with fs4 in place of none (paired bootstrap).
Lenient grading as in template_sweep.py. Writes results/template_cost.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from col864_eval.grade import answers_equal  # noqa: E402
from template_sweep import lenient_pred  # noqa: E402

R = ROOT / "results"
REPS = 2000


def load(fn: str) -> dict:
    out = {}
    for line in (R / fn).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cs = []
        for s in r["samples"]:
            if s.get("pred") not in (None, ""):
                cs.append(bool(s["correct"]))
            else:
                p = lenient_pred(s.get("text", ""))
                cs.append(bool(p) and answers_equal(p, r["answer"]))
        out[r["unique_id"]] = np.array(cs, dtype=float)
    return out


def rankdata(x):
    """Average ranks for ties (as scipy.stats.rankdata)."""
    x = np.asarray(x); order = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / cnt)[inv]


def spearman(x, y):
    a, b = rankdata(x), rankdata(y)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def boot(fn, n, seed=0):
    rng = np.random.default_rng(seed)
    est = fn(np.arange(n))
    bs = np.sort([fn(rng.integers(0, n, n)) for _ in range(REPS)])
    return est, float(bs[int(0.025 * REPS)]), float(bs[int(0.975 * REPS)])


def ols_coef(y, X):
    X = np.column_stack([np.ones(len(y)), *X])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def bins(c, g, k=5):
    edges = np.quantile(c, np.linspace(0, 1, k + 1))
    idx = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, k - 1)
    return [{"c_lo": float(edges[j]), "c_hi": float(edges[j + 1]), "n": int((idx == j).sum()),
             "mean_c": float(c[idx == j].mean()), "mean_g": float(g[idx == j].mean())} for j in range(k)]


def main() -> None:
    res = {"1p5b": {}, "7b": {}}
    # ---------------- 1.5B ----------------
    B15 = {"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
           "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"}
    base = {t: load(f) for t, f in B15.items()}
    groups = {
        "true reward, qwen-boxed trained (s0,s2)": ("ours", ["grpo_edge_v2_s0_pragya_150_full.jsonl",
                                                             "grpo_edge_v2_s2_pragya_150_full.jsonl"]),
        "true reward, Shao-template trained (s17,s18)": ("shaotmpl", ["grpo_edge_v2_s17_shaot_pragya_shaotmpl_150.jsonl",
                                                                     "grpo_edge_v2_s18_shaot_pragya_shaotmpl_150.jsonl"]),
        "true reward, mixed-template trained (s17-20), ours": ("ours", [f"grpo_edge_v2_s{s}_mixed_pragya_150.jsonl"
                                                                       for s in (17, 18, 19, 20)]),
    }
    print("== 1.5B (150 problems)")
    for gname, (tt, files) in groups.items():
        runs = [load(f) for f in files]
        ids = sorted(set(base[tt]) & set.intersection(*[set(r) for r in runs]))
        n = len(ids)
        pt = np.array([np.mean([r[u].mean() for r in runs]) for u in ids])
        bA = np.array([base[tt][u][:32].mean() for u in ids])
        bB = np.array([base[tt][u][32:].mean() for u in ids])
        bnone = np.array([base["none"][u].mean() for u in ids])
        bfs4 = np.array([base["fs4"][u].mean() for u in ids])
        g, c = pt - bB, bnone - bA
        h1 = boot(lambda i: spearman(g[i], c[i]), n)
        dcoef = boot(lambda i: ols_coef(g[i], [bnone[i], bA[i]])[1] - ols_coef(g[i], [bfs4[i], bA[i]])[1], n, 1)
        cn, cf = ols_coef(g, [bnone, bA])[1], ols_coef(g, [bfs4, bA])[1]
        slope, icpt = np.polyfit(bnone, pt, 1)
        row = {"train_template": tt, "n": n, "H1_spearman": h1, "H1_supported": h1[1] > 0,
               "coef_none": float(cn), "coef_fs4": float(cf), "H2_diff": dcoef, "H2_supported": dcoef[1] > 0,
               "mean_gain": float(g.mean()), "mean_cost": float(c.mean()),
               "trained_vs_base_none": {"slope": float(slope), "intercept": float(icpt),
                                        "pearson": float(np.corrcoef(bnone, pt)[0, 1])},
               "bins_by_cost": bins(c, g)}
        res["1p5b"][gname] = row
        print(f"  {gname}: mean gain {g.mean():+.3f}, mean cost {c.mean():+.3f}")
        print(f"    H1 Spearman(g, c) {h1[0]:+.3f} [{h1[1]:+.3f}, {h1[2]:+.3f}] -> {'supported' if row['H1_supported'] else 'not supported'}")
        print(f"    H2 coef none {cn:+.3f} vs fs4 {cf:+.3f}; diff {dcoef[0]:+.3f} [{dcoef[1]:+.3f}, {dcoef[2]:+.3f}] -> "
              f"{'supported' if row['H2_supported'] else 'not supported'}")
        print(f"    trained({tt}) vs Base(none): slope {slope:.2f} intercept {icpt:+.3f} r {row['trained_vs_base_none']['pearson']:.2f}")
        print("    bins by cost: " + "  ".join(f"[{b['mean_c']:+.2f}: g {b['mean_g']:+.3f}]" for b in row["bins_by_cost"]))
    # ---------------- 7B ----------------
    print("\n== 7B (MATH-500)")
    b7 = {t: load(f"base7b_{t}_500.jsonl") for t in ("shaotmpl", "none")}
    for m in ["majority150", "incorrect150", "gt150", "format150", "random150"]:
        ck = {t: load(f"shao7b_{m}_{t}_500.jsonl") for t in ("shaotmpl", "none")}
        ids = sorted(set(b7["shaotmpl"]) & set(b7["none"]) & set(ck["shaotmpl"]) & set(ck["none"]))
        n = len(ids)
        P = lambda d, u, sl=slice(None): d[u][sl].mean()
        s = np.array([(P(ck["shaotmpl"], u) - P(b7["shaotmpl"], u, slice(32, None)))
                      - (P(ck["none"], u) - P(b7["none"], u, slice(32, None))) for u in ids])
        c = np.array([P(b7["none"], u, slice(0, 32)) - P(b7["shaotmpl"], u, slice(0, 32)) for u in ids])
        h1 = boot(lambda i: spearman(s[i], c[i]), n)
        row = {"n": n, "H1_spearman": h1, "H1_supported": h1[1] > 0, "mean_template_specific": float(s.mean()),
               "mean_cost": float(c.mean()), "bins_by_cost": bins(c, s)}
        res["7b"][m] = row
        print(f"  {m:13s} template-specific {s.mean():+.3f}, cost {c.mean():+.3f}; Spearman {h1[0]:+.3f} "
              f"[{h1[1]:+.3f}, {h1[2]:+.3f}] -> {'supported' if row['H1_supported'] else 'not supported'}")
        print("    bins by cost: " + "  ".join(f"[{b['mean_c']:+.2f}: s {b['mean_g']:+.3f}]" for b in row["bins_by_cost"]))
    (R / "template_cost.json").write_text(json.dumps(res, indent=1) + "\n")
    print("saved results/template_cost.json")


if __name__ == "__main__":
    main()
