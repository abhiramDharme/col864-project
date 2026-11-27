"""Amendment 5 Q2 (results/prereg_gating_recipe.md): Qwen2.5-1.5B (general), accuracy outcomes O1, O3, O4, O5.

Runs grpo_q2_edge_s{0..3}_pragya (true reward) and grpo_q2_edge_random_s{0..3}_pragya (coin flip), trained under
qwen-boxed; Base = qwen15gen_<template>_150.jsonl. Gain = run pass@1 - Base pass@1, same template, same 150
problems, lenient grading. 4-seed CI: t interval over seeds (as template_1p5b.py).
  O1  true-reward gain under qwen-boxed > +0.03, CI excluding 0 (sanity; if it fails nothing else is read)
  O3  true-reward transfer ratio to none (gain none / gain qwen-boxed) < 0.3
  O4  per-problem Spearman(gain under qwen-boxed, Base cost) > 0, bootstrap CI excluding 0; split-half (R3):
      gain = mean over seeds of trained pass@1 - Base(qwen-boxed) samples 32..63, cost = Base(best other) -
      Base(qwen-boxed) samples 0..31; best other = highest Base pass@1 among none / qwen25-math-cot / qwen-fewshot4
  O5  coin-flip gain under qwen-boxed: 4-seed CI includes 0
O2 / O2b (KL) are computed by gating_kl.py (size q2_bf16w).  Writes results/q2_analysis.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from template_1p5b import ci  # noqa: E402
from template_cost import boot, load, spearman  # noqa: E402

R = ROOT / "results"
TMPL = {"ours": "qwen-boxed", "cot": "qwen25-math-cot", "none": "none", "sober": "sober", "fs4": "qwen-fewshot4"}
SUF = {"ours": "", "cot": "_shaotmpl", "none": "_none", "sober": "_sober", "fs4": "_fs4"}
ARMS = {"true": "grpo_q2_edge", "coin": "grpo_q2_edge_random"}
SEEDS = [0, 1, 2, 3]


def main() -> None:
    base = {t: load(f"qwen15gen_{TMPL[t]}_150.jsonl") for t in TMPL}
    runs = {a: {s: {t: load(f"{ARMS[a]}_s{s}_pragya{SUF[t]}_150.jsonl") for t in TMPL} for s in SEEDS} for a in ARMS}
    ids = sorted(set.intersection(*[set(base[t]) for t in TMPL],
                                  *[set(runs[a][s][t]) for a in ARMS for s in SEEDS for t in TMPL]))
    n = len(ids)
    P = lambda d, sl=slice(None): np.array([d[u][sl].mean() for u in ids])
    bp = {t: P(base[t]) for t in TMPL}
    res = {"n_problems": n, "base_pass1": {t: float(bp[t].mean()) for t in TMPL}, "gains": {}}
    print(f"{n} problems; Base pass@1 " + "  ".join(f"{t} {bp[t].mean():.3f}" for t in TMPL))
    for a in ARMS:
        res["gains"][a] = {}
        for t in TMPL:
            g = [float((P(runs[a][s][t]) - bp[t]).mean()) for s in SEEDS]
            m, lo, hi = ci(g)
            res["gains"][a][t] = {"per_seed": g, "mean": m, "ci": [lo, hi]}
        print(f"  {a:4s} " + "  ".join(f"{t} {res['gains'][a][t]['mean']:+.3f} [{res['gains'][a][t]['ci'][0]:+.3f}, "
                                       f"{res['gains'][a][t]['ci'][1]:+.3f}]" for t in TMPL))
    G = res["gains"]
    o1 = G["true"]["ours"]["mean"] > 0.03 and G["true"]["ours"]["ci"][0] > 0
    tr = G["true"]["none"]["mean"] / G["true"]["ours"]["mean"]
    o3 = tr < 0.3
    best = max(["none", "cot", "fs4"], key=lambda t: bp[t].mean())
    pt = np.mean([P(runs["true"][s]["ours"]) for s in SEEDS], axis=0)
    g = pt - P(base["ours"], slice(32, None))
    c = P(base[best]) - P(base["ours"], slice(0, 32))
    h = boot(lambda i: spearman(g[i], c[i]), n)
    o4 = h[1] > 0
    o5 = G["coin"]["ours"]["ci"][0] <= 0 <= G["coin"]["ours"]["ci"][1]
    res.update(O1=o1, O3={"transfer_ratio_none": tr, "pass": o3},
               O4={"best_other": best, "spearman": h, "mean_cost": float(c.mean()), "pass": o4}, O5=o5)
    print(f"O1 true-reward gain (qwen-boxed) {G['true']['ours']['mean']:+.3f} -> {'PASS' if o1 else 'FAIL'}")
    print(f"O3 transfer ratio to none {tr:.3f} (< 0.3) -> {'PASS' if o3 else 'FAIL'}")
    print(f"O4 Spearman(gain, cost vs {best}) {h[0]:+.3f} [{h[1]:+.3f}, {h[2]:+.3f}] -> {'PASS' if o4 else 'FAIL'}")
    print(f"O5 coin-flip gain (qwen-boxed) {G['coin']['ours']['mean']:+.3f} {G['coin']['ours']['ci']} "
          f"-> {'PASS (CI includes 0)' if o5 else 'FAIL'}")
    (R / "q2_analysis.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
