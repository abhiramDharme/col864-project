"""Amendment 5, R1 (results/prereg_gating_recipe.md): recipe or model size, for where the update acts.

Reads results/gating_kl.json (run `python scripts/gating_kl.py analyze` first) and results/export_check.json.
  T = sqrt(r7 * c), r7 = 7B random150 fixed-text ratio in bf16w (fallback 1.32, bf16), c = sqrt(34.84 * 45.47)
  seed 7B-like if CI upper < T, 1.5B-like if CI lower > T; both 7B-like -> recipe, both 1.5B-like -> size,
  else inconclusive. Guard: each random checkpoint's K_shaotmpl (bf16w) > 2.23e-4, else "too small to classify".
Writes results/r1_rule.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
C_COIN = math.sqrt(34.84 * 45.47)
GUARD = 2.23e-4
SEEDS = ["random_s1", "random_s2"]


def main() -> None:
    kl = json.loads((R / "gating_kl.json").read_text())
    r7_src = "7b_bf16w_random150"
    if r7_src in kl and "random150" in kl[r7_src]:
        r7 = kl[r7_src]["random150"]["fixed"]["ratio_train_over_none"]
    else:
        r7, r7_src = 1.32, "fallback bf16 (7B bf16w not available)"
    T = math.sqrt(r7 * C_COIN)
    print(f"r7 = {r7:.3f} ({r7_src}); c = {C_COIN:.2f}; T = {T:.2f}")
    exp = json.loads((R / "export_check.json").read_text()) if (R / "export_check.json").exists() else {}
    out = {"r7": r7, "r7_source": r7_src, "c": C_COIN, "T": T, "seeds": {}, "descriptive": {}}
    for cond in ["1p5b_shaorec_bf16w", "1p5b_shaorec", "1p5b_shaorec_fp32"]:
        if cond not in kl:
            print(f"  {cond}: missing")
            continue
        for name, r in kl[cond].items():
            f = r["fixed"]
            lo, hi = (math.exp(x) for x in f["log_ratio_ci"])
            k_s = f["mean_K"]["shaotmpl"]
            ec = exp.get(f"shao15_{name}_step150", {})
            cls = "7B-like" if hi < T else "1.5B-like" if lo > T else "unclassified"
            row = {"ratio": f["ratio_train_over_none"], "ci": [lo, hi], "K_shaotmpl": k_s, "class": cls,
                   "guard_pass": k_s > GUARD, "export_pass": ec.get("pass"), "export_rel": ec.get("rel_change")}
            (out["seeds"] if cond == "1p5b_shaorec_bf16w" else out["descriptive"]).setdefault(cond, {})[name] = row
            print(f"  [{cond:20s}] {name:10s} ratio {row['ratio']:.2f} [{lo:.2f}, {hi:.2f}]  K_shaot {k_s:.2e} "
                  f"(guard {'ok' if row['guard_pass'] else 'FAIL'})  export {ec.get('rel_change', float('nan')):.2e} "
                  f"{'ok' if ec.get('pass') else 'CHECK'}  -> {cls}")
    prim = out["seeds"].get("1p5b_shaorec_bf16w", {})
    if all(s in prim for s in SEEDS):
        cl = [prim[s]["class"] for s in SEEDS]
        if not all(prim[s]["export_pass"] for s in SEEDS):
            verdict = "export check failed: not interpretable"
        elif all(c == "7B-like" for c in cl):
            verdict = "recipe" if all(prim[s]["guard_pass"] for s in SEEDS) else "update too small to classify"
        elif all(c == "1.5B-like" for c in cl):
            verdict = "size"
        else:
            verdict = "inconclusive"
    else:
        verdict = "missing primary condition"
    out["verdict"] = verdict
    print(f"R1 VERDICT (bf16w, T = {T:.2f}): {verdict}")
    (R / "r1_rule.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
