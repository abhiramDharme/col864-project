"""Pre-registered Q3 (results/prereg_template_sweep.md, Amendments 2/A7): 1.5B coin-flip runs trained with
Shao et al.'s template (qwen25-math-cot), scored under five templates; cross-check with qwen-boxed-trained runs.
Gain = run pass@1 minus 1.5B Base pass@1 under the same template, same 150 problems (lenient grading)."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from template_sweep import load, mean  # noqa: E402

T = ["ours", "shaotmpl", "none", "sober", "fs4"]
BASE = {"ours": "base_dec_plain_150.jsonl", **{t: f"base15_{t}_150.jsonl" for t in T[1:]}}
TCRIT = {1: 12.706, 7: 2.365, 15: 2.131}


def p1(path):
    d = load(RES / path, 150)
    return None if d is None else {k: mean(v[k] for v in d.values()) for k in ("p", "a", "cap")}


def run_file(tag, t, trained_ours):
    if t == "ours":
        for c in (f"{tag}_150_full.jsonl", f"{tag}_150.jsonl"):
            if (RES / c).exists():
                return c
    return f"{tag}_{t}_150.jsonl"


def ci(xs):
    n = len(xs); m = mean(xs)
    if n < 2:
        return m, float("nan"), float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)); h = TCRIT.get(n - 1, 2.0) * sd / math.sqrt(n)
    return m, m - h, m + h


def main():
    base = {t: p1(f) for t, f in BASE.items()}
    groups = {
        "coin flip, Shao-template trained (s17-32)": [f"grpo_edge_random_v2_s{s}_shaot_pragya" for s in range(17, 33)],
        "true reward, Shao-template trained (s17-18)": [f"grpo_edge_v2_s{s}_shaot_pragya" for s in (17, 18)],
        "coin flip, qwen-boxed trained (s2-9)": [f"grpo_edge_random_v2_s{s}_pragya" for s in range(2, 10)],
        "true reward, qwen-boxed trained (Edge v2 s0,s2)": ["grpo_edge_v2_s0_pragya", "grpo_edge_v2_s2_pragya"],
        # prereg_gating_recipe.md Amendment 1, C4
        "true reward, mixed-template trained (s17-20)": [f"grpo_edge_v2_s{s}_mixed_pragya" for s in (17, 18, 19, 20)],
        # Step 4: Shao et al.'s code at 1.5B (step 150)
        "Shao recipe: random (s1,s2), step 150": ["shao15_random_s1_step150", "shao15_random_s2_step150"],
        "Shao recipe: ground truth (s1), step 150": ["shao15_gt_s1_step150"],
    }
    out = {"base": base, "groups": {}}
    print("1.5B Base pass@1:", {t: round(v["p"], 3) for t, v in base.items()})
    for name, tags in groups.items():
        g = {t: [] for t in T}; miss = []
        per_run = {}
        for tag in tags:
            row = {}
            for t in T:
                r = p1(run_file(tag, t, "qwen-boxed" in name))
                if r is None:
                    miss.append(f"{tag}/{t}"); continue
                row[t] = r["p"] - base[t]["p"]; g[t].append(row[t])
            per_run[tag] = row
        print(f"\n{name}  (n runs with each template: {[len(g[t]) for t in T]})")
        if miss: print("  missing:", miss[:6], "..." if len(miss) > 6 else "")
        res = {}
        for t in T:
            if g[t]:
                m, lo, hi = ci(g[t]); res[t] = {"mean": m, "ci": [lo, hi], "n": len(g[t])}
                print(f"  {t:9s} gain {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  SD {math.sqrt(sum((x-m)**2 for x in g[t])/max(1,len(g[t])-1)):.3f}")
        train_t = "shaotmpl" if "Shao" in name else "ours"  # "Shao recipe" groups too
        if res.get(train_t) and abs(res[train_t]["mean"]) > 1e-9:
            print("  transfer ratio vs training template:", {t: round(res[t]["mean"] / res[train_t]["mean"], 2) for t in T if t in res and t != train_t})
        if "mixed" in name and res.get("none"):
            res["M1_none"] = res["none"]
            print(f"  M1 gain under none: {res['none']['mean']:+.3f} [{res['none']['ci'][0]:+.3f}, {res['none']['ci'][1]:+.3f}]"
                  f" -> {'SUPPORTED' if res['none']['mean'] > 0.02 and res['none']['ci'][0] > 0 else 'not supported'}")
        if "coin flip, Shao" in name:
            paired = [per_run[k]["shaotmpl"] - per_run[k]["ours"] for k in tags if "shaotmpl" in per_run[k] and "ours" in per_run[k]]
            m, lo, hi = ci(paired)
            res["P3b_shaotmpl_minus_ours"] = {"mean": m, "ci": [lo, hi], "n": len(paired)}
            print(f"  P3a gain under Shao template: {res['shaotmpl']['mean']:+.3f} [{res['shaotmpl']['ci'][0]:+.3f}, {res['shaotmpl']['ci'][1]:+.3f}]"
                  f" -> {'SUPPORTED' if res['shaotmpl']['ci'][0] > 0 else 'not supported'}")
            print(f"  P3b Shao-template gain minus qwen-boxed gain (paired): {m:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'SUPPORTED' if lo > 0 else 'not supported'}")
            # best-template gain per run
            bb = max(base[t]["p"] for t in T)
            best = []
            for tag in tags:
                vals = [p1(run_file(tag, t, False)) for t in T]
                if all(vals): best.append(max(v["p"] for v in vals) - bb)
            m, lo, hi = ci(best); res["best_template_gain"] = {"mean": m, "ci": [lo, hi], "n": len(best)}
            print(f"  best-template gain (run's best minus Base's best, in-sample): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        out["groups"][name] = {"summary": res, "per_run": per_run}
    (RES / "template_1p5b.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\nsaved results/template_1p5b.json")


if __name__ == "__main__":
    main()
