"""Pre-registered binding-clip test (results/prereg_eps002.md).

Main rule: the 95% t-interval (df=7) for the mean pass@1 gain over Base across the 8 epsilon=0.02 seeds
must exclude zero. Secondary: Welch comparison with the 8-seed num_iterations=2, epsilon=0.2 control.
Also: whole-run divergence checks, clip fraction and training entropy per run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEEDS = [0, 2, 3, 4, 5, 6, 7, 8]
T975 = {7: 2.365, 14: 2.145, 15: 2.131}
ARMS = {
    "eps002": "grpo_edge_random_v2_s{s}_ni2_eps002_pragya",
    "ctrl_eps02": "grpo_edge_random_v2_s{s}_ni2_pragya",
}


def pass1(name: str) -> float:
    rows = [json.loads(line) for line in (RES / f"{name}_150.jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 150, name
    return sum(r["n_correct"] / r["n_samples"] for r in rows) / len(rows)


def train(name: str) -> dict:
    d = json.loads((RES / f"train_stats_{name}.json").read_text())
    h = [x for x in d["log_history"] if "entropy" in x]
    vals = [v for x in h for k, v in x.items() if isinstance(v, float)]
    half = h[len(h) // 2:]
    return {
        "clip": sum(x["clip_ratio/region_mean"] for x in h) / len(h),
        "clip_first60": sum(x["clip_ratio/region_mean"] for x in h[:12]) / 12,
        "clip_last60": sum(x["clip_ratio/region_mean"] for x in h[-12:]) / 12,
        "kl_max": max(x["kl"] for x in h),
        "ent_min": min(x["entropy"] for x in h),
        "ent_mean": sum(x["entropy"] for x in h) / len(h),
        "ent_2nd_half": sum(x["entropy"] for x in half) / len(half),
        "finite": all(math.isfinite(v) for v in vals),
        "reconstructed": bool(d.get("reconstructed_from_console_log")),
        "epsilon": d.get("epsilon", 0.2),
    }


def msd(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m, sd


def main() -> None:
    base = pass1("base") if (RES / "base_150.jsonl").exists() else None
    rows = [json.loads(line) for line in (RES / "base.jsonl").read_text().splitlines() if line.strip()]
    base = sum(r["n_correct"] / r["n_samples"] for r in rows) / len(rows)
    print(f"Base pass@1 = {base:.4f}\n")
    out = {"base": base}
    gains = {}
    for arm, pat in ARMS.items():
        print(f"== {arm}")
        print(f"  {'seed':>4s} {'gain':>7s} {'clip':>8s} {'clip1-60':>9s} {'clip-last60':>11s} {'KLmax':>8s} "
              f"{'entMin':>7s} {'ent2nd':>7s} finite recon")
        g, per = [], {}
        for s in SEEDS:
            name = pat.format(s=s)
            t = train(name)
            gi = pass1(name) - base
            g.append(gi)
            per[s] = {"gain": gi, **t}
            print(f"  {s:4d} {gi:+7.3f} {t['clip']:8.5f} {t['clip_first60']:9.5f} {t['clip_last60']:11.5f} "
                  f"{t['kl_max']:8.5f} {t['ent_min']:7.3f} {t['ent_2nd_half']:7.3f} {str(t['finite']):6s} "
                  f"{'yes' if t['reconstructed'] else ''}")
        m, sd = msd(g)
        hw = T975[len(g) - 1] * sd / math.sqrt(len(g))
        print(f"  mean gain {m:+.4f}  SD {sd:.4f}  95% t-CI [{m - hw:+.4f}, {m + hw:+.4f}]  (n={len(g)})")
        gains[arm] = g
        out[arm] = {"per_seed": per, "mean": m, "sd": sd, "ci95": [m - hw, m + hw]}

    # gate checks (whole run) for epsilon=0.02
    e = out["eps002"]["per_seed"]
    div_ok = all(v["kl_max"] < 0.075 and v["ent_min"] > 0.05 and v["finite"] for v in e.values())
    clip_mean = sum(v["clip"] for v in e.values()) / len(e)
    print(f"\nGate (all 8 eps=0.02 runs, whole run): no divergence = {div_ok}; mean clip fraction = {clip_mean:.4f} "
          f"({'above' if clip_mean > 0.01 else 'BELOW'} the 1% threshold)")
    lo, hi = out["eps002"]["ci95"]
    verdict = "PASS: interval excludes zero" if (lo > 0 or hi < 0) else "NULL: interval includes zero"
    print(f"MAIN RESULT (pre-registered): eps=0.02 mean gain {out['eps002']['mean']:+.4f}, "
          f"95% CI [{lo:+.4f}, {hi:+.4f}] -> {verdict}")

    # secondary: Welch eps0.02 vs eps0.2 control
    a, b = gains["eps002"], gains["ctrl_eps02"]
    ma, sa = msd(a)
    mb, sb = msd(b)
    se = math.sqrt(sa ** 2 / len(a) + sb ** 2 / len(b))
    df = se ** 4 / ((sa ** 2 / len(a)) ** 2 / (len(a) - 1) + (sb ** 2 / len(b)) ** 2 / (len(b) - 1))
    tcrit = 2.145 if df < 14.5 else 2.131
    d = ma - mb
    print(f"Secondary: eps0.02 - eps0.2 control = {d:+.4f}, Welch 95% CI [{d - tcrit * se:+.4f}, {d + tcrit * se:+.4f}] "
          f"(df={df:.1f}); detectable difference at this n ~ {2.8 * se:.3f}")
    # entropy: does tight clipping lower training entropy (the prior-work effect)?
    ea = [e[s]["ent_2nd_half"] for s in SEEDS]
    eb = [out["ctrl_eps02"]["per_seed"][s]["ent_2nd_half"] for s in SEEDS]
    print(f"Training entropy (2nd half): eps0.02 {msd(ea)[0]:.4f} +/- {msd(ea)[1]:.4f}  vs  eps0.2 {msd(eb)[0]:.4f} "
          f"+/- {msd(eb)[1]:.4f}; paired by seed diff mean {sum(x - y for x, y in zip(ea, eb)) / 8:+.4f}")
    out.update({"gate_no_divergence": div_ok, "gate_clip_mean": clip_mean, "verdict": verdict,
                "welch_diff": d, "welch_se": se, "welch_df": df})
    (RES / "eps002_test.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nsaved results/eps002_test.json")


if __name__ == "__main__":
    main()
